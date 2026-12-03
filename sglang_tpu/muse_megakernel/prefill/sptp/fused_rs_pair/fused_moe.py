# SPDX-License-Identifier: Apache-2.0

"""Fused MoE entry point using the ICI reduce-scatter kernel (gmm_fused_rs).

This path fuses ``gather + GMM1 + act + GMM2 + ICI reduce-scatter`` into a
single Pallas kernel call (``gmm_v2_fused_rs``), eliminating the need for
an explicit ``psum`` all-reduce after GMM2. The per-chip shard_map body
computes routing indices (argsort + group_sizes) INSIDE the shard_map so
XLA can fuse them with the kernel pipeline.

Entry point: ``fused_moe_func_rs`` — EP-only, with optional
``post_expert_norm_weight`` (input-scaled RMS norm) applied post-kernel before
the top-k weighted reduction.

When SP is disabled the kernel returns the per-chip reduce-scattered token
shard (sharded over the expert axis); the model (forward_tpu_moe) gathers it
back to the full replicated batch. The kernel can additionally quantize the
in-kernel ICI reduce-scatter payload to ``float8_e4m3fn`` on device, reducing
ICI traffic without a host roundtrip. Per-expert post-normalization is applied
before the post-kernel top-k weighted reduction.
"""

import jax
from jax import numpy as jnp

from sglang_tpu.moe.pallas.gmm_v2 import recover_quant_block_size
from sglang_tpu.muse_megakernel.prefill.sptp.fused_rs_pair.gmm_fused_rs_nodedup import (
    PairFp8Out,
    _select_fused_rs_block_sizes,
)
from sglang_tpu.muse_megakernel.prefill.sptp.fused_rs_pair.gmm_fused_rs_nodedup import (
    gmm_v2_fused_rs as gmm_v2_fused_rs_nodedup,
)
from sglang_tpu.muse_megakernel.prefill.sptp.fused_rs_pair.post_combine import (
    fused_post_combine,
    pair_post_combine,
    pair_post_combine_scatter,
    supports_fused_post_combine,
)

EXPERT = "model"
MLP_DATA = "data"

# ============================================================================
# SMEM safety guard
# ============================================================================

# ``gmm_v2_fused_rs`` SMEM budget (v7x): ~1.0 MB. Per-row scalar-prefetch
# arrays (``lhs_indices``, ``output_indices``, ``topk_weights``, etc.) scale
# with ``size_m`` as ``4 * size_m`` bytes each, so at ``m = 262144`` the
# kernel overflows SMEM by ~40 KB. We guard at ``m >= 262144`` (empirical
# OOM threshold); callers hitting this must reduce ``max-num-batched-tokens``,
# switch to ``gmm_ep_dma`` / ``gmm_ep_original``, or shard more (tp>1).
_FUSED_RS_MAX_SAFE_SIZE_M = 262144


def _assert_fused_rs_smem_safe(size_m: int) -> None:
    """Assert ``size_m`` fits the v7x SMEM budget for ``gmm_v2_fused_rs``."""
    assert size_m < _FUSED_RS_MAX_SAFE_SIZE_M, (
        f"gmm_v2_fused_rs SMEM OOM at size_m={size_m} (>= "
        f"{_FUSED_RS_MAX_SAFE_SIZE_M}). Per-row scalar-prefetch arrays "
        "would exceed the 1 MB SMEM budget. Reduce "
        "max-num-batched-tokens × top_k, switch to ep_backend "
        "'gmm_ep_dma'/'gmm_ep_original', or increase tp so m per chip "
        "is smaller."
    )


# NOTE: the SP-off post-kernel gather of the reduce-scattered token shard back to
# the full replicated batch (previously `_all_gather_token_hidden` here) now lives
# in the model-side TPU MoE gather path.
# The kernel returns the EP-token-sharded output (see expert_parallel_gmm_rs).


# ============================================================================
# Routing helper (inline in shard_map)
# ============================================================================


def _stable_argsort_ids(ids: jax.Array, num_ids: int) -> jax.Array:
    """jnp.argsort(ids) (stable) of non-negative ids < num_ids; SGLANG_TPU_FUSED_RS_KEY_SORT packs
    (id, index) into one int32 key so the sort carries no second operand."""
    n = ids.shape[0]
    bits = max(1, (n - 1).bit_length())
    return jnp.argsort(ids)
    key = (ids.astype(jnp.int32) << bits) | jnp.arange(n, dtype=jnp.int32)
    return jnp.sort(key) & ((1 << bits) - 1)


def _compute_rs_routing(
    topk_indices, *, num_experts, topk, group_sizes=None, parity_chunk=0
):
    """Inline routing for the RS path.

    Computes:

      - lhs_indices: int32[size_m] — gather indices (token ID per row)
      - group_sizes: int32[num_experts] — rows per expert
      - output_indices: int32[size_m] — = lhs_indices for EP
      - topk_slot_indices: int32[size_m] — top-k slot (0..topk-1) per row

    Two TPU-specific perf optimizations vs the textbook formulation:

    1. ``lhs_indices`` and ``topk_slot_indices`` computed via integer arithmetic
       (``// topk``, ``% topk``) instead of gathers — avoids gather_custom_fusion.

    2. ``group_sizes`` uses one-hot + sum instead of ``jnp.bincount`` — avoids
       contended scatter_add. ~7.7x faster at 65K rows.

    Note: dtype must remain int32 — Pallas/Mosaic requires 32-bit signless
    integers for scalar prefetch refs (``tpu.memref_slice`` constraint).
    """
    topk_indices_flat = topk_indices.flatten()
    if parity_chunk:
        # within an expert: the rows of even owners, then odd owners, each token-sorted
        token = jnp.arange(topk_indices_flat.shape[0], dtype=jnp.int32) // topk
        parity = (token // parity_chunk) % 2
        topk_argsort_indices = _stable_argsort_ids(
            topk_indices_flat.astype(jnp.int32) * 2 + parity, 2 * num_experts
        )
    else:
        topk_argsort_indices = _stable_argsort_ids(topk_indices_flat, num_experts)
    if group_sizes is None:
        expert_ids = jnp.arange(num_experts, dtype=jnp.int32)
        group_sizes = jnp.sum(
            (topk_indices_flat[:, None] == expert_ids[None, :]).astype(jnp.int32),
            axis=0,
        )
    lhs_indices = topk_argsort_indices // topk
    topk_slot_indices = topk_argsort_indices % topk
    output_indices = lhs_indices
    return lhs_indices, group_sizes, output_indices, topk_slot_indices


def _compute_expert_tp_routing(
    topk_indices: jax.Array,
    *,
    num_experts: int,
    topk: int,
    ep_size: int,
    group_sizes: jax.Array | None = None,
    parity_order: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Expert-TP routing over virtual experts ``shard * E + expert``.

    Every (token, slot) is routed to all ``ep_size`` slices of its expert, as
    kernel slot ``slot * ep_size + shard``. Sorting by virtual expert is the
    real expert-sorted order repeated once per shard, so derive it from the
    real routing instead of sorting and bincounting ``ep_size`` times as many
    rows over ``ep_size`` times as many experts.
    """
    lhs_real, group_sizes_real, _, slot_real = _compute_rs_routing(
        topk_indices,
        num_experts=num_experts,
        topk=topk,
        group_sizes=group_sizes,
        parity_chunk=topk_indices.shape[0] // ep_size if parity_order else 0,
    )
    real_order = lhs_real * topk + slot_real  # flat (token, slot), expert-sorted
    shards = jnp.arange(ep_size, dtype=jnp.int32)
    virtual_order = (real_order[None, :] * ep_size + shards[:, None]).reshape(-1)
    kernel_topk = topk * ep_size
    lhs_indices = virtual_order // kernel_topk
    topk_slot_indices = virtual_order % kernel_topk
    group_sizes = jnp.tile(group_sizes_real, ep_size)
    return lhs_indices, group_sizes, lhs_indices, topk_slot_indices


def _pair_post_combine(
    recv: jax.Array
    | PairFp8Out,  # [blocks * chunk * topk, ...] receive blocks, owned-row rank order
    topk_indices: jax.Array,  # [num_tokens, topk], replicated
    topk_weights: jax.Array,  # [chunk, topk], this rank's tokens
    post_expert_norm_weight: jax.Array | None,
    *,
    my_id: jax.Array,
    chunk_size: int,
    topk: int,
    hidden_size: int,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """[chunk, hidden]: sum the source blocks, post-expert norm, top-k weighted sum.
    out_q8: pair_post_combine_scatter's row amax / e4m3 output (that path only).

    Rank r is the r-th row owned by this rank in the kernel's row order
    (expert-sorted,
    then token-sorted); the weighted sum maps ranks back to tokens with a 0/1
    matmul.
    """
    rows = chunk_size * topk
    local_topk = jax.lax.dynamic_slice_in_dim(
        topk_indices, my_id * chunk_size, chunk_size, axis=0
    )
    local_flat = _stable_argsort_ids(local_topk.reshape(-1), 1 << 15)
    token = local_flat // topk
    weight = topk_weights.astype(jnp.float32)[token, local_flat % topk]
    q8 = isinstance(recv, PairFp8Out)
    recv_bf16 = recv.bf16_blocks if q8 else recv
    out_dtype = jnp.result_type(recv_bf16.dtype, topk_weights.dtype)
    if (
        post_expert_norm_weight is not None
        and recv_bf16.ndim == 3
        and rows % 8 == 0
        and chunk_size >= 8
        and chunk_size % 8 == 0
        and chunk_size <= 1024
    ):
        return pair_post_combine_scatter(
            recv_bf16,
            post_expert_norm_weight,
            weight,
            token,
            rows=rows,
            chunk_size=chunk_size,
            eps=1e-8,
            out_dtype=out_dtype,
            recv_q8=recv.q8_blocks if q8 else None,
            recv_q8_scale=recv.q8_scales if q8 else None,
            out_q8=2,
        )
    raise ValueError("combine out_q8 needs the one-pass scatter combine")
    if q8 and post_expert_norm_weight is None:
        raise ValueError("e4m3 pair sums need the post-expert norm combine")
    if post_expert_norm_weight is not None and recv_bf16.ndim == 3:
        weighted = pair_post_combine(
            recv_bf16,
            post_expert_norm_weight,
            weight,
            rows=rows,
            eps=1e-8,
            recv_q8=recv.q8_blocks if q8 else None,
            recv_q8_scale=recv.q8_scales if q8 else None,
        ).reshape(rows, hidden_size)
    else:
        y = jnp.sum(recv.reshape(-1, rows, hidden_size).astype(jnp.float32), axis=0)
        y = y.astype(recv.dtype).astype(jnp.float32)
        if post_expert_norm_weight is not None:
            norm_size = post_expert_norm_weight.shape[0]
            y = y * (post_expert_norm_weight.astype(jnp.float32) + 1.0)[None, :]
            y = y * jax.lax.rsqrt(
                jnp.sum(y * y, axis=-1, keepdims=True) / norm_size + 1e-8
            )
        weighted = (y.astype(recv.dtype).astype(jnp.float32) * weight[:, None]).astype(
            recv.dtype
        )
    scatter = (
        token[None, :] == jnp.arange(chunk_size, dtype=jnp.int32)[:, None]
    ).astype(weighted.dtype)
    return jnp.dot(scatter, weighted, preferred_element_type=jnp.float32).astype(
        out_dtype
    )


# ============================================================================
# Per-chip MoE body (nodedup kernel variant)
# ============================================================================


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
    hidden_size = w2_shape[-1]
    chunk_size = num_tokens // ep_size
    num_experts = w1_shape[0] * ep_size  # global num_experts
    num_local_experts = w1_shape[0]
    # Experts are assigned in contiguous, equal-sized blocks by logical rank.
    # Derive the rank from the offset already needed for routing instead of
    # carrying a second scalar through every compiled MoE call.
    my_id = group_offset[0] // num_local_experts

    # Keep every routed id in [0, num_routed_experts). The Muse megakernel
    # router (_topk_iter) returns id == E for a token whose router scores are
    # NaN (no lane equals the NaN row max). The one-hot group_sizes drop such
    # rows while the argsort row order keeps them, so each rank's local_start
    # (= rank * valid rows) no longer lands on its block of rank * all rows:
    # ranks then see different tiles, and the pair-exchange receive count (from
    # the receiver's own tiles) no longer matches the pieces the peers send,
    # halting gmm_v2_fused_rs with a nonzero recv_sem (scratch argument 27) at
    # exit. Route such slots to expert 0 with weight 0 so the communication
    # schedule stays consistent across ranks (the token's output is garbage
    # either way: its router scores were NaN).
    num_routed_experts = num_local_experts
    routed_ok = jnp.logical_and(topk_indices >= 0, topk_indices < num_routed_experts)
    topk_indices = jnp.where(routed_ok, topk_indices, 0)
    if topk_weights.shape == topk_indices.shape:
        topk_weights = jnp.where(routed_ok, topk_weights, jnp.zeros_like(topk_weights))

    # Expert TP: every rank holds a 1/ep_size slice of every expert's
    # intermediate dim, addressed as virtual experts
    # [rank * E, (rank + 1) * E). Route each (token, slot) to all ep_size
    # slices; each partial output lands in its own slot and the partials are
    # summed after the kernel, so the kernel's direct writes never collide and
    # every rank does 1/ep_size of the work of each routed expert.
    kernel_topk = topk * ep_size
    # Below PAIR_MIN_TOKENS every row goes to its owner as its own DMA.
    if num_tokens < 2048 or ep_size % 2 or ep_size < 4:
        raise ValueError(
            f"the pair exchange needs >= 2048 tokens (got {num_tokens}) and an even EP of 4 "
            f"or more (got {ep_size})"
        )
    gmm2_dequant_weights = fp4_w4a16
    gmm1_dequant_weights = fp4_w4a16
    q8_env = None
    if q8_env is None:
        q8_env = 6 if num_tokens >= 8192 else 3
    q8_in_gmm1 = q8_env
    q8_tree = bool(q8_in_gmm1) and True
    pair_mask_offsets = bool(q8_in_gmm1) and True
    pair_send_bucket = bool(q8_in_gmm1) and True
    pair_src_table = bool(q8_in_gmm1) and True
    # owner-parity row order exists only for the sibling ring of this pair path
    pair_parity = pair_send_bucket and pair_src_table
    lhs_indices, group_sizes, output_indices, topk_slot_indices = (
        _compute_expert_tp_routing(
            topk_indices,
            num_experts=num_local_experts,
            topk=topk,
            ep_size=ep_size,
            # the caller's per-expert counts of topk_indices (sequence-parallel callers
            # count their own rows and all-gather the counts)
            group_sizes=group_sizes,
            parity_order=pair_parity,
        )
    )
    size_m = lhs_indices.shape[0]
    _assert_fused_rs_smem_safe(size_m // ep_size)

    # Compute local row range [local_start, local_end) without per-row source
    # materialization. Avoids the heavy ``jnp.repeat -> scatter_add``.
    go_val = group_offset[0]
    expert_idx = jnp.arange(num_experts, dtype=jnp.int32)
    local_start = jnp.sum(jnp.where(expert_idx < go_val, group_sizes, 0))
    # Static loop bound — kernel pads with ``is_active`` gating.
    #
    # ``tile_m`` MUST match the value the kernel picks internally (via
    # ``_select_fused_rs_block_sizes``). Hardcoding e.g. 128 here while
    # the kernel autotunes to 64 causes ``max_num_gm`` to under-count
    # relative to ``local_num_gm`` computed inside ``fill_metadata``,
    # leaving the kernel's final prefetch gather DMA unawaited and
    # leaking ``gather_sem`` on kernel exit.
    block_sizes = _select_fused_rs_block_sizes(
        size_m=size_m,
        size_k1=w1_shape[1],
        size_n1=w1_shape[2],
        size_k2=w2_shape[1],
        size_n2=w2_shape[2],
        size_group=num_local_experts,
        size_lhs_group=group_sizes.shape[0],
        ep_size=ep_size,
        out_dtype=hidden_states_local.dtype,
        w1_dtype=w1.dtype,
        w2_dtype=w2.dtype,
        is_quantized=w1_scale is not None,
        # Use the same power-of-two recovery the in-kernel path uses
        # (gmm_v2_fused_rs via recover_quant_block_size). A raw floor
        # ``w1.shape[1] // w1_scale.shape[1]`` underestimates the block size
        # when K is not a multiple of it (e.g. K=2304, 5 scale blocks -> 460
        # instead of 512), which makes this host-side tile lookup key differ
        # from the kernel's (rhs_bs-460 vs rhs_bs-512). That misses the tuned
        # entry here and can pick a different tile_m than the kernel -> the
        # max_num_gm undercount / gather_sem leak described above.
        quant_block_size=(
            recover_quant_block_size(w1_shape[1], w1s_shape[1])
            if w1s_shape is not None
            else None
        ),
        act_fn=activation,
        fp8_direct_write=False,
    )
    tile_m = block_sizes.tile_m
    max_rows = size_m // ep_size
    max_groups = min(num_local_experts, max_rows)
    max_num_gm = jnp.array(
        max_groups + (max_rows + tile_m - 1) // tile_m - 1,
        dtype=jnp.int32,
    )
    out_buf = gmm_v2_fused_rs_nodedup(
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
        gmm2_dequant_weights=gmm2_dequant_weights,
        gmm1_dequant_weights=gmm1_dequant_weights,
        q8_in_gmm1=q8_in_gmm1,
        q8_tree=q8_tree,
        pair_mask_offsets=pair_mask_offsets,
        pair_send_bucket=pair_send_bucket,
        pair_src_table=pair_src_table,
        pair_parity=pair_parity,
    )

    # Post-kernel: apply topk weights and reduce over top_k. Stay in bf16
    # (matches v1 — no fp32 cast needed for topk=8).
    # SP off: topk_weights is replicated; slice this chip's [chunk_size] shard
    # to match out_3d (SP on already passes the local shard).
    local_topk_weights = jax.lax.dynamic_slice_in_dim(
        topk_weights, my_id * chunk_size, chunk_size, axis=0
    )
    post_expert_norm_weight = post_expert_norm_weight_input
    return _pair_post_combine(
        out_buf,
        topk_indices,
        local_topk_weights,
        post_expert_norm_weight,
        my_id=my_id,
        chunk_size=chunk_size,
        topk=topk,
        hidden_size=hidden_size,
    )
    if post_expert_norm_weight is not None and supports_fused_post_combine(
        out_buf, chunk_size, post_expert_norm_weight.shape[0]
    ):
        return fused_post_combine(
            out_buf,
            post_expert_norm_weight,
            local_topk_weights,
            chunk_size=chunk_size,
            topk=topk,
            ep_size=ep_size,
            eps=1e-8,
        )
    if out_buf.ndim == 3:
        # Split rows only: the ep sum reads the kernel's tiled layout in place.
        out_3d = (
            out_buf.reshape(chunk_size, topk, ep_size, *out_buf.shape[1:])
            .astype(jnp.float32)
            .sum(axis=2)
            .astype(out_buf.dtype)
            .reshape(chunk_size, topk, hidden_size)
        )
    else:
        out_3d = (
            out_buf.reshape(chunk_size, topk, ep_size, hidden_size)
            .astype(jnp.float32)
            .sum(axis=2)
            .astype(out_buf.dtype)
        )
    post_expert_norm_weight = post_expert_norm_weight_input
    if post_expert_norm_weight is not None:
        norm_size = post_expert_norm_weight.shape[0]  # actual hidden_size (unpadded)
        pnw_raw = post_expert_norm_weight.astype(jnp.float32) + 1.0
        # Handle padded hidden: out_3d may have padded_hidden_size > norm_size
        if hidden_size > norm_size:
            # Zero out padded columns so they don't affect variance
            col_idx = jnp.arange(hidden_size, dtype=jnp.int32)
            valid_mask = (col_idx < norm_size)[None, None, :]  # (1, 1, hidden_size)
            out_f32 = out_3d.astype(jnp.float32) * valid_mask
            # Pad PNW to match hidden_size
            pnw = jnp.concatenate(
                [pnw_raw, jnp.zeros(hidden_size - norm_size, dtype=jnp.float32)]
            )
        else:
            out_f32 = out_3d.astype(jnp.float32)
            pnw = pnw_raw
        out_f32 = out_f32 * pnw[None, None, :]
        # Variance computed only over valid (unpadded) elements
        var = jnp.sum(out_f32**2, axis=-1, keepdims=True) / norm_size
        out_3d = (out_f32 * jax.lax.rsqrt(var + 1e-8)).astype(out_3d.dtype)

    token_hidden = jnp.sum(out_3d * local_topk_weights[:, :, None], axis=1)

    # Return the per-chip token shard (reduce-scattered output). The SP exit is
    # owned by the model: SP on keeps it token-sharded; SP off gathers it back to
    # replicated in the model-side TPU MoE path, optionally as an FP8
    # payload. See expert_parallel_gmm_rs's out_spec.
    return token_hidden
