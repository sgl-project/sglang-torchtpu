# SPDX-License-Identifier: Apache-2.0
"""Single-token (bs=1 decode) packed-MXFP4 fused MoE kernel.

The general path runs route metadata, a broadcast, gmm_v2 for GMM1, the
gated activation, gmm_v2 for GMM2 and the weighted combine. Each gmm_v2 call
walks every local expert group to build its metadata and zero-fills its
output, so at batch 1 the fixed cost dominates: on Kimi-K3 shapes (112 local
experts) it is about 11 us per MoE layer before any weight is read.

Here one Pallas call does it all:

1. a scalar SMEM loop over the k routed slots compacts the local hits (ids
   and weights) to the front;
2. an inner pipeline with a dynamic grid (hits, intermediate tiles) streams
   only the hit experts' weight tiles;
3. each step dequantizes the gate/up and down tiles in VMEM, runs the gate/up
   GEMV, the gated activation and the down GEMV, and accumulates the weighted
   result.

The intermediate never goes to HBM and experts nobody hit cost nothing.
"""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.kernels.vmem_limit import scoped_limit

# One token, padded to a full sublane tile.
_ROWS = 8
# Intermediate tile widths, largest first; whole 768-wide expert slices
# measured fastest on Kimi-K3 shapes.
_TILE_N = (768, 512, 384, 256, 128)
_VMEM_LIMIT = 48 * 1024 * 1024
# Headroom in the limit for the hit-weight scratch, x, the accumulator and
# Mosaic's own temporaries, which _vmem_bytes does not count.
_VMEM_HEADROOM = 4 * 1024 * 1024


def _vmem_bytes(k_dim: int, tn: int, h_out: int, scale_bytes: int) -> int:
    """Approximate per-step working set for intermediate tile width ``tn``:
    the double-buffered packed weight and scale tiles plus their bf16
    dequantized copies."""
    w13 = 2 * (k_dim // 2) * tn + 2 * (k_dim // 32) * tn * scale_bytes
    w2 = (tn // 2) * h_out + (tn // 32) * h_out * scale_bytes
    dequant = 2 * (2 * k_dim * tn + tn * h_out)
    return 2 * (w13 + w2) + dequant


def _tile_n(k_dim: int, n: int, h_out: int, scale_bytes: int):
    """Largest tile width that divides n and fits the VMEM limit, else None."""
    for tn in _TILE_N:
        if n % tn == 0 and (
            _vmem_bytes(k_dim, tn, h_out, scale_bytes) + _VMEM_HEADROOM <= _VMEM_LIMIT
        ):
            return tn
    return None


def _dequant(w_ref, s_ref, rows: int):
    """[1, rows / 2, tn] packed FP4 and [1, rows / 32, 1, tn] scales -> [rows, tn] bf16."""
    w = pltpu.bitcast(w_ref.bitcast(jnp.uint32)[0], jnp.float4_e2m1fn)
    tn = w.shape[-1]
    s = s_ref[0].astype(jnp.bfloat16)
    return (w.astype(jnp.bfloat16).reshape(rows // 32, 32, tn) * s).reshape(rows, tn)


def _kernel(
    ids_ref,
    w_ref,
    x_ref,
    w13_hbm,
    s13_hbm,
    w2_hbm,
    s2_hbm,
    o_ref,
    acc_ref,
    hit_ids_ref,
    num_hits_ref,
    hit_w_ref,
    *,
    k: int,
    num_experts: int,
    k_dim: int,
    h_out: int,
    num_tiles: int,
    tn: int,
    act: str,
):
    from sglang_tpu.moe.pallas.gmm_v2 import apply_act_fn

    num_hits_ref[0] = 0

    def compact(i, carry):
        # ids are already local (the wrapper subtracts the EP window offset).
        e = ids_ref[i]

        # Non-local ids and TopK's -1 for padded tokens fall outside the range.
        @pl.when((e >= 0) & (e < num_experts))
        def _():
            c = num_hits_ref[0]
            hit_ids_ref[c] = e
            hit_w_ref[c] = jnp.full((8, 128), w_ref[i], jnp.float32)
            num_hits_ref[0] = c + 1

        return carry

    lax.fori_loop(0, k, compact, 0, unroll=True)
    acc_ref[...] = jnp.zeros_like(acc_ref)
    x = x_ref[...]

    def body(wt, w1_gate, w1_up, s1_gate, s1_up, w2, s2):
        gate = jnp.dot(
            x, _dequant(w1_gate, s1_gate, k_dim), preferred_element_type=jnp.float32
        )
        up = jnp.dot(
            x, _dequant(w1_up, s1_up, k_dim), preferred_element_type=jnp.float32
        )
        h = apply_act_fn(jnp.concatenate([gate, up], axis=-1), tn, act)
        y = jnp.dot(
            h.astype(jnp.bfloat16),
            _dequant(w2, s2, tn),
            preferred_element_type=jnp.float32,
        )
        # Experts accumulate in f32 and round to the output dtype once. The
        # gmm_v2 path rounds each expert's down-proj output to bf16 before the
        # combine, so bs=1 and bs>=2 differ by bf16 rounding.
        acc_ref[...] += wt[0, :, :1] * y

    hit = lambda i: hit_ids_ref[i]
    pltpu.emit_pipeline(
        body,
        grid=(num_hits_ref[0], num_tiles),
        in_specs=[
            pl.BlockSpec((1, 8, 128), lambda i, j: (i, 0, 0)),
            # w13 is [E, K / 2, 2N] with the gate half first.
            pl.BlockSpec((1, k_dim // 2, tn), lambda i, j: (hit(i), 0, j)),
            pl.BlockSpec((1, k_dim // 2, tn), lambda i, j: (hit(i), 0, j + num_tiles)),
            pl.BlockSpec((1, k_dim // 32, 1, tn), lambda i, j: (hit(i), 0, 0, j)),
            pl.BlockSpec(
                (1, k_dim // 32, 1, tn), lambda i, j: (hit(i), 0, 0, j + num_tiles)
            ),
            pl.BlockSpec((1, tn // 2, h_out), lambda i, j: (hit(i), j, 0)),
            pl.BlockSpec((1, tn // 32, 1, h_out), lambda i, j: (hit(i), j, 0, 0)),
        ],
        out_specs=[],
    )(hit_w_ref, w13_hbm, w13_hbm, s13_hbm, s13_hbm, w2_hbm, s2_hbm)
    o_ref[...] = acc_ref[...].astype(o_ref.dtype)


# MoE configurations validated against the gmm_v2 path and in serving, as
# (expert input width K, full expert intermediate, global experts, top-k,
# activation). Kimi-K3: latent 3584, intermediate 3072, top-16 of 896, SiTU.
# The kernel's own constraints (eligible below) are generic; this keeps other
# packed-MXFP4 MoEs on the gmm_v2 path until they are measured.
VALIDATED_MOE = frozenset({(3584, 3072, 896, 16, "situ")})


def validated(k_dim, n, global_num_experts, topk, activation_name) -> bool:
    """True if this MoE is one of VALIDATED_MOE. ``n`` is this rank's
    intermediate width, so any TP split of a validated intermediate matches."""
    act = activation_name.split(":", 1)[0]
    return any(
        k_dim == vk
        and vn % n == 0
        and global_num_experts == ve
        and topk == vt
        and act == va
        for vk, vn, ve, vt, va in VALIDATED_MOE
    )


def eligible(
    hidden_states,
    w1,
    w2,
    w1_scale,
    w2_scale,
    w1_bias,
    w2_bias,
    w1_channel_scale,
    w2_channel_scale,
) -> bool:
    """Packed MXFP4 (one scale per 32 along K, per-column scales), no biases,
    no VMEM-FP8 channel scales, a 128-aligned intermediate width, a bf16
    activation exactly K wide, and a tile that fits VMEM. Anything else keeps
    the gmm_v2 path instead of casting or truncating the activation."""
    if w1.dtype != jnp.uint8 or w2.dtype != jnp.uint8:
        return False
    if w1_scale is None or w2_scale is None:
        return False
    if any(
        t is not None for t in (w1_bias, w2_bias, w1_channel_scale, w2_channel_scale)
    ):
        return False
    k_dim = w1.shape[1] * 2
    n = w1.shape[2] // 2
    return (
        hidden_states.dtype == jnp.bfloat16
        and hidden_states.shape[1] == k_dim
        and w1_scale.shape[1] * 32 == k_dim
        and w2_scale.shape[1] * 32 == n
        and w1_scale.shape[-1] == w1.shape[2]
        and w2_scale.shape[-1] == w2.shape[2]
        and n % 128 == 0
        and k_dim % 256 == 0
        and _tile_n(k_dim, n, w2.shape[2], jnp.dtype(w1_scale.dtype).itemsize)
        is not None
    )


def single_token_moe(
    hidden_states,
    w1,
    w2,
    w1_scale,
    w2_scale,
    topk_ids,
    topk_weights,
    *,
    offset: int | jax.Array,
    act: str,
    hidden_size: int,
):
    """hidden_states [1, K]; topk_ids / topk_weights [1, k] with global ids.

    Local experts are ids in [offset, offset + w1.shape[0]). Returns the
    weighted sum over the local hits, [1, hidden_size] in hidden_states' dtype.
    """
    num_experts = w1.shape[0]
    k_dim = w1.shape[1] * 2
    n = w1.shape[2] // 2
    h_out = w2.shape[2]
    tn = _tile_n(k_dim, n, h_out, jnp.dtype(w1_scale.dtype).itemsize)
    k = topk_ids.shape[1]
    # eligible() guarantees a bf16 activation exactly k_dim wide.
    x = jnp.pad(hidden_states[:1], ((0, _ROWS - 1), (0, 0)))
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    # Subtract the EP window offset outside the kernel: it may be a traced
    # scalar (rank-lifted under spmd_safe), and the kernel only sees local ids.
    local_ids = topk_ids[0].astype(jnp.int32) - jnp.asarray(
        offset, dtype=jnp.int32
    ).reshape(())
    out = pl.pallas_call(
        functools.partial(
            _kernel,
            k=k,
            num_experts=num_experts,
            k_dim=k_dim,
            h_out=h_out,
            num_tiles=n // tn,
            tn=tn,
            act=act,
        ),
        out_shape=jax.ShapeDtypeStruct((_ROWS, h_out), hidden_states.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=2,
            grid=(),
            in_specs=[pl.BlockSpec(memory_space=pltpu.VMEM)] + [hbm] * 4,
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
            scratch_shapes=[
                pltpu.VMEM((_ROWS, h_out), jnp.float32),
                pltpu.SMEM((k,), jnp.int32),
                pltpu.SMEM((1,), jnp.int32),
                pltpu.VMEM((k, 8, 128), jnp.float32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            # _tile_n's own working-set estimate (with its headroom), not the
            # 48 MiB cap it was checked against (kernels/vmem_limit.py).
            vmem_limit_bytes=scoped_limit(
                _VMEM_LIMIT,
                _vmem_bytes(k_dim, tn, h_out, jnp.dtype(w1_scale.dtype).itemsize)
                + _VMEM_HEADROOM,
                ratio=1.0,
                margin=2 * 1024 * 1024,
            )
        ),
        name=f"single_token_moe_e{num_experts}_n{n}",
    )(
        local_ids,
        topk_weights[0].astype(jnp.float32),
        x,
        w1,
        w1_scale,
        w2,
        w2_scale,
    )
    return out[:1, :hidden_size]


# Few-token variant (speculative verify windows): the decode MoE is bound by
# pushing each hit expert's weights through the MXU, not by its row count, so
# one step per distinct hit expert runs every row and weights each token's
# output by that token's routing weight (0 when it did not pick the expert).
# Capped at 32: at 64 tokens it measured slower than the gmm_v2 path.
FEW_TOKENS_MAX = 32


def _few_kernel(
    ids_flat_ref,
    x_ref,
    ids_ref,
    w_ref,
    w13_hbm,
    s13_hbm,
    w2_hbm,
    s2_hbm,
    o_ref,
    acc_ref,
    seen_ref,
    uniq_ref,
    num_uniq_ref,
    *,
    slots: int,
    num_experts: int,
    k_dim: int,
    h_out: int,
    num_tiles: int,
    tn: int,
    act: str,
):
    from sglang_tpu.moe.pallas.gmm_v2 import apply_act_fn

    def clear(e, carry):
        seen_ref[e] = 0
        return carry

    lax.fori_loop(0, num_experts, clear, 0)
    num_uniq_ref[0] = 0

    def compact(s, carry):
        # ids are already local; other ranks' experts and -1 padding fall outside.
        e = ids_flat_ref[s]

        @pl.when((e >= 0) & (e < num_experts))
        def _():
            @pl.when(seen_ref[e] == 0)
            def _():
                seen_ref[e] = 1
                c = num_uniq_ref[0]
                uniq_ref[c] = e
                num_uniq_ref[0] = c + 1

        return carry

    lax.fori_loop(0, slots, compact, 0)
    acc_ref[...] = jnp.zeros_like(acc_ref)
    x = x_ref[...]
    ids = ids_ref[...]
    wts = w_ref[...]

    def body(w1_gate, w1_up, s1_gate, s1_up, w2, s2):
        # The pipeline's grid index, the same hit the BlockSpecs fetch.
        e = uniq_ref[pl.program_id(0)]
        # [T, 1]: each token's routing weight for expert e (0 if not picked).
        wt = jnp.sum(jnp.where(ids == e, wts, 0.0), axis=1, keepdims=True)
        gate = jnp.dot(
            x, _dequant(w1_gate, s1_gate, k_dim), preferred_element_type=jnp.float32
        )
        up = jnp.dot(
            x, _dequant(w1_up, s1_up, k_dim), preferred_element_type=jnp.float32
        )
        h = apply_act_fn(jnp.concatenate([gate, up], axis=-1), tn, act)
        y = jnp.dot(
            h.astype(jnp.bfloat16),
            _dequant(w2, s2, tn),
            preferred_element_type=jnp.float32,
        )
        acc_ref[...] += wt * y

    hit = lambda i: uniq_ref[i]
    pltpu.emit_pipeline(
        body,
        grid=(num_uniq_ref[0], num_tiles),
        in_specs=[
            pl.BlockSpec((1, k_dim // 2, tn), lambda i, j: (hit(i), 0, j)),
            pl.BlockSpec((1, k_dim // 2, tn), lambda i, j: (hit(i), 0, j + num_tiles)),
            pl.BlockSpec((1, k_dim // 32, 1, tn), lambda i, j: (hit(i), 0, 0, j)),
            pl.BlockSpec(
                (1, k_dim // 32, 1, tn), lambda i, j: (hit(i), 0, 0, j + num_tiles)
            ),
            pl.BlockSpec((1, tn // 2, h_out), lambda i, j: (hit(i), j, 0)),
            pl.BlockSpec((1, tn // 32, 1, h_out), lambda i, j: (hit(i), j, 0, 0)),
        ],
        out_specs=[],
    )(w13_hbm, w13_hbm, s13_hbm, s13_hbm, w2_hbm, s2_hbm)
    o_ref[...] = acc_ref[...].astype(o_ref.dtype)


def few_token_moe(
    hidden_states,
    w1,
    w2,
    w1_scale,
    w2_scale,
    topk_ids,
    topk_weights,
    *,
    offset: int | jax.Array,
    act: str,
    hidden_size: int,
):
    """hidden_states [T, K] with 1 < T <= FEW_TOKENS_MAX; topk_ids /
    topk_weights [T, k] with global ids. Streams each distinct local hit
    expert's weights once for all T rows. Returns the weighted sum over the
    local hits, [T, hidden_size]; like single_token_moe, experts accumulate in
    f32 and round once, so it differs from the gmm_v2 combine by bf16 rounding."""
    tokens = hidden_states.shape[0]
    num_experts = w1.shape[0]
    k_dim = w1.shape[1] * 2
    n = w1.shape[2] // 2
    h_out = w2.shape[2]
    k = topk_ids.shape[1]
    tn = _tile_n(k_dim, n, h_out, jnp.dtype(w1_scale.dtype).itemsize)
    rows = -(-tokens // 16) * 16
    x = jnp.pad(hidden_states, ((0, rows - tokens), (0, 0)))
    local_ids = topk_ids.astype(jnp.int32) - jnp.asarray(
        offset, dtype=jnp.int32
    ).reshape(())
    # Padded rows pick no expert (-1) and weigh 0.
    ids = jnp.pad(local_ids, ((0, rows - tokens), (0, 0)), constant_values=-1)
    wts = jnp.pad(topk_weights.astype(jnp.float32), ((0, rows - tokens), (0, 0)))
    slots = tokens * k
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    out = pl.pallas_call(
        functools.partial(
            _few_kernel,
            slots=slots,
            num_experts=num_experts,
            k_dim=k_dim,
            h_out=h_out,
            num_tiles=n // tn,
            tn=tn,
            act=act,
        ),
        out_shape=jax.ShapeDtypeStruct((rows, h_out), hidden_states.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(),
            in_specs=[vmem, vmem, vmem] + [hbm] * 4,
            out_specs=vmem,
            scratch_shapes=[
                pltpu.VMEM((rows, h_out), jnp.float32),
                pltpu.SMEM((num_experts,), jnp.int32),
                pltpu.SMEM((min(slots, num_experts),), jnp.int32),
                pltpu.SMEM((1,), jnp.int32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            vmem_limit_bytes=scoped_limit(
                _VMEM_LIMIT,
                _vmem_bytes(k_dim, tn, h_out, jnp.dtype(w1_scale.dtype).itemsize)
                + _VMEM_HEADROOM
                + 3 * rows * h_out * 4,
                ratio=1.0,
                margin=2 * 1024 * 1024,
            )
        ),
        name=f"few_token_moe_t{rows}_e{num_experts}_n{n}",
    )(local_ids[:tokens].reshape(slots), x, ids, wts, w1, w1_scale, w2, w2_scale)
    return out[:tokens, :hidden_size]
