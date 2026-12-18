# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 Flash routed experts on ``fused_ep_moe_v2``: settings and layout.

By default V4.1's routed experts run through gmm_v2: at load, the gmm
preparation (``sglang_tpu/dsv4_mxfp4_moe.py:prepare_tpu_dsv4_mxfp4_moe_weights``)
dequantizes the checkpoint's block-32 MXFP4 experts, pads each gate/up half
2304 -> 2560 and requantizes to E2M1 with block-512 FP32 scales (the gmm
layout below). The fused EP kernel reads those prepared values without
requantizing:

* :func:`make_fused_ep_moe` -- ``(x, gating, w1, w2, s1, s2, score_bias[,
  rank]) -> out`` calling ``fused_ep_moe_v2`` with the V4.1 settings below.
* :func:`gmm_scale_to_kernel` -- host relayout of the gmm layout's scales
  into the kernel's operands. Every value is bit-identical before and after.

Layout facts:

* gmm layout, per rank with ``E`` local experts, ``H = 5120``,
  ``Ip = 2560``: ``w13_weight`` uint8 ``[E, H/2, 2*Ip]``,
  ``w13_weight_scale`` f32 ``[E, H/512, 1, 2*Ip]``, ``w2_weight`` uint8
  ``[E, Ip/2, H]``, ``w2_weight_scale`` f32 ``[E, Ip/512, 1, H]``. The packing
  axis is K (axis 1): byte ``[e, j, n]`` holds K row ``2j`` in its low nibble
  and row ``2j+1`` in its high nibble
  (``dsv4_mxfp4_moe._quantize_tpu_fp4_block512_kmajor``). Codes are E2M1 with
  bit 3 the sign, the same table as ``ml_dtypes.float4_e2m1fn``.
* Gate/up order along w13's N axis: ``[gate(2304) | 0(256) | up(2304) |
  0(256)]`` (checkpoint ``w1`` -> gate_proj, ``w3`` -> up_proj; each half
  padded by ``mxfp4_tpu_util._pad_gate_up_halves_axis1``). w2's K axis is
  zero-padded at the end. The kernel reads gate as columns ``[0, inter)`` and
  up as ``[inter, 2*inter)``, so no column permutation is needed; vLLM
  epic/dsv41 builds the same order.
* Kernel FP4 operands: ``w1 [E, H, 2*Ip]``, ``w2 [E, Ip, H]`` as
  ``float4_e2m1fn``, one f32 scale per (512-row K block, output column),
  grouped ``[E, K/512, N]`` or row-padded flat ``[E * fp4_scale_rows(K, 512,
  padded=True), N]`` (K/512 rounded up to 8 rows, padding rows zero). vLLM
  serves the flat form. ``logical_intermediate_size=2304`` makes the kernel
  skip the padded gate/up columns and w2 rows.
* K32Z (``expert_format="k32z"``, ``sglang_tpu/dsv4_mxfp4_k32z.py``): the
  checkpoint's block-32 experts losslessly, no padding (``inter = 2304``):
  ``w1 [E, H, 2*inter]``, ``w2 [E, inter, H]`` float4 codes and uint8 shift
  tables flat ``[E * rows, cols]`` (``fused_moe_v2.host.k32z_table_geometry``).
  The all-gather kernel runs 256-row tiles (:data:`K32Z_CAPACITY`); push runs
  K512's push path at its 128-row tiles (:data:`CAPACITY`).
* Bridge: a uint8 gmm-layout byte becomes two ``float4_e2m1fn`` elements on
  K. On the host this is a nibble split; in JAX,
  ``lax.bitcast_convert_type(u8, float4_e2m1fn)`` appends a minor axis with
  the low nibble first, moved next to K. Torch's ``float4_e2m1fn_x2`` packs N
  instead; ``fused_ep_op.kpacked_to_npacked_fp4_bytes`` gives that byte form,
  which is what ``fused_ep_op`` serves.

Nothing here imports torch_tpu; the kernel package is imported lazily. The
host relayout of the weights, the FP32 reference and the CPU-test loaders live
in ``test/registered/unit/hardware_backend/tpu/dsv41_fused_ep_reference.py``.
"""

from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------- #
# V4.1 Flash routed-expert geometry and routing policy (official config.json:
# moe_inter_dim, n_activated_experts, score_func, route_scale, swiglu_limit;
# ModelArgs.norm_topk_prob=True, gate_temp=1.0).
# --------------------------------------------------------------------------- #
LOGICAL_INTER = 2304
TOPK = 6
RENORMALIZE = True
ROUTED_SCALING_FACTOR = 1.5
SWIGLU_LIMIT = 10.0
SCORING_FN = "sqrtsoftplus"
# Kernel call settings (as vLLM epic/dsv41 serves V4.1).
RHS_QB = 512
CAPACITY = 128
ACT_FN = "silu_and_mul_with_clamp"
DISPATCH = "all_gather"
# fused_moe_v2's point-to-point dispatch (push_fused_moe), and "auto", which
# picks one of the two per compiled shape (resolve_dispatch).
DISPATCH_PUSH = "push"
DISPATCH_AUTO = "auto"
DISPATCHES = (DISPATCH, DISPATCH_PUSH, DISPATCH_AUTO)
# auto's default bound in rows per EP rank. In the layer-3 benchmark at EP8
# (v7x, K512), push beat all-gather at 8-1024 rows per rank and lost at 2048.
PUSH_MAX_ROWS = 1024
# Expert formats (sglang_tpu/dsv4_mxfp4_k32z.py's names): the block-512 gmm
# preparation, or K32Z, whose kernel runs 256-row tiles.
EXPERT_FORMAT_K512 = "k512"
EXPERT_FORMAT_K32Z = "k32z"
# The K512 operands run with the default (gmm_v2) path's activation arithmetic
# (fused_moe_v2's WeightFormat.FP4_BQ, push only): the precision-matched DSpark
# draft MoE (draft_fused_ep_matched).
EXPERT_FORMAT_K512_BQ = "k512_bq"
K32Z_CAPACITY = 256

# host.U32_SUBLANE_TILE; repeated so the relayout needs no JAX import.
_U32_SUBLANE_TILE = 8


def fp4_scale_rows(k: int, rhs_qb: int = RHS_QB, *, padded: bool = False) -> int:
    """Mirror of ``fused_moe_v2.host.fp4_scale_rows`` (checked equal in tests)."""
    blocks = k // rhs_qb
    if not padded:
        return blocks
    return -(-blocks // _U32_SUBLANE_TILE) * _U32_SUBLANE_TILE


# --------------------------------------------------------------------------- #
# gmm layout -> kernel layout.
# --------------------------------------------------------------------------- #
def _as_float32_numpy(t) -> np.ndarray:
    if hasattr(t, "detach"):
        import torch

        t = t.detach().cpu()
        if t.dtype != torch.float32:
            raise TypeError(f"expected f32 block scales, got {t.dtype}")
        return t.contiguous().numpy()
    a = np.asarray(t)
    if a.dtype != np.float32:
        raise TypeError(f"expected f32 block scales, got {a.dtype}")
    return a


def gmm_scale_to_kernel(
    scale, *, k: int, rhs_qb: int = RHS_QB, layout: str = "flat"
) -> np.ndarray:
    """gmm-layout scale ``[E, K/qb, 1, N]`` f32 -> grouped ``[E, K/qb, N]`` or the
    row-padded flat ``[E * fp4_scale_rows(K, qb, padded=True), N]``."""
    s = _as_float32_numpy(scale)
    if s.ndim == 4:
        if s.shape[2] != 1:
            raise ValueError(f"gmm-layout scale must be [E, K/qb, 1, N], got {s.shape}")
        s = s[:, :, 0, :]
    blocks = fp4_scale_rows(k, rhs_qb)
    if s.ndim != 3 or s.shape[1] != blocks:
        raise ValueError(f"scale {s.shape} is not [E, {blocks}, N] for K={k}")
    if layout == "grouped":
        return np.ascontiguousarray(s)
    if layout != "flat":
        raise ValueError(f"layout must be 'flat' or 'grouped', got {layout!r}")
    e, _, n = s.shape
    rows = fp4_scale_rows(k, rhs_qb, padded=True)
    flat = np.zeros((e, rows, n), dtype=np.float32)
    flat[:, :blocks] = s
    return flat.reshape(e * rows, n)


# --------------------------------------------------------------------------- #
# The kernel call.
# --------------------------------------------------------------------------- #
def tuned_push_options(g_local: int) -> dict:
    """The tuned push options (the combined options of
    test_fused_ep_moe_push.py), with dispatch_ahead = the local experts per
    rank. K32Z push builds take the same options as K512 (push_options), with
    no per-bucket settings of their own."""
    return dict(
        sc_prepush=2,
        tc_exchange=True,
        onehot_slots=True,
        tail_barrier=False,
        hbm_staging=True,
        dispatch_ahead=g_local,
        matmul_scale_repeat=True,
        exchange_row_gather=True,
        bf16_sort_counts=True,
        slim_prepush_barrier=True,
        fused_dispatch_meta=True,
        table_kernel=True,
        exchange_tables=True,
        kernel_plan_tables=True,
        light_prepush=2,
        single_barrier=True,
        early_scale_scatter=2,
    )


# The push build's fixed options over tuned_push_options (either expert format:
# K32Z runs K512's push path): the V4.1 serving dispatch_ahead and the build's
# fast paths (push_fused_moe.layer_k512). split_exchange and decode_trims are
# bit-exact; decode_trims' unrouted-row skip runs at push_pad_buckets().
K512_PUSH_OPTIONS = dict(
    dispatch_ahead=25,
    onehot_scale_slab=True,
    pair_kernel=True,
    wide_pair_kernel=True,
    decode_combine=True,
    split_exchange=True,
    decode_trims=True,
)

# The push knobs push builds (K512 and K32Z) read from sglang_tpu.envs
# (SGLANG_TPU_DSV41_FUSED_EP_PUSH_<NAME>): tuned_push_options' keys with the
# V4.1 serving defaults, plus the K512 build's tunable fast paths.
PUSH_ENV_OPTIONS = (
    "tc_exchange",
    "tail_barrier",
    "matmul_scale_repeat",
    "exchange_row_gather",
    "bf16_sort_counts",
    "slim_prepush_barrier",
    "fused_dispatch_meta",
    "table_kernel",
    "exchange_tables",
    "kernel_plan_tables",
    "small_rung",
    "small_rung_max_rows",
    "tables_ep_major",
    "wide_pad",
    "single_barrier",
    "early_scale_scatter",
    "large_schedule_min_rows",
)


def push_pad_buckets() -> tuple[int, ...]:
    """SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAD_ROWS' buckets, ascending."""
    from sglang_tpu.envs import envs as tpu_envs

    spec = tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAD_ROWS.get() or ""
    return tuple(sorted(int(b) for b in spec.replace(" ", "").split(",") if b))


def push_env_options() -> dict:
    """The push options (K512 and K32Z): K512_PUSH_OPTIONS and the ones
    SGLANG_TPU_DSV41_FUSED_EP_PUSH_<NAME> sets, plus shared_absmax_reuse while SGLANG_TPU_DSV41_FUSED_EP_SHARED_ABSMAX_REUSE is
    on (left out when off, so the default options are unchanged)."""
    from sglang_tpu.envs import envs as tpu_envs

    options = dict(K512_PUSH_OPTIONS)
    options.update(
        (
            name,
            getattr(tpu_envs, f"SGLANG_TPU_DSV41_FUSED_EP_PUSH_{name.upper()}").get(),
        )
        for name in PUSH_ENV_OPTIONS
    )
    # The decode combine's unrouted-row skip runs only at the buckets
    # push_pad_rows pads up to: a full bucket pays for the skip check.
    options["decode_skip_rows"] = push_pad_buckets()
    if tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_SHARED_ABSMAX_REUSE.get():
        options["shared_absmax_reuse"] = True
    return options


def push_options(g_local: int, env_options: dict | None = None) -> dict:
    """The push options of one build, either expert format (K32Z runs K512's
    push path): :func:`tuned_push_options` plus the fast paths, from
    ``env_options`` (default: :func:`push_env_options` now)."""
    options = tuned_push_options(g_local)
    options.update(push_env_options() if env_options is None else env_options)
    return options


def resolve_dispatch(dispatch: str, *, rows_per_rank: int, push_max_rows: int) -> str:
    """The dispatch one compiled shape runs: "auto" pushes while the bucket has
    at most ``push_max_rows`` rows per EP rank and all-gathers above."""
    if dispatch != DISPATCH_AUTO:
        return dispatch
    return DISPATCH_PUSH if rows_per_rank <= push_max_rows else DISPATCH


def make_fused_ep_moe(
    mesh,
    *,
    ep: int | None = None,
    topk: int = TOPK,
    renormalize: bool = RENORMALIZE,
    routed_scaling_factor: float = ROUTED_SCALING_FACTOR,
    logical_intermediate_size: int | None = LOGICAL_INTER,
    capacity: int | None = None,
    rhs_qb: int = RHS_QB,
    act_fn: str = ACT_FN,
    scoring_fn: str = SCORING_FN,
    sharded_plan: bool = True,
    kernel_fn=None,
    jit: bool = True,
    expert_format: str = EXPERT_FORMAT_K512,
    dispatch: str = DISPATCH,
    push_max_rows: int = PUSH_MAX_ROWS,
    shared_limit: float | None = None,
    axis_name: str | None = None,
    bq_tile_k: tuple[int, int] | None = None,
    shared_k_shards: int = 0,
    return_routing: bool = False,
):
    """Return ``(x, gating, w1, w2, w1_scale, w2_scale, score_bias[, rank]) -> out``.

    x bf16 [T, H] and gating f32 [T, E] raw router logits, both sharded on the
    1-D EP mesh with T % ep == 0; padding rows carry all -inf logits and come
    back exactly zero. w1/w2 float4 and their scales sharded on the experts
    (the kernel FP4 operands in the module docstring). score_bias f32 [E]
    replicated (the gate's e_score_correction_bias; selection only). Output
    [T, H] in x's dtype, sharded like x.

    Settings mirror vLLM epic/dsv41's V4.1 layer except
    ``preprocess_topology`` (None here; vLLM passes
    ``prepare_moe_preprocessing(mesh)``). Tokens are exchanged with
    ``dispatch`` (below). ``rank`` is optional: left out (None), the kernel layer
    builds the rank operand itself under a plain ``jax.jit``; a torch_tpu
    export must pass it as an int32 ``[ep, 1]`` operand sharded on the mesh
    axis (see fused_ep_op.py). ``kernel_fn`` replaces ``fused_ep_moe_v2``
    (tests).

    ``expert_format`` "k512" takes the FP4 block-512 operands; "k32z" the K32Z
    operands, where ``logical_intermediate_size`` can only be the operands' own
    (they carry no padding). ``capacity`` (the tile rows) defaults to
    :data:`CAPACITY`, except that a K32Z shape that all-gathers runs
    :data:`K32Z_CAPACITY`. K32Z push runs K512's push path, at most
    :data:`CAPACITY` rows a tile.

    ``dispatch`` exchanges the tokens with :data:`DISPATCH` (all-gather, the
    default), "push" or "auto" (:func:`resolve_dispatch` on each traced
    shape's rows per EP rank against ``push_max_rows``). A push call uses
    :func:`push_options` for the operands' local experts. It runs the
    kernel's fused stage without the push layer's optional fused shared
    expert, so the output stays the routed experts alone, as on all-gather.
    ``weight_offset`` (i32 [1], push only): w1 / w2 and their scales are a
    stack of several layers' tables and this layer's local expert e is read
    in place at row weight_offset + e.

    ``expert_format`` "k512_bq" (push only) takes the K512 operands and runs
    the default gmm_v2 path's activation arithmetic at ``bq_tile_k`` = gmm_v2's
    (GEMM1, GEMM2) k tiles (fused_moe_v2.WeightFormat.FP4_BQ). ``shared_k_shards``
    (with ``shared_limit``): the shared down weight's scale is [shards, H], its
    K quantized per shard as a TP-sharded shared expert quantizes it. A k512_bq
    op leaves the router weights unscaled and multiplies the combined routed
    output by ``routed_scaling_factor`` in BF16 before the shared add (the
    default path's order); it needs the in-op shared expert. ``return_routing``
    (k512_bq only, diagnostic): the op returns (out, top-k ids, combine weights).
    """
    import jax
    import jax.numpy as jnp

    from sglang_tpu.moe.pallas import fused_moe_v2 as package

    if dispatch not in DISPATCHES:
        raise ValueError(f"dispatch must be one of {DISPATCHES}, got {dispatch!r}")
    if dispatch == DISPATCH_AUTO and push_max_rows < 1:
        raise ValueError(f"push_max_rows must be >= 1, got {push_max_rows}")
    if axis_name is None:
        (axis,) = mesh.axis_names
    else:
        axis = axis_name
    mesh_ep = mesh.shape[axis]
    # A mesh with more axes: a push op addressing peers along `axis` alone.
    axis_kw = {} if len(mesh.axis_names) == 1 else {"axis_name": axis}
    if ep is None:
        ep = mesh_ep
    if ep != mesh_ep:
        raise ValueError(f"ep={ep} but the mesh axis {axis!r} has {mesh_ep} devices")
    if kernel_fn is None:
        kernel_fn = package.fused_ep_moe_v2
    # A traced shape that pushes takes push_capacity: K32Z push runs K512's
    # push path, whose tables and combine kernels take 128-row tiles.
    push_capacity = CAPACITY if capacity is None else capacity
    if (
        expert_format == EXPERT_FORMAT_K32Z
        and dispatch != DISPATCH
        and push_capacity > CAPACITY
    ):
        raise ValueError(
            f"K32Z push runs K512's push path at tiles of at most {CAPACITY} "
            f"rows; got capacity {push_capacity}"
        )
    if expert_format == EXPERT_FORMAT_K512:
        weight_format = package.WeightFormat.FP4
        capacity = CAPACITY if capacity is None else capacity
    elif expert_format == EXPERT_FORMAT_K32Z:
        weight_format = package.WeightFormat.K32Z
        capacity = K32Z_CAPACITY if capacity is None else capacity
    elif expert_format == EXPERT_FORMAT_K512_BQ:
        if dispatch != DISPATCH_PUSH or bq_tile_k is None:
            raise ValueError(
                "expert_format k512_bq needs dispatch='push' and bq_tile_k"
            )
        weight_format = package.WeightFormat.FP4_BQ
        capacity = CAPACITY if capacity is None else capacity
    else:
        raise ValueError(
            f"expert_format must be {EXPERT_FORMAT_K512!r} or "
            f"{EXPERT_FORMAT_K32Z!r}, got {expert_format!r}"
        )
    mesh_ep_ranks = tuple(range(ep))
    # shared_limit: the replicated shared expert runs inside the push op (its
    # SwiGLU clamp limit), and the op returns shared + routed in one output,
    # the add folded into the combine. The routed scale is already applied
    # inside the kernel, so the fold's scale is 1.0 (an exact multiply).
    if shared_limit is not None and dispatch != DISPATCH_PUSH:
        raise ValueError("the in-op shared expert needs dispatch='push'")
    if (bq_tile_k is not None) != (expert_format == EXPERT_FORMAT_K512_BQ):
        raise ValueError("bq_tile_k is set exactly for expert_format k512_bq")
    if shared_k_shards and shared_limit is None:
        raise ValueError("shared_k_shards needs the in-op shared expert")
    matched = {}
    if bq_tile_k is not None:
        matched["bq_tile_k"] = tuple(int(t) for t in bq_tile_k)
    if shared_k_shards:
        matched["shared_k_shards"] = int(shared_k_shards)
    if return_routing:
        if bq_tile_k is None:
            raise ValueError("return_routing is the matched (k512_bq) router check")
        matched["return_routing"] = True
    # The push knobs (K512's, for either format) are read once, here, so every
    # shape this builder traces uses the same options (they are not in the
    # op's key).
    env_options = push_env_options() if dispatch != DISPATCH else None

    def moe(
        x,
        gating,
        w1,
        w2,
        w1_scale,
        w2_scale,
        score_bias,
        rank=None,
        expert_slot=None,
        expert_load=None,
        shared=None,
        topk_ids=None,
        topk_weights=None,
        weight_offset=None,
        x_scale=None,
        out_dtype=None,
    ):
        # Static placement (expert_slot) and load accounting (expert_load) only
        # when given, so the default call is unchanged.
        placement = {}
        if topk_ids is not None:
            # Precomputed routing (ids, and optionally weights used as given):
            # e.g. one core's local partial of a layer routed over all experts.
            placement["hash_topk_ids"] = topk_ids
            if topk_weights is not None:
                placement["hash_topk_weights"] = topk_weights.astype(jnp.float32)
        if expert_slot is not None:
            placement["expert_slot"] = expert_slot
        if expert_load is not None:
            placement["expert_load"] = expert_load
        # Stacked weight tables read in place (push only): the local experts
        # are the gating's columns, not the tables' rows.
        if weight_offset is not None:
            placement["weight_offset"] = weight_offset
        if x_scale is not None:
            placement["x_scale"] = x_scale
        if out_dtype is not None:
            placement["out_dtype"] = out_dtype
        routed = w1.shape[0] if weight_offset is None else gating.shape[1]
        # Static per traced shape: x holds every rank's rows.
        chosen = resolve_dispatch(
            dispatch, rows_per_rank=x.shape[0] // ep, push_max_rows=push_max_rows
        )
        push = {}
        if chosen == DISPATCH_PUSH:
            push["push_options"] = push_options(routed // ep, env_options)
        if (shared is None) != (shared_limit is None):
            raise ValueError(
                "pass the shared operands exactly when shared_limit is set"
            )
        if shared is not None:
            push["shared_expert"] = tuple(shared)
            push["shared_limit"] = float(shared_limit)
            # k512_bq: the default path's routed scale, a BF16 multiply of the
            # combined routed output before the shared add (deepseek_v2
            # forward_normal); the router weights stay unscaled.
            push["shared_output_scale"] = (
                float(routed_scaling_factor) if bq_tile_k is not None else 1.0
            )
        elif bq_tile_k is not None:
            raise ValueError("expert_format k512_bq runs with the in-op shared expert")
        return kernel_fn(
            x,
            w1,
            w2,
            w1_scale,
            w2_scale,
            gating.astype(jnp.float32),
            topk=topk,
            renormalize=renormalize,
            mesh=mesh,
            capacity=push_capacity if chosen == DISPATCH_PUSH else capacity,
            weight_format=weight_format,
            rhs_qb=rhs_qb,
            act_fn=act_fn,
            rank=rank,
            mesh_ep_ranks=mesh_ep_ranks,
            sharded_plan=sharded_plan,
            scoring_fn=scoring_fn,
            score_bias=score_bias.astype(jnp.float32),
            routed_scaling_factor=(
                1.0 if bq_tile_k is not None else routed_scaling_factor
            ),
            logical_intermediate_size=logical_intermediate_size,
            preprocess_topology=None,
            dispatch=chosen,
            **placement,
            **push,
            **axis_kw,
            **matched,
        )

    return jax.jit(moe) if jit else moe
