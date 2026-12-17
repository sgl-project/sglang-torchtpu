# SPDX-License-Identifier: Apache-2.0
"""Precision-matched fused EP for the DeepSeek-V4.1 DSpark draft's MoE layers.

Opt-in with ``SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED=1`` on top of
``SGLANG_TPU_DSV41_DRAFT_FUSED_EP=1`` (push dispatch). Target layers never take
it, and with the switch off nothing here runs.

A matched draft layer keeps the fused EP op's routing, push dispatch and combine
(padding rows route nowhere as on the fused path), with the default draft path's
arithmetic at every step (the reference is ``draft_moe_matched_ref``):

- router: topk.biased_topk_impl's precision as torch_tpu lowers it: BF16 exp,
  BF16 log1p (x > 20 passes through) and BF16 sqrt, then the f32 correction bias
  added for selection, the selected
  unbiased scores renormalized in f32 by (sum + 1e-20) and rounded to BF16
  (layer_k512.bq_router_scores); no routed scale in the weights;
- weights: the K512 form (block-512 FP4, f32 block scales), also under
  ``SGLANG_TPU_DSV41_EXPERT_FORMAT=k32z``;
- dispatch: the BF16 token rows (no FP8 on the wire); the expert quantizes them
  to FP8 per row and per 512 columns with gmm_v2's formula, and sums each
  GEMM's blocks in BF16 in gmm_v2's order and k tiles (:func:`tile_k`);
- combine: the BF16 expert outputs (no FP8 on the wire) times the BF16 weights,
  summed in f32 and cast to BF16, then times the routed scale in BF16
  (deepseek_v2 forward_normal), then plus the BF16 shared output;
- shared expert: inside the op on the rank's own rows, with the default
  TP-sharded layer's quantization and activation: gate_up as replicated (it is
  column parallel), the TPU module's clamped SwiGLU (SiLU rounded to BF16, then
  times up), the down projection per K shard of I / tp columns (per-row
  activation scale and per-(output row, shard) weight scale, built at load from
  the dequantized block-FP8 checkpoint weight), the BF16 shard partials summed
  in f32 (fp8_swiglu_mlp.fp8_swiglu_mlp_k_shards).

The kernel side is fused_moe_v2's ``WeightFormat.FP4_BQ``
(``kernel.expert_ffn_blockquant``).

Reduction order (the one difference, by design): the default path adds each
owner rank's scaled routed partial (its local experts only) to that rank's
shared shard partial in BF16 and all-reduces the per-rank sums; the matched op
sums a row's k expert outputs in f32 with one BF16 rounding, scales once and
adds the summed shared output once. Every per-expert output, the routing, each
owner's scaled routed partial and each shared shard partial match bitwise (the
guarantee); the final output's reduction-order difference has no useful
analytic bound (under cancellation it is large relative to the result), so it
is measured and held to an empirical tolerance on realistic rows in
test_dsv41_draft_fused_ep_matched_op.py.

Excess precision: XLA may keep f32 between BF16 ops and drop BF16 converts
unless xla_allow_excess_precision is false, which the served torch_tpu export
does not set. Every BF16 rounding of the matched path's XLA code (router scores,
router weights, the combine fold with the routed scale, the shared expert's
activation and partials) is a lax.reduce_precision on f32
(layer_k512.bf16_round, fp8_swiglu_mlp._bf16_round), which XLA keeps. The expert
body is a Pallas (Mosaic) kernel, whose BF16 converts are explicit.
SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK (draft_router_check)
checks the served routing against the default router on the device.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

from sglang_tpu.envs import envs as tpu_envs

logger = logging.getLogger(__name__)

# gmm_v2's lhs quantization block (gmm_v2.make_gmm_configs).
QB = 512
# Rows the tile resolution traces gmm_v2's configs at: its k tile does not
# depend on the row count (calculate_tiling caps only tile_m by it; the FP4 GMM2
# lookup's k tile is a function of K alone).
_TILE_ROWS = 1024


def enabled() -> bool:
    return bool(tpu_envs.SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED.get())


def check_env() -> None:
    """Startup check: the matched draft MoE runs only on the draft's push fused EP,
    with the K512 experts and gmm_v2's BF16 scales."""
    from sglang_tpu.models.deepseek_v41 import draft_router_check

    draft_router_check.check_env()
    if not enabled():
        return
    from sglang_tpu import dsv4_mxfp4_k32z as k32z
    from sglang_tpu.models.deepseek_v41 import fused_ep as fe

    if not tpu_envs.SGLANG_TPU_DSV41_DRAFT_FUSED_EP.get():
        raise ValueError(
            "SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED=1 needs "
            "SGLANG_TPU_DSV41_DRAFT_FUSED_EP=1."
        )
    dispatch = str(tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_DISPATCH.get()).strip().lower()
    if dispatch != fe.DISPATCH_PUSH:
        raise ValueError(
            "SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED=1 needs "
            f"SGLANG_TPU_DSV41_FUSED_EP_DISPATCH=push (got {dispatch!r}): the matched "
            "draft MoE exists on the push op only."
        )
    if k32z.draft_expert_format() == k32z.K32Z:
        raise ValueError(
            "SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED=1 runs the draft on the K512 "
            "experts; unset SGLANG_TPU_DSV41_DRAFT_EXPERT_FORMAT=k32z."
        )
    if tpu_envs.SGLANG_TPU_FP8_MOE_FP32_SCALES.get():
        raise ValueError(
            "SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED=1 reproduces gmm_v2's BF16 "
            "block scaling; SGLANG_TPU_FP8_MOE_FP32_SCALES=1 changes it."
        )
    tile_k_override()  # refuses a malformed value now


def tile_k_override() -> Optional[tuple[int, int]]:
    """``SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_TILE_K`` as (k1, k2), or None."""
    spec = str(tpu_envs.SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_TILE_K.get() or "")
    spec = spec.replace(" ", "")
    if not spec:
        return None
    parts = spec.split(",")
    if len(parts) != 2 or not all(p.isdigit() and int(p) > 0 for p in parts):
        raise ValueError(
            "SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_TILE_K must be 'k1,k2' (gmm_v2's "
            f"GEMM1 and GEMM2 k tiles), got {spec!r}"
        )
    k1, k2 = (int(p) for p in parts)
    if k1 % QB or k2 % QB:
        raise ValueError(
            f"SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_TILE_K={spec}: k tiles must be "
            f"multiples of {QB}"
        )
    return k1, k2


def _gmm_tile_k(k: int, n: int, n_local: int, tile_info) -> tuple[int, object]:
    """(tile_k, configs) gmm_v2 runs for one packed-FP4 MoE GEMM of this shape."""
    import jax
    import jax.numpy as jnp

    from sglang_tpu.moe.pallas import gmm_v2

    s = jax.ShapeDtypeStruct
    cfgs = gmm_v2.make_gmm_configs(
        s((_TILE_ROWS, k), jnp.bfloat16),
        s((n_local, k // 2, n), jnp.uint8),
        s((n_local, k // QB, 1, n), jnp.float32),
        None,
        s((n_local,), jnp.int32),
        s((1,), jnp.int32),
        tile_info=tile_info,
        vmem_limit_bytes=gmm_v2.default_vmem_limit_bytes(),
        out_dtype=jnp.bfloat16,
        acc_dtype=None,
        maybe_quantize_lhs=True,
        zero_initialize=True,
        packed_fp4=True,
    )
    return int(cfgs.tiles.tile_k), cfgs


def resolve_gmm_tile_k(hidden: int, inter_padded: int, n_local: int):
    """gmm_v2's (GEMM1, GEMM2) k tiles on the default draft path
    (fused_moe_op._fused_moe_jax with packed FP4 experts), from gmm_v2's own
    tiling: GEMM1 calculate_tiling, GEMM2 the packed-FP4 lookup, both through
    fused_moe_op's k-tile constraints. Needs the TPU (calculate_tiling reads its
    VMEM size). Also checks the configs it reads the tiles from: a BF16
    accumulator and a 512-column lhs block."""
    import jax
    import jax.numpy as jnp

    from sglang_tpu.moe.pallas import fused_moe_op as fmo
    from sglang_tpu.moe.pallas import gmm_v2

    tk1, cfgs1 = _gmm_tile_k(
        hidden,
        2 * inter_padded,
        n_local,
        fmo._dividing_tile_k(fmo._vmem_safe_packed_tile_n(gmm_v2.calculate_tiling)),
    )
    s = jax.ShapeDtypeStruct
    gmm2_source = fmo._gmm2_tile_source(
        s((_TILE_ROWS, inter_padded), jnp.bfloat16),
        s((n_local, inter_padded // 2, hidden), jnp.uint8),
        s((n_local, inter_padded // QB, 1, hidden), jnp.float32),
        n_local,
        w2_packed=True,
    )
    tk2, cfgs2 = _gmm_tile_k(
        inter_padded,
        hidden,
        n_local,
        fmo._dividing_tile_k(fmo._vmem_safe_packed_tile_n(gmm2_source)),
    )
    for cfgs in (cfgs1, cfgs2):
        if (
            cfgs.acc_dtype != jnp.bfloat16
            or cfgs.lhs_cfgs.quant_block_size != QB
            or cfgs.lhs_cfgs.row_scale
            or cfgs.rhs_cfgs.quant_block_size != QB
        ):
            raise ValueError(
                "SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED: gmm_v2 does not run the "
                f"arithmetic the matched body reproduces here: {cfgs}"
            )
    return tk1, tk2


def tile_k(hidden: int, inter_padded: int, n_local: int) -> tuple[int, int]:
    """The (GEMM1, GEMM2) k tiles a matched layer groups its block sums by:
    gmm_v2's own tiling for the draft's shapes, resolved under the export's TPU
    metadata (pallas_export.tpu_info_for_cpu_export: preparation runs before any
    TPU context is set up). SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_TILE_K, when
    set, is a check: it must equal the resolved tiles (a different grouping would
    no longer be the default path's arithmetic)."""
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    override = tile_k_override()
    try:
        with tpu_info_for_cpu_export():
            tiles = resolve_gmm_tile_k(hidden, inter_padded, n_local)
    except Exception as exc:
        raise ValueError(
            "SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED: could not resolve gmm_v2's k "
            f"tiles for hidden {hidden}, intermediate {inter_padded} ({exc!r})"
        ) from exc
    if override is not None and tuple(override) != tuple(tiles):
        raise ValueError(
            "SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_TILE_K="
            f"{override[0]},{override[1]} is not the default path's tiling "
            f"{tiles[0]},{tiles[1]}; unset it"
        )
    for t, k in zip(tiles, (hidden, inter_padded)):
        if t % QB or k % t:
            raise ValueError(
                f"SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED: k tile {t} is not a "
                f"multiple of {QB} dividing {k}"
            )
    return int(tiles[0]), int(tiles[1])


# --------------------------------------------------------------------------- #
# Shared expert: the down projection quantized per K shard.
# --------------------------------------------------------------------------- #
def mark_shared_down(moe: torch.nn.Module) -> None:
    """At construction (before the weights load): have the draft layer's
    replicated shared down projection also keep its block-FP8 checkpoint weight
    quantized per K shard, ``moe.tp_size`` shards (the default placement's TP)."""
    from sglang_tpu.fp8_linear import K_SHARDS_ATTR

    mlp = getattr(moe, "shared_experts", None)
    if mlp is None:
        return
    tp = int(getattr(moe, "tp_size", 0) or 0)
    if tp > 1:
        setattr(mlp.down_proj, K_SHARDS_ATTR, tp)


def shared_problems(moe: torch.nn.Module) -> list[str]:
    """Why the matched in-op shared expert cannot run this layer's shared expert
    (empty when it can): the in-op FP8 SwiGLU, with the down weight kept per K
    shard at load."""
    from sglang_tpu.models.deepseek_v41 import fused_ep_op

    if getattr(moe, "shared_experts", None) is None:
        return ["no shared expert"]
    _, problems = fused_ep_op._shared_inop_check(moe)
    down = moe.shared_experts.down_proj
    w = getattr(down, "weight_k_shards", None)
    s = getattr(down, "weight_k_shard_scale", None)
    if w is None or s is None:
        problems.append(
            "the down projection kept no per-K-shard weight (it was not marked "
            "before loading, or its checkpoint is not block FP8)"
        )
    elif (
        w.dtype != torch.float8_e4m3fn
        or s.dtype != torch.float32
        or s.dim() != 2
        or tuple(w.shape) != tuple(down.weight.shape)
        or s.shape[1] != w.shape[1]
        or w.shape[0] % s.shape[0]
    ):
        problems.append("the per-K-shard down weight has the wrong form")
    return problems


def shared_k_shards(moe: torch.nn.Module) -> int:
    return int(moe.shared_experts.down_proj.weight_k_shard_scale.shape[0])


def shared_operands(moe: torch.nn.Module) -> list:
    """(w13 [H, 2I] fp8, s13 [2I] f32, w2 [I, H] fp8 per K shard, s2 [tp, H] f32)."""
    mlp = moe.shared_experts
    return [
        mlp.gate_up_proj.weight,
        mlp.gate_up_proj.weight_scale.reshape(-1),
        mlp.down_proj.weight_k_shards,
        mlp.down_proj.weight_k_shard_scale,
    ]


def reason(tiles: tuple[int, int], shards: int) -> str:
    """The engagement line's reason for a matched layer."""
    return (
        f"matched act=block512 wire=bf16 weights=k512 shared=tp{shards}eq "
        f"tile_k={tiles[0]},{tiles[1]}"
    )
