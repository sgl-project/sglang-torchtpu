# SPDX-License-Identifier: Apache-2.0
# NOTE: do *not* add `from __future__ import annotations` here: the op body
# built in `_make_jax_fn` is registered through
# `sglang_tpu.pallas_jax_op.cpu_export_jax_op`, which inspects
# `param.annotation is jax.Array`.
"""DeepSeek-V4.1 Flash routed experts on ``fused_ep_moe_v2`` inside SGLang.

Opt-in with ``SGLANG_TPU_DSV41_FUSED_EP=1`` (``sglang_tpu.envs``). Off, nothing in
this module runs: the plugin hook that calls it
(``sglang_tpu/models/deepseek_v41/hooks.py``) is not registered.

With the switch off, every V4.1 MoE layer under attention DP8 + EP8 gathers
all ranks' hidden states (``dp_gather_replicate``), runs gate, top-k and
gmm_v2 on the gathered rows, all-reduces the expert sums and scatters each
rank its rows back (``NonCudaDecoderMixin._run_moe_ffn_dp_sync`` in
``sglang.srt.models.deepseek_v4_platform_stage``). With it
on, preparation sets ``mlp.dp_local_forward`` on every eligible layer;
``_run_moe_ffn_dp_sync`` calls it with this rank's own rows, and it:

1. computes the router logits of this rank's own rows with the layer's own
   ``MoEGate`` (same matmul and dtype as today), upcast to FP32;
2. sets the logits of padding rows to -inf (rows at or past
   ``forward_batch.num_token_non_padded``, this rank's real row count), so the
   kernel routes them nowhere and returns exact zeros for them;
3. calls one custom op that runs ``fused_ep_moe_v2`` over the EP mesh: the
   kernel exchanges FP8 tokens itself, applies sqrt(softplus) scoring with the
   correction bias, renormalized top-6, the routed scale 1.5 (once, inside the
   kernel) and the clamped SwiGLU, and returns this rank's rows;
4. adds the replicated (TP1, ``SGLANG_SHARED_EXPERT_TP1=1``) shared expert
   computed on the same local rows.

No DP gather, scatter or post-experts all-reduce runs for such a layer.

Every rank calls the op with the same row count. Attention DP on TPU only runs
``DpPaddingMode.MAX_LEN``: ``prepare_mlp_sync_batch`` sets every rank's count
to the cross-rank maximum, the compile shim pads every rank to the same token
bucket (``_dp_attn_compute_padding`` / ``_dp_attn_apply_bucket_metadata`` set
``global_num_tokens_cpu = [bucket] * dp``), and idle ranks are materialized as
dummy decode rows (``_match_busiest_dp_decode_rows``) or a dummy extend
(``materialize_dp_idle_extend``) before that padding.
:func:`check_equal_dp_rows` asserts it at trace time.

Weights. The gmm preparation
(``sglang_tpu/dsv4_mxfp4_moe.py:prepare_tpu_dsv4_mxfp4_moe_weights``) leaves
gmm_v2 operands, the gmm layout: ``w13_weight`` uint8 ``[E, H/2, 2*Ip]``
packed along K (low nibble = even K row), ``w13_weight_scale`` f32
``[E, H/512, 1, 2*Ip]``, ``w2_weight`` uint8 ``[E, Ip/2, H]``,
``w2_weight_scale`` f32 ``[E, Ip/512, 1, H]`` (H=5120, Ip=2560, E=48 per
rank: ~0.94 GB per layer per rank). Both layouts cannot be kept, so
:func:`prepare_moe_layer_for_fused_ep` replaces them, one tensor at a time,
by the kernel's operands:

* weights as ``torch.float4_e2m1fn_x2`` ``[E, K, N/2]``: the same 4 bits per
  value, packed along N with the low nibble = even column. TorchTPU's JAX
  bridge presents a ``float4_e2m1fn_x2 [..., N/2]`` tensor to JAX as
  ``float4_e2m1fn [..., N]`` (``pallas_jax_op._jax_placeholder_with_sharding``
  doubles the last axis), which is the dtype and ``[E, K, N]`` shape the kernel
  takes, so nothing is relaid out per call. Keeping the gmm layout's K-packed
  uint8 would need a nibble transpose of the whole weight inside every call.
  It is the same storage the NVFP4 fused-RS path serves
  (``fp4_moe._transpose_packed_fp4`` + ``_materialize_packed_fp4``), and costs
  the same bytes as the gmm layout's uint8. The relayout is bit-exact (no
  requantization).
* scales as f32 row-padded flat ``[E * fp4_scale_rows(K, 512, padded=True),
  N]`` (``[E*16, 2*Ip]`` and ``[E*8, H]``): the form vLLM serves; a 2-D
  buffer has one device layout, so the kernel never relays it out. Built on
  the host and moved to the device (a host-moved buffer is not
  re-materialized before every compiled call, see ``fp8_moe._own_storage``).

The weight relayout runs on the parameter's device, a few experts at a time
into a new buffer; the old parameter is freed before the float4 copy is made,
so the load holds at most one extra copy of the tensor being converted (0.63 GB
for w13 at V4.1 Flash size) plus one chunk's temporaries. Steady state: the
same weight bytes as the gmm layout, plus ~9 MB per layer for the padded scale
rows.

With ``SGLANG_TPU_DSV41_EXPERT_FORMAT=k32z`` the gmm preparation is deferred to
this step (``sglang_tpu/dsv4_mxfp4_k32z.py``): eligible layers take the K32Z
operands, converted losslessly from the checkpoint experts, and every other
deferred layer gets the gmm layout here. The K32Z codes are relaid out to
``float4_e2m1fn_x2 [E, K, N/2]`` like the gmm layout's (no padding: N = 2 *
2304 for w1), and the uint8 shift tables go flat, ``[E * rows, cols]``, built
on the host and moved to the device like the scales above. Their op is built
with ``weight_format=K32Z`` and 4-bit gate/up shift fields
(``k32z.SERVING_GATE_UP_BITS``). A shape it all-gathers runs 256-row tiles; a
shape it pushes runs K512's push path at 128-row tiles, with K512's push
options, padding and in-op shared expert (only the expert FFN differs). The
field width and the tile rows are in its name.

``SGLANG_TPU_DSV41_FUSED_EP_DISPATCH`` sets how the op exchanges tokens:
``all_gather`` (the default), ``push`` (fused_moe_v2's push dispatch with
``fused_ep.push_options``) or ``auto``, decided statically per compiled
shape: push while the token bucket has at most ``fused_ep.PUSH_MAX_ROWS`` rows
per EP rank, all-gather above.
Either expert format takes either dispatch. Push and auto are in the op's key
and name (an all-gather op's are the format's plain ones), so their compiled
programs never mix. The op calls the kernel's fused stage only, and the shared
expert stays outside the op as above.

DSpark draft stages (NextN MoE layers, built from the drafter's own config:
its routed-expert count and top-k) keep gmm_v2 unless
``SGLANG_TPU_DSV41_DRAFT_FUSED_EP=1``, which needs the drafter's TARGET_LAYOUT
and live-row masking. A draft layer then runs the same op on the draft block's
rows (padded bs x draft width per rank), routing only the live requests' rows
(:func:`draft_live_rows`); with push dispatch, forwards above
``fused_ep.PUSH_MAX_ROWS`` rows take the all-gather op instead.

With ``SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED=1`` (push dispatch) a draft layer
runs the matched op instead (``draft_fused_ep_matched``): K512 operands (a K32Z
deferral is finished as K512 first), expert format ``k512_bq`` with gmm_v2's k
tiles and the in-op shared expert with its down projection per K shard, in a
14-field key; it pushes every size. Target layers never take it.
"""

import contextlib
import functools
import logging
from threading import Lock
from typing import Callable, Optional

import torch

from sglang_tpu import dsv4_mxfp4_k32z as k32z
from sglang_tpu.models.deepseek_v41 import draft_fused_ep_matched as matched_mod
from sglang_tpu.models.deepseek_v41 import fused_ep as fe

logger = logging.getLogger(__name__)

# Set on a DeepseekV2MoE once its experts carry the fused-EP operands, together
# with its ``dp_local_forward`` (the seam in _run_moe_ffn_dp_sync).
READY_ATTR = "_tpu_dsv41_fused_ep_ready"
_KEY_ATTR = "_tpu_dsv41_fused_ep_key"
_RANK_ATTR = "_tpu_dsv41_fused_ep_ep_rank"
# True on a prepared DSpark draft (NextN) layer.
_DRAFT_ATTR = "_tpu_dsv41_fused_ep_draft"
# A push draft layer's all-gather op key for forwards above fe.PUSH_MAX_ROWS
# rows per rank (no push probe covers them); None elsewhere.
_LARGE_KEY_ATTR = "_tpu_dsv41_fused_ep_large_key"

# Buffers registered on the FusedMoE (``moe.experts``).
W1, W2, W1_SCALE, W2_SCALE, RANK = (
    "_fused_ep_w1",
    "_fused_ep_w2",
    "_fused_ep_w1_scale",
    "_fused_ep_w2_scale",
    "_fused_ep_rank",
)
# int32 [E, 1] logical -> physical slot table of a placed layer (expert_layout).
EXPERT_SLOT = "_fused_ep_expert_slot"

_DEFAULT_MESH_AXIS = "ep"
_EXPERTS_PER_CHUNK = 8

_OPS: dict[tuple, Callable] = {}
_OPS_LOCK = Lock()
# Test hook: replaces fused_ep_moe_v2 in ops built while set (kernel_override).
_KERNEL_FN: Optional[Callable] = None
# sglang_tpu.rank_local.traced_rank, resolved at preparation (needs torch_tpu).
_TRACED_RANK: Optional[Callable] = None


def is_dsv41_fused_ep_enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_FUSED_EP.get())


def is_dsv41_draft_fused_ep_enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_DRAFT_FUSED_EP.get())


def check_dsv41_fused_ep_env() -> None:
    """Refuse the switches without their prerequisites at startup; the per-layer
    check would refuse every V4.1 MoE layer only once the weights have loaded."""
    from sglang.srt.environ import envs
    from sglang_tpu.dsv4_mxfp4_k32z import check_expert_format_env
    from sglang_tpu.envs import envs as tpu_envs

    if is_dsv41_fused_ep_enabled() and not envs.SGLANG_SHARED_EXPERT_TP1.get():
        raise ValueError(
            "SGLANG_TPU_DSV41_FUSED_EP=1 needs SGLANG_SHARED_EXPERT_TP1=1 (the "
            "fused EP layers add a replicated shared expert on each rank's own "
            "rows). Set SGLANG_SHARED_EXPERT_TP1=1."
        )
    if is_dsv41_draft_fused_ep_enabled():
        if not is_dsv41_fused_ep_enabled():
            raise ValueError(
                "SGLANG_TPU_DSV41_DRAFT_FUSED_EP=1 needs SGLANG_TPU_DSV41_FUSED_EP=1."
            )
        # Unmasked, the drafter's padding rows all route to the same top-k
        # experts, which overloads those experts' shards in every draft layer.
        if not tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS.get():
            raise ValueError(
                "SGLANG_TPU_DSV41_DRAFT_FUSED_EP=1 needs "
                "SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS=1 (the draft layers must "
                "route only the live requests' rows)."
            )
    check_expert_format_env()
    matched_mod.check_env()
    dispatch = selected_dispatch()
    if dispatch != fe.DISPATCH and not is_dsv41_fused_ep_enabled():
        raise ValueError(
            f"SGLANG_TPU_DSV41_FUSED_EP_DISPATCH={dispatch} needs "
            "SGLANG_TPU_DSV41_FUSED_EP=1 (gmm_v2 has no dispatch to choose)."
        )


def selected_dispatch() -> str:
    """``SGLANG_TPU_DSV41_FUSED_EP_DISPATCH``, validated. Every rank reads the
    same environment, so every rank builds the same op (a collective)."""
    from sglang_tpu.envs import envs as tpu_envs

    dispatch = str(tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_DISPATCH.get()).strip().lower()
    if dispatch not in fe.DISPATCHES:
        raise ValueError(
            f"SGLANG_TPU_DSV41_FUSED_EP_DISPATCH must be one of {fe.DISPATCHES}, "
            f"got {dispatch!r}"
        )
    return dispatch


# --------------------------------------------------------------------------- #
# The custom op.
# --------------------------------------------------------------------------- #
@functools.cache
def _get_mesh(world_size: int, axis_name: str = _DEFAULT_MESH_AXIS):
    from torch_tpu._internal.pallas import get_pallas_mesh

    return get_pallas_mesh((axis_name,), (world_size,))


def _export_op(name, fn, *, mesh, input_partition_specs, output_partition_specs):
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    return cpu_export_jax_op(
        name,
        fn,
        mesh=mesh,
        input_partition_specs=input_partition_specs,
        output_partition_specs=output_partition_specs,
    )


def _tag(value: float) -> str:
    return f"{value:.6g}".replace(".", "_").replace("-", "m").replace("+", "p")


def _dispatch_tag(dispatch: str, push_max_rows: int) -> str:
    # All-gather adds no tag: its op names are the plain format names.
    if dispatch == fe.DISPATCH:
        return ""
    if dispatch == fe.DISPATCH_PUSH:
        return "_push"
    if dispatch == fe.DISPATCH_AUTO:
        return f"_auto{int(push_max_rows)}"
    raise ValueError(f"dispatch must be one of {fe.DISPATCHES}, got {dispatch!r}")


def _op_name(
    ep: int,
    topk: int,
    renormalize: bool,
    routed_scaling_factor: float,
    logical_intermediate_size: int,
    axis_name: str = _DEFAULT_MESH_AXIS,
    expert_format: str = fe.EXPERT_FORMAT_K512,
    gate_up_bits: int = k32z.GATE_UP_SHIFT_BITS,
    dispatch: str = fe.DISPATCH,
    push_max_rows: int = fe.PUSH_MAX_ROWS,
    placed: bool = False,
    with_load: bool = False,
    shared_limit: float = 0.0,
    matched: tuple = (),
) -> str:
    """One torch custom-op name per closure configuration (the kernel's other
    settings are module constants of fused_ep and part of the name too)."""
    head = (
        f"sglang_tpu_pallas::dsv41_fused_ep_ep{ep}_k{topk}_r{int(renormalize)}"
        f"_s{_tag(routed_scaling_factor)}_i{logical_intermediate_size}"
    )
    if expert_format == fe.EXPERT_FORMAT_K32Z:
        # Tile rows: a push op runs K512's push path at fe.CAPACITY; all-gather
        # and auto name their all-gather tiles (auto pushes at fe.CAPACITY).
        rows = fe.CAPACITY if dispatch == fe.DISPATCH_PUSH else fe.K32Z_CAPACITY
        head = f"{head}_k32z_g{gate_up_bits}_c{rows}"
    else:
        head = f"{head}_c{fe.CAPACITY}_q{fe.RHS_QB}"
    return (
        f"{head}{_dispatch_tag(dispatch, push_max_rows)}_{axis_name}"
        + ("_placed" if placed else "")
        + ("_load" if with_load else "")
        + (f"_sh{_tag(shared_limit)}" if shared_limit else "")
        # Matched draft MoE (k512_bq): gmm_v2's k tiles and the shared K shards.
        + ("_mt{}x{}_tp{}".format(*matched[:3]) if matched else "")
        # SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK: routing outputs too.
        + ("_rc" if len(matched) == 4 and matched[3] else "")
    )


def _op_key(
    ep: int,
    topk: int,
    renormalize: bool,
    routed_scaling_factor: float,
    logical_intermediate_size: int,
    axis_name: str = _DEFAULT_MESH_AXIS,
    expert_format: str = fe.EXPERT_FORMAT_K512,
    gate_up_bits: int = k32z.GATE_UP_SHIFT_BITS,
    dispatch: str = fe.DISPATCH,
    push_max_rows: int = fe.PUSH_MAX_ROWS,
    placed: bool = False,
    with_load: bool = False,
    shared_limit: float = 0.0,
    matched: tuple = (),
) -> tuple:
    """``_build_op``'s arguments, normalized: one key per op (and op name)."""
    if dispatch not in fe.DISPATCHES:
        raise ValueError(f"dispatch must be one of {fe.DISPATCHES}, got {dispatch!r}")
    if bool(matched) != (expert_format == fe.EXPERT_FORMAT_K512_BQ) or (
        matched
        and (
            len(matched) not in (3, 4)
            or not shared_limit
            or dispatch != fe.DISPATCH_PUSH
        )
    ):
        raise ValueError(
            "a matched op (k512_bq) is push with the in-op shared expert and "
            f"(tile_k1, tile_k2, shared shards); got {expert_format}, {matched}"
        )
    key = (
        int(ep),
        int(topk),
        bool(renormalize),
        float(routed_scaling_factor),
        int(logical_intermediate_size),
        str(axis_name),
    )
    # A K512 all-gather key is these six fields and a K32Z one adds its format
    # and width; a push or auto key adds both (width 0 for K512) and its
    # dispatch with auto's bound (0 for push, which has none). A placed key
    # (expert_layout) spells all ten out and adds (True, with_load).
    if expert_format != fe.EXPERT_FORMAT_K32Z:
        gate_up_bits = 0
    bound = int(push_max_rows) if dispatch == fe.DISPATCH_AUTO else 0
    if shared_limit:
        # The in-op shared expert (push): all twelve fields plus its limit; a
        # matched op adds (tile_k1, tile_k2, shared shards).
        key += (
            str(expert_format),
            int(gate_up_bits),
            str(dispatch),
            bound,
            bool(placed),
            bool(with_load),
            float(shared_limit),
        )
        return key + ((tuple(int(v) for v in matched),) if matched else ())
    if placed:
        return key + (
            str(expert_format),
            int(gate_up_bits),
            str(dispatch),
            bound,
            True,
            bool(with_load),
        )
    if expert_format == fe.EXPERT_FORMAT_K512 and dispatch == fe.DISPATCH:
        return key
    key += (str(expert_format), int(gate_up_bits))
    if dispatch == fe.DISPATCH:
        return key
    return key + (str(dispatch), bound)


def _make_jax_fn(
    mesh,
    ep: int,
    topk: int,
    renormalize: bool,
    routed_scaling_factor: float,
    logical_intermediate_size: int,
    axis_name: str,
    expert_format: str = fe.EXPERT_FORMAT_K512,
    dispatch: str = fe.DISPATCH,
    push_max_rows: int = fe.PUSH_MAX_ROWS,
    placed: bool = False,
    with_load: bool = False,
    shared_limit: float = 0.0,
    matched: tuple = (),
):
    """The exported JAX body, its input and its output partition specs.

    Arguments arrive as global arrays: rows of x/gating, experts of the
    weights and scales, and the rank vector are sharded on the EP axis (each
    rank's torch tensor is its shard); the correction bias is replicated, as
    it is indexed by global expert id. A placed op (expert_layout) also takes
    the replicated int32 [E, 1] logical -> physical slot table; with_load adds
    the replicated int32 [E] per-slot routed-row accumulator as an input and
    returns its update as a second output.
    """
    import jax
    from jax.sharding import PartitionSpec as P

    moe = fe.make_fused_ep_moe(
        mesh,
        ep=ep,
        topk=topk,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
        logical_intermediate_size=logical_intermediate_size,
        kernel_fn=_KERNEL_FN,
        jit=False,
        expert_format=expert_format,
        dispatch=dispatch,
        push_max_rows=push_max_rows,
        shared_limit=shared_limit or None,
        **(
            {
                "bq_tile_k": tuple(matched[:2]),
                "shared_k_shards": matched[2],
                **({"return_routing": True} if key_checks_router(matched) else {}),
            }
            if matched
            else {}
        ),
    )

    def dsv41_fused_ep(
        x: jax.Array,
        gating: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        score_bias: jax.Array,
        rank: jax.Array,
    ) -> jax.Array:
        return moe(x, gating, w1, w2, w1_scale, w2_scale, score_bias, rank)

    # cpu_export_jax_op exports the parameters annotated jax.Array, so each
    # variant spells its operands out.
    def dsv41_fused_ep_placed(
        x: jax.Array,
        gating: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        score_bias: jax.Array,
        rank: jax.Array,
        expert_slot: jax.Array,
    ) -> jax.Array:
        return moe(x, gating, w1, w2, w1_scale, w2_scale, score_bias, rank, expert_slot)

    def dsv41_fused_ep_placed_load(
        x: jax.Array,
        gating: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        score_bias: jax.Array,
        rank: jax.Array,
        expert_slot: jax.Array,
        expert_load: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return moe(
            x,
            gating,
            w1,
            w2,
            w1_scale,
            w2_scale,
            score_bias,
            rank,
            expert_slot,
            expert_load,
        )

    # In-op shared expert: the replicated FP8 (w13, s13, w2, s2) last.
    def dsv41_fused_ep_shared(
        x: jax.Array,
        gating: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        score_bias: jax.Array,
        rank: jax.Array,
        shared_w13: jax.Array,
        shared_s13: jax.Array,
        shared_w2: jax.Array,
        shared_s2: jax.Array,
    ) -> jax.Array:
        shared = (shared_w13, shared_s13, shared_w2, shared_s2)
        return moe(
            x, gating, w1, w2, w1_scale, w2_scale, score_bias, rank, shared=shared
        )

    # The router-checked matched op (draft_router_check): its three outputs are
    # in the annotation, which TorchTPU turns into the custom op's schema.
    def dsv41_fused_ep_shared_routing(
        x: jax.Array,
        gating: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        score_bias: jax.Array,
        rank: jax.Array,
        shared_w13: jax.Array,
        shared_s13: jax.Array,
        shared_w2: jax.Array,
        shared_s2: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        shared = (shared_w13, shared_s13, shared_w2, shared_s2)
        return moe(
            x, gating, w1, w2, w1_scale, w2_scale, score_bias, rank, shared=shared
        )

    def dsv41_fused_ep_placed_shared(
        x: jax.Array,
        gating: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
        w1_scale: jax.Array,
        w2_scale: jax.Array,
        score_bias: jax.Array,
        rank: jax.Array,
        expert_slot: jax.Array,
        shared_w13: jax.Array,
        shared_s13: jax.Array,
        shared_w2: jax.Array,
        shared_s2: jax.Array,
    ) -> jax.Array:
        shared = (shared_w13, shared_s13, shared_w2, shared_s2)
        return moe(
            x,
            gating,
            w1,
            w2,
            w1_scale,
            w2_scale,
            score_bias,
            rank,
            expert_slot,
            shared=shared,
        )

    rows = P(axis_name)
    in_specs = (rows,) * 6 + (P(), rows)
    if shared_limit:
        if with_load:
            raise NotImplementedError("the in-op shared expert has no load output")
        if not placed:
            if key_checks_router(matched):
                # It also returns its ids and weights.
                return (
                    dsv41_fused_ep_shared_routing,
                    in_specs + (P(),) * 4,
                    (rows,) * 3,
                )
            return dsv41_fused_ep_shared, in_specs + (P(),) * 4, (rows,)
        return dsv41_fused_ep_placed_shared, in_specs + (P(),) * 5, (rows,)
    if not placed:
        return dsv41_fused_ep, in_specs, (rows,)
    if not with_load:
        return dsv41_fused_ep_placed, in_specs + (P(),), (rows,)
    return dsv41_fused_ep_placed_load, in_specs + (P(), P()), (rows, P())


def key_checks_router(matched: tuple) -> bool:
    """Whether a matched op's (tile_k1, tile_k2, shards[, check]) field asks for
    the routing outputs (draft_router_check)."""
    return len(matched) == 4 and bool(matched[3])


def _fake_with_routing(topk: int):
    def fake(x, *_args):
        rows = x.shape[0]
        return (
            torch.empty_like(x),
            x.new_empty((rows, topk), dtype=torch.int32),
            x.new_empty((rows, topk), dtype=torch.float32),
        )

    return fake


def _fake_like_x(x, *_args):
    # The output is sharded like x, so the local result has x's shape and
    # dtype. Registered over cpu_export_jax_op's export-based fake so that a
    # Dynamo trace does not lower the Pallas kernel once per MoE layer.
    return torch.empty_like(x)


def _fake_like_x_and_load(x, *args):
    return torch.empty_like(x), torch.empty_like(args[-1])


def _build_op(
    ep: int,
    topk: int,
    renormalize: bool,
    routed_scaling_factor: float,
    logical_intermediate_size: int,
    axis_name: str = _DEFAULT_MESH_AXIS,
    expert_format: str = fe.EXPERT_FORMAT_K512,
    gate_up_bits: int = k32z.GATE_UP_SHIFT_BITS,
    dispatch: str = fe.DISPATCH,
    push_max_rows: int = fe.PUSH_MAX_ROWS,
    placed: bool = False,
    with_load: bool = False,
    shared_limit: float = 0.0,
    matched: tuple = (),
) -> Callable:
    mesh = _get_mesh(ep, axis_name)
    if dispatch != fe.DISPATCH:  # push peers are addressed by Mosaic MESH position
        from sglang_tpu.models.deepseek_v41.fused_ep_mesh_check import (
            check_pallas_mesh,
        )

        check_pallas_mesh(mesh, site="fused_ep", whole_chips=True)
    fn, in_specs, out_specs = _make_jax_fn(
        mesh,
        ep,
        topk,
        renormalize,
        routed_scaling_factor,
        logical_intermediate_size,
        axis_name,
        expert_format,
        dispatch,
        push_max_rows,
        placed,
        with_load,
        shared_limit,
        matched,
    )
    op = _export_op(
        _op_name(
            ep,
            topk,
            renormalize,
            routed_scaling_factor,
            logical_intermediate_size,
            axis_name,
            expert_format,
            gate_up_bits,
            dispatch,
            push_max_rows,
            placed,
            with_load,
            shared_limit,
            matched,
        ),
        fn,
        mesh=mesh,
        input_partition_specs=in_specs,
        output_partition_specs=out_specs,
    )
    if hasattr(op, "register_fake"):
        if key_checks_router(matched):
            op.register_fake(_fake_with_routing(topk))
        else:
            op.register_fake(_fake_like_x_and_load if with_load else _fake_like_x)
    return op


def _get_op(
    ep: int,
    topk: int,
    renormalize: bool,
    routed_scaling_factor: float,
    logical_intermediate_size: int,
    axis_name: str = _DEFAULT_MESH_AXIS,
    expert_format: str = fe.EXPERT_FORMAT_K512,
    gate_up_bits: int = k32z.GATE_UP_SHIFT_BITS,
    dispatch: str = fe.DISPATCH,
    push_max_rows: int = fe.PUSH_MAX_ROWS,
    placed: bool = False,
    with_load: bool = False,
    shared_limit: float = 0.0,
    matched: tuple = (),
) -> Callable:
    key = _op_key(
        ep,
        topk,
        renormalize,
        routed_scaling_factor,
        logical_intermediate_size,
        axis_name,
        expert_format,
        gate_up_bits,
        dispatch,
        push_max_rows,
        placed,
        with_load,
        shared_limit,
        matched,
    )
    op = _OPS.get(key)
    if op is not None:
        return op
    with _OPS_LOCK:
        op = _OPS.get(key)
        if op is None:
            op = _build_op(*key)
            _OPS[key] = op
    return op


@contextlib.contextmanager
def kernel_override(kernel_fn: Callable):
    """Test hook: ops built inside the block call ``kernel_fn`` (same signature
    as ``fused_ep_moe_v2``) instead of the kernel. Clears the op cache on entry
    and restores it on exit."""
    global _KERNEL_FN
    with _OPS_LOCK:
        saved_fn, saved_ops = _KERNEL_FN, dict(_OPS)
        _KERNEL_FN = kernel_fn
        _OPS.clear()
    try:
        yield
    finally:
        with _OPS_LOCK:
            _KERNEL_FN = saved_fn
            _OPS.clear()
            _OPS.update(saved_ops)


# --------------------------------------------------------------------------- #
# gmm layout -> kernel operands (torch; any device).
# --------------------------------------------------------------------------- #
def kpacked_to_npacked_fp4_bytes(packed: torch.Tensor) -> torch.Tensor:
    """gmm-layout bytes ``[E, K/2, N]`` (packed along K, low nibble = even K row) ->
    ``[E, K, N/2]`` bytes packed along N (low nibble = even column): the
    storage of a ``float4_e2m1fn_x2`` ``[E, K, N/2]``. Bit moves only; equal
    to the tests' ``dsv41_fused_ep_reference.gmm_to_torch_fp4_x2_bytes``
    (checked on CPU)."""
    if packed.dtype == torch.int8:
        packed = packed.view(torch.uint8)
    if packed.dtype != torch.uint8 or packed.dim() != 3 or packed.shape[2] % 2:
        raise ValueError(
            f"expected uint8 [E, K/2, N] with even N, got {packed.dtype} "
            f"{tuple(packed.shape)}"
        )
    e, k_half, n = packed.shape
    even_col = packed[:, :, 0::2]  # codes (2j, 2m) low, (2j+1, 2m) high
    odd_col = packed[:, :, 1::2]  # codes (2j, 2m+1) low, (2j+1, 2m+1) high
    even_row = (even_col & 0x0F) | ((odd_col & 0x0F) << 4)  # K row 2j
    odd_row = (even_col >> 4) | (odd_col & 0xF0)  # K row 2j+1
    return torch.stack((even_row, odd_row), dim=2).reshape(e, 2 * k_half, n // 2)


def _drain(device: torch.device) -> None:
    # Bound the chunk transients on the accelerator (as fp8_moe does).
    if device.type != "cpu":
        torch.accelerator.synchronize()


def relayout_gmm_weight(
    weight: torch.Tensor, experts_per_chunk: int = _EXPERTS_PER_CHUNK
) -> torch.Tensor:
    """:func:`kpacked_to_npacked_fp4_bytes` a few experts at a time, on the
    weight's device, into one new uint8 buffer."""
    w = weight.view(torch.uint8) if weight.dtype == torch.int8 else weight
    e, k_half, n = w.shape
    out = torch.empty((e, 2 * k_half, n // 2), dtype=torch.uint8, device=w.device)
    for c0 in range(0, e, experts_per_chunk):
        c1 = min(c0 + experts_per_chunk, e)
        out[c0:c1].copy_(kpacked_to_npacked_fp4_bytes(w[c0:c1]))
        _drain(w.device)
    return out


def materialize_float4_x2(packed_n: torch.Tensor) -> torch.Tensor:
    """N-packed uint8 -> its own ``torch.float4_e2m1fn_x2`` buffer (same bytes),
    as ``fp4_moe._materialize_packed_fp4`` builds the fused-RS weights."""
    fp4 = getattr(torch, "float4_e2m1fn_x2", None)
    if fp4 is None:
        raise RuntimeError("DeepSeek-V4.1 fused EP needs torch.float4_e2m1fn_x2")
    out = torch.empty_like(packed_n, dtype=fp4)
    out.copy_(packed_n.view(fp4))
    return out


def gmm_scale_to_flat(scale: torch.Tensor, *, k: int) -> torch.Tensor:
    """gmm-layout f32 ``[E, K/512, 1, N]`` -> host f32 row-padded flat
    ``[E * fp4_scale_rows(K, 512, padded=True), N]`` (pad rows zero)."""
    flat = fe.gmm_scale_to_kernel(
        scale.detach().to("cpu"), k=k, rhs_qb=fe.RHS_QB, layout="flat"
    )
    return torch.from_numpy(flat)


def _release(param: torch.nn.Parameter) -> None:
    """Point ``param`` at an empty tensor and free its old device buffer."""
    old = param.data
    param.data = torch.empty(0, dtype=old.dtype, device=old.device)
    storage = old.untyped_storage()
    if storage.data_ptr() != param.data.untyped_storage().data_ptr():
        try:
            storage.resize_(0)
        except RuntimeError:  # not resizable (e.g. numpy-backed); dropped below
            pass
    del old


def _convert_weight(experts: torch.nn.Module, name: str) -> torch.Tensor:
    param = getattr(experts, name)
    device = param.data.device
    packed_n = relayout_gmm_weight(param.data)  # held: old + new
    _release(param)  # held: new
    weight = materialize_float4_x2(packed_n)  # held: new + float4
    packed_n.untyped_storage().resize_(0)
    del packed_n
    _drain(device)
    return weight


def _convert_scale(experts: torch.nn.Module, name: str, *, k: int) -> torch.Tensor:
    param = getattr(experts, name)
    device = param.data.device
    flat = gmm_scale_to_flat(param.data, k=k)
    _release(param)
    return flat.to(device)


def _flat_shift_table(experts: torch.nn.Module, name: str) -> torch.Tensor:
    """A K32Z shift table ``[E, rows, cols]`` uint8 -> flat ``[E * rows, cols]``,
    built on the host and moved to the device as the scales above are."""
    param = getattr(experts, name)
    device = param.data.device
    e, rows, cols = param.data.shape
    # copy=True: on a CPU parameter .to("cpu") would alias the storage that
    # _release frees below.
    flat = param.data.detach().to("cpu", copy=True).reshape(e * rows, cols)
    _release(param)
    return flat.to(device)


def _convert_k32z_layer(experts: torch.nn.Module, *, gate_up_bits: int):
    """Checkpoint FP4 experts -> the K32Z kernel operands, one tensor at a time:
    the lossless K32Z conversion (K-packed codes and shift tables), then the
    codes relaid out as the gmm layout's are and the tables flattened."""
    k32z.prepare_tpu_dsv4_mxfp4_k32z_weights(experts, gate_up_bits=gate_up_bits)
    w1 = _convert_weight(experts, "w13_weight")
    w2 = _convert_weight(experts, "w2_weight")
    s1 = _flat_shift_table(experts, "w13_weight_shift")
    s2 = _flat_shift_table(experts, "w2_weight_shift")
    return w1, w2, s1, s2


# --------------------------------------------------------------------------- #
# Eligibility.
# --------------------------------------------------------------------------- #
def is_dsv41_moe(module: torch.nn.Module) -> bool:
    """A DeepseekV2MoE built for DeepSeek-V4.1 (duck-typed: importing
    deepseek_v2 here would pull the whole model zoo)."""
    config = getattr(module, "config", None)
    return (
        bool(getattr(module, "is_deepseek_v4", False))
        and getattr(config, "model_type", None) == "deepseek_v41"
        and getattr(module, "experts", None) is not None
        and getattr(module, "gate", None) is not None
    )


def check_draft_fused_ep_layout(*, target_layout: bool) -> None:
    """Refuse SGLANG_TPU_DSV41_DRAFT_FUSED_EP for a drafter that does not keep the
    target's placement: a SINGLE_GROUP draft runs inside one attention-TP group,
    where EP == world == attention DP cannot hold."""
    if is_dsv41_draft_fused_ep_enabled() and not target_layout:
        raise ValueError(
            "SGLANG_TPU_DSV41_DRAFT_FUSED_EP=1 needs the drafter's TARGET_LAYOUT "
            "(a DeepSeek-V4 MoE DSpark draft with compressed-KV attention); this "
            "drafter runs SINGLE_GROUP."
        )


def layer_skip_reason(moe: torch.nn.Module, *, dspark_draft: bool) -> Optional[str]:
    """Why a V4.1 MoE layer keeps the gmm_v2 path although the switch is on.
    The decision depends only on the model config, so all ranks agree.
    ``dspark_draft``: the layer belongs to a DeepseekV4ForCausalLMDSpark draft,
    the only drafter whose MoE forwards the draft switch was built for."""
    if moe.is_nextn and not is_dsv41_draft_fused_ep_enabled():
        return "NextN/MTP draft layer (SGLANG_TPU_DSV41_DRAFT_FUSED_EP off)"
    if moe.is_nextn and not dspark_draft:
        return "NextN/MTP layer outside a DSpark draft model"
    if moe.is_hash:
        return "hash-routed layer (token-id top-k)"
    return None


def unmet_global_requirements(parallel, exec_ctx, a2a_backend) -> list[str]:
    """Process-wide conditions the fused path relies on (empty when all hold)."""
    world = int(parallel.world_group.world_size)
    ep = int(parallel.moe_ep_size)
    moe_args = exec_ctx.moe
    features = exec_ctx.features
    requirements = (
        ("attention TP size 1", int(parallel.attn_tp_size) == 1),
        (f"MoE EP size == world size ({ep} vs {world})", ep == world),
        (
            f"attention DP size == EP size ({parallel.attn_dp_size} vs {ep})",
            int(parallel.attn_dp_size) == ep,
        ),
        ("pipeline parallel size 1", int(parallel.pp_size) == 1),
        ("attention context parallel size 1", int(parallel.attn_cp_size) == 1),
        ("no MoE all-to-all backend", a2a_backend.is_none()),
        (
            "EPLB and redundant experts off",
            not moe_args.enable_eplb and not moe_args.ep_num_redundant_experts,
        ),
        # A fused layer never runs the layer's TopK, so its routing reaches
        # neither the routed-experts capture nor the expert distribution
        # recorder: refuse both rather than return data without these layers.
        (
            "--enable-return-routed-experts off (fused layers capture no routing)",
            not features.enable_return_routed_experts,
        ),
        (
            "--expert-distribution-recorder-mode unset (fused layers record no "
            "routing)",
            moe_args.expert_distribution_recorder_mode is None,
        ),
        # The relayout and the in-kernel gating take physical expert e as
        # logical expert e.
        (
            "--init-expert-location trivial (experts in logical order)",
            moe_args.init_expert_location == "trivial",
        ),
        # Decoder SWA bounded replay runs layers 21..39 on the decoder tail:
        # enter_late_layer_tail packs the kept rows first (plan_tail_rows), so
        # the tail's real rows are a contiguous prefix, and it swaps
        # num_token_non_padded to that count with the DP row counts. Allowed.
    )
    return [name for name, met in requirements if not met]


def _gmm_fp4_layout(experts, hidden: int, logical: int) -> bool:
    """The gmm layout's FP4-expert tensors with the model's geometry."""
    names = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
    w13, s13, w2, s2 = (getattr(experts, n, None) for n in names)
    if any(t is None for t in (w13, s13, w2, s2)):
        return False
    packed = (torch.uint8, torch.int8)
    if w13.dtype not in packed or w2.dtype not in packed or w13.dim() != 3:
        return False
    if s13.dtype != torch.float32 or s2.dtype != torch.float32:
        return False
    e, h_half, two_ip = w13.shape
    ip = two_ip // 2
    qb = fe.RHS_QB
    return (
        2 * h_half == hidden
        and hidden % qb == 0
        and ip % qb == 0
        and logical <= ip
        and tuple(w2.shape) == (e, ip // 2, hidden)
        and tuple(s13.shape) == (e, hidden // qb, 1, two_ip)
        and tuple(s2.shape) == (e, ip // qb, 1, hidden)
    )


def _expert_layout_ok(experts, hidden: int, logical: int) -> bool:
    """The gmm layout, or (SGLANG_TPU_DSV41_EXPERT_FORMAT=k32z) the checkpoint
    layout the gmm preparation left for this preparation to convert."""
    if k32z.is_deferred(experts):
        return k32z.checkpoint_layout_ok(experts, hidden, logical)
    return _gmm_fp4_layout(experts, hidden, logical)


def _local_experts_match(moe: torch.nn.Module, ep: int) -> bool:
    """n_local x EP == n_routed."""
    n_local = int(getattr(moe.experts, "num_local_experts", -1))
    return n_local * int(ep) == int(moe.config.n_routed_experts)


def unmet_layer_requirements(
    moe: torch.nn.Module, *, ep: int, multimodal_enabled: Optional[bool]
) -> list[str]:
    """Per-layer conditions (empty when all hold)."""
    config = moe.config
    experts = moe.experts
    gate = moe.gate
    n_routed = int(config.n_routed_experts)
    bias = getattr(gate, "e_score_correction_bias", None)
    vision_routing = gate.e_score_correction_bias_vl is not None
    requirements = (
        (
            "text-only serving (vision top-k is active unless the server runs "
            "--no-enable-multimodal)",
            not vision_routing or multimodal_enabled is False,
        ),
        (
            "FP4 experts prepared for gmm_v2 (SGLANG_DSV4_FP4_EXPERTS=1, "
            "SGLANG_DSV4_FP4_DEQUANT=0)",
            bool(getattr(getattr(experts, "quant_method", None), "is_fp4_expert", 0))
            and _expert_layout_ok(
                experts, int(config.hidden_size), int(config.moe_intermediate_size)
            ),
        ),
        (
            "replicated shared expert (SGLANG_SHARED_EXPERT_TP1=1)",
            getattr(moe, "shared_experts", None) is not None
            and bool(getattr(moe, "_shared_expert_tp1", False)),
        ),
        ("no fused shared experts", not moe.num_fused_shared_experts),
        ("sqrtsoftplus scoring", config.scoring_func == fe.SCORING_FN),
        (
            "swiglu_limit 10 (fixed in the kernel's activation)",
            getattr(config, "swiglu_limit", None) is not None
            and float(config.swiglu_limit) == fe.SWIGLU_LIMIT,
        ),
        (
            "fp32 correction bias over every routed expert",
            bias is not None
            and bias.dtype == torch.float32
            and tuple(bias.shape) == (n_routed,),
        ),
        (
            "routed experts split evenly over EP",
            _local_experts_match(moe, ep),
        ),
        (
            "layer not prepared for fused_moe_decode",
            not getattr(moe, "_tpu_fused_moe_decode_ready", False),
        ),
    )
    return [name for name, met in requirements if not met]


def _multimodal_enabled() -> Optional[bool]:
    from sglang.srt.runtime_context import get_mm

    try:
        return get_mm().enable_multimodal
    except Exception:  # unpublished config: treat as unknown (not False)
        return None


def _resolve_traced_rank() -> Optional[Callable]:
    try:
        from sglang_tpu.rank_local import traced_rank
    except ImportError:  # no torch_tpu (CPU tests)
        return None
    return traced_rank


# --------------------------------------------------------------------------- #
# Preparation (after weight loading, before precompile).
# --------------------------------------------------------------------------- #
def _keep_gmm_v2(moe: torch.nn.Module, reason: str) -> None:
    logger.info(
        "SGLANG_TPU_DSV41_FUSED_EP: layer %s keeps gmm_v2 (%s).", moe.layer_id, reason
    )
    if moe.is_nextn:
        _log_draft_engagement(
            moe, mode="prepare", t_local=0, live=0, used=False, reason=reason
        )
    # K32Z selected: gmm_v2 needs the block-512 layout the gmm preparation
    # left to this step.
    k32z.finish_deferred_as_k512(moe.experts)


def prepare_moe_layer_for_fused_ep(
    moe: torch.nn.Module,
    *,
    ep: int,
    ep_rank: int,
    multimodal_enabled: Optional[bool],
    dspark_draft: bool = False,
) -> bool:
    """Replace one layer's gmm-layout expert tensors by the kernel operands,
    build its op and set ``moe.dp_local_forward``. Returns False for a layer
    that keeps the gmm_v2 path; raises when the switch cannot be honored."""
    if getattr(moe, READY_ATTR, False):
        return True
    reason = layer_skip_reason(moe, dspark_draft=dspark_draft)
    if reason is not None:
        _keep_gmm_v2(moe, reason)
        return False
    unmet = unmet_layer_requirements(moe, ep=ep, multimodal_enabled=multimodal_enabled)
    if unmet:
        raise ValueError(
            "SGLANG_TPU_DSV41_FUSED_EP=1, but MoE layer "
            f"{getattr(moe, 'layer_id', '?')} cannot run fused EP: needs "
            + "; ".join(unmet)
        )
    config = moe.config
    from sglang_tpu.models.deepseek_v41 import expert_layout

    # A layer the loader stored in layout order (expert_layout) runs placed.
    placed_rank = getattr(moe.experts, expert_layout.LAYOUT_RANK_ATTR, None)
    placed = placed_rank is not None
    if placed and moe.is_nextn:
        # tag_target_layers never tags a draft layer, so its experts load in
        # logical order; a placed one would pair permuted weights with logical
        # router columns.
        raise ValueError(
            f"expert layout: draft MoE layer {moe.layer_id} was "
            "loaded in layout order; draft layers must load in logical order"
        )
    if placed:
        n_local = int(moe.experts.num_local_experts)
        missing = expert_layout.unfilled(moe.experts, n_local)
        if int(placed_rank) != int(ep_rank) or missing:
            raise ValueError(
                f"expert layout: MoE layer {getattr(moe, 'layer_id', '?')} left "
                f"layout slots unloaded {missing} of {n_local} (loader rank "
                f"{placed_rank}, ep rank {ep_rank})"
            )
    layer_id = getattr(moe.experts, "layer_id", getattr(moe, "layer_id", None))
    if placed and expert_layout.routing_mode() == "gate":
        # Router columns in slot order: the kernel routes physical ids itself.
        expert_layout.permute_router_to_slots(
            moe.gate,
            expert_layout.physical_order(
                expert_layout.active_layout(),
                getattr(moe.experts, "layer_id", getattr(moe, "layer_id", None)),
            ),
        )
        placed = False
    with_load = False  # the kernel's expert_load output is diagnostic-only
    experts = moe.experts
    # SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED: a draft layer runs the matched op
    # (draft_fused_ep_matched) on the K512 operands, whatever the target's format.
    matched = bool(moe.is_nextn) and matched_mod.enabled()
    if matched:
        k32z.finish_deferred_as_k512(experts)
    # SGLANG_TPU_DSV41_EXPERT_FORMAT=k32z left the checkpoint experts for this
    # step: the layer takes the K32Z operands and the K32Z op.
    to_k32z = k32z.is_deferred(experts)
    gate_up_bits = k32z.SERVING_GATE_UP_BITS if to_k32z else 0
    dispatch, push_max_rows = selected_dispatch(), fe.PUSH_MAX_ROWS
    shared_limit, shared_note = 0.0, ""
    matched_key: tuple = ()
    if matched:
        problems = matched_mod.shared_problems(moe)
        limit, _ = _shared_inop_check(moe)
        if dispatch != fe.DISPATCH_PUSH or problems:
            raise ValueError(
                "SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED: draft MoE layer "
                f"{moe.layer_id} cannot run the matched op: "
                + "; ".join(problems or [f"dispatch {dispatch} is not push"])
            )
        shared_limit = float(limit)
        matched_key = matched_mod.tile_k(
            int(experts.w13_weight.shape[1]) * 2,
            int(experts.w2_weight.shape[1]) * 2,
            int(experts.num_local_experts),
        ) + (matched_mod.shared_k_shards(moe),)
        from sglang_tpu.models.deepseek_v41 import draft_router_check

        if draft_router_check.limit():
            # The op also returns its routing for the router check.
            matched_key += (1,)
    elif dispatch == fe.DISPATCH_PUSH and shared_inop_enabled():
        if moe.is_nextn:
            # A draft layer whose loaded shared expert is not the in-op FP8
            # SwiGLU keeps its replicated shared expert outside the op.
            limit, problems = _shared_inop_check(moe)
            if problems:
                shared_note = "; shared expert outside the op: " + "; ".join(problems)
            else:
                shared_limit = float(limit)
        else:
            shared_limit = shared_inop_limit(moe)
    key = _op_key(
        ep,
        config.num_experts_per_tok,
        config.norm_topk_prob,
        moe.routed_scaling_factor,
        config.moe_intermediate_size,
        _DEFAULT_MESH_AXIS,
        (
            fe.EXPERT_FORMAT_K512_BQ
            if matched
            else fe.EXPERT_FORMAT_K32Z
            if to_k32z
            else fe.EXPERT_FORMAT_K512
        ),
        gate_up_bits,
        dispatch,
        push_max_rows,
        placed,
        with_load,
        shared_limit,
        matched_key,
    )
    # A matched draft layer pushes every size (its arithmetic exists on push only).
    large_key = (
        _all_gather_key(key)
        if moe.is_nextn and dispatch == fe.DISPATCH_PUSH and not matched
        else None
    )
    # Build the ops first (outside Dynamo): a failure leaves the weights as loaded.
    _get_op(*key)
    if large_key is not None:
        _get_op(*large_key)

    device = experts.w13_weight.data.device
    if to_k32z:
        w1, w2, s1, s2 = _convert_k32z_layer(experts, gate_up_bits=gate_up_bits)
    else:
        hidden = int(experts.w13_weight.shape[1]) * 2
        padded_inter = int(experts.w2_weight.shape[1]) * 2
        w1 = _convert_weight(experts, "w13_weight")
        w2 = _convert_weight(experts, "w2_weight")
        s1 = _convert_scale(experts, "w13_weight_scale", k=hidden)
        s2 = _convert_scale(experts, "w2_weight_scale", k=padded_inter)
    rank = torch.tensor([[ep_rank]], dtype=torch.int32).to(device)
    for name, tensor in ((W1, w1), (W2, w2), (W1_SCALE, s1), (W2_SCALE, s2)):
        experts.register_buffer(name, tensor, persistent=False)
    experts.register_buffer(RANK, rank, persistent=False)
    if placed:
        layout = expert_layout.active_layout()
        n_routed = int(config.n_routed_experts)
        table = expert_layout.expert_slot_table(layout, layer_id, n_routed)
        experts.register_buffer(EXPERT_SLOT, table.to(device), persistent=False)

    if key_matched(key) and key_checks_router(key[13]):
        from sglang_tpu.models.deepseek_v41 import draft_router_check

        draft_router_check.attach(moe, ep_rank, device)
    setattr(moe, _KEY_ATTR, key)
    setattr(moe, _RANK_ATTR, int(ep_rank))
    setattr(moe, _DRAFT_ATTR, bool(moe.is_nextn))
    setattr(moe, _LARGE_KEY_ATTR, large_key)
    # The seam in NonCudaDecoderMixin._run_moe_ffn_dp_sync: from now on this
    # layer runs on local rows only (the gmm_v2 tensors are gone).
    moe.dp_local_forward = functools.partial(forward_fused_ep_moe, moe)
    setattr(moe, READY_ATTR, True)
    if moe.is_nextn:
        _log_draft_engagement(
            moe,
            mode="prepare",
            t_local=0,
            live=0,
            used=True,
            reason=_route_reason(key) + shared_note,
        )
    return True


def _all_gather_key(key: tuple) -> tuple:
    """``key``'s op with the all-gather dispatch: the same converted weights and
    format, no in-op shared expert (the layer adds its own)."""
    return _op_key(
        *key[:6], expert_format=key[6], gate_up_bits=key[7], dispatch=fe.DISPATCH
    )


def _forward_key(moe: torch.nn.Module, t_local: int) -> tuple:
    """The op a forward of ``t_local`` rows runs: a draft layer's all-gather op
    when its push op would run above PUSH_MAX_ROWS rows, push padding included."""
    key = getattr(moe, _KEY_ATTR)
    large_key = getattr(moe, _LARGE_KEY_ATTR)
    if (
        large_key is not None
        and push_pad_rows(t_local, key, log=False) > fe.PUSH_MAX_ROWS
    ):
        return large_key
    return key


def _draft_programs(model: torch.nn.Module, token_counts: list[int]):
    """(layer, t_local, op key, op rows) of every prepared draft layer's fused EP
    op inside the draft forwards of ``token_counts`` rows per rank."""
    drafts = [
        m
        for m in model.modules()
        if getattr(m, READY_ATTR, False) and getattr(m, _DRAFT_ATTR)
    ]
    for t_local in token_counts:
        for moe in drafts:
            key = _forward_key(moe, t_local)
            yield moe, t_local, key, push_pad_rows(t_local, key, log=False)


def draft_program_inventory(
    model: torch.nn.Module, token_counts: list[int]
) -> list[tuple[int, int, str]]:
    """The distinct (t_local, op rows, op name) fused EP programs inside the
    draft forwards of ``token_counts`` rows per rank, over every prepared draft
    layer (their ops differ when only some take the in-op shared expert); empty
    without one. Each is compiled with its draft forward's warmup."""
    return sorted(
        {
            (t_local, rows, _op_name(*key))
            for _, t_local, key, rows in _draft_programs(model, token_counts)
        }
    )


def log_draft_programs(model: torch.nn.Module, token_counts: list[int]) -> None:
    """Host side, before the draft warmups: the engagement line of every draft
    layer at every draft forward row count (the traced forward logs nothing)."""
    for moe, t_local, key, rows in _draft_programs(model, token_counts):
        reason = _route_reason(key)
        if key == getattr(moe, _LARGE_KEY_ATTR):
            reason += f" (push rows > PUSH_MAX_ROWS {fe.PUSH_MAX_ROWS})"
        logger.info(
            "[moe] site=dsv41_draft_fused_ep layer=%s mode=decode t_local=%d "
            "op_rows=%d used=True reason=%s op=%s",
            moe.layer_id,
            t_local,
            rows,
            reason,
            _op_name(*key),
        )


def _is_dspark_draft_model(model: torch.nn.Module) -> bool:
    if not is_dsv41_draft_fused_ep_enabled():
        return False
    from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark

    return isinstance(model, DeepseekV4ForCausalLMDSpark)


def check_draft_fused_ep_engaged(draft_model: torch.nn.Module) -> None:
    """With SGLANG_TPU_DSV41_DRAFT_FUSED_EP=1, fail the drafter's startup when no
    draft MoE layer took fused EP (e.g. a draft config that is not V4.1)."""
    if not is_dsv41_draft_fused_ep_enabled():
        return
    if any(
        getattr(m, READY_ATTR, False) and getattr(m, _DRAFT_ATTR)
        for m in draft_model.modules()
    ):
        return
    name = type(draft_model).__name__
    if not any(is_dsv41_moe(m) for m in draft_model.modules()):
        # The preparation logged "<model> has no DeepSeek-V4.1 MoE layer" only.
        raise ValueError(
            "SGLANG_TPU_DSV41_DRAFT_FUSED_EP=1, but the draft model "
            f"{name} has no DeepSeek-V4.1 MoE layer (its config's model_type is "
            "not deepseek_v41); see the SGLANG_TPU_DSV41_FUSED_EP line saying so."
        )
    raise ValueError(
        "SGLANG_TPU_DSV41_DRAFT_FUSED_EP=1, but no MoE layer of the draft model "
        f"{name} runs fused EP; the prepare-time [moe] site=dsv41_draft_fused_ep "
        "lines give each layer's reason."
    )


def prepare_model_for_dsv41_fused_ep(model: torch.nn.Module) -> int:
    """Prepare every eligible V4.1 MoE layer of ``model``; returns the count."""
    global _TRACED_RANK
    if not is_dsv41_fused_ep_enabled():
        return 0
    layers = [m for m in model.modules() if is_dsv41_moe(m)]
    if not layers:
        logger.info(
            "SGLANG_TPU_DSV41_FUSED_EP: %s has no DeepSeek-V4.1 MoE layer.",
            type(model).__name__,
        )
        # K32Z selected: FP4 experts outside V4.1 MoE layers keep gmm_v2.
        k32z.finish_deferred_as_k512(model)
        return 0

    # Skipped layers first: a model with none left (e.g. a drafter with the
    # draft switch off) never reads the process-wide requirements, which its
    # scope may not meet.
    dspark_draft = _is_dspark_draft_model(model)
    if not dspark_draft and k32z.draft_k32z_only():
        # Draft-only K32Z: the target's deferred experts take their K512 layout.
        k32z.finish_deferred_as_k512(model)
    eligible = []
    for m in layers:
        reason = layer_skip_reason(m, dspark_draft=dspark_draft)
        if reason is None:
            eligible.append(m)
        else:
            _keep_gmm_v2(m, reason)
    if not eligible:
        k32z.finish_deferred_as_k512(model)
        return 0

    from sglang.srt.layers.moe import get_moe_a2a_backend
    from sglang.srt.runtime_context import get_exec, get_parallel

    # A drafter loads inside TpuDraftWorker.draft_context(), so for draft layers
    # these read the draft's TP, MoE backend and a2a backend scopes.
    parallel = get_parallel()
    unmet = unmet_global_requirements(parallel, get_exec(), get_moe_a2a_backend())
    if unmet:
        raise ValueError("SGLANG_TPU_DSV41_FUSED_EP=1 needs " + "; ".join(unmet))
    ep = int(parallel.moe_ep_size)
    ep_rank = int(parallel.moe_ep_rank)
    _TRACED_RANK = _resolve_traced_rank()
    multimodal = _multimodal_enabled()

    prepared = [
        m
        for m in eligible
        if prepare_moe_layer_for_fused_ep(
            m,
            ep=ep,
            ep_rank=ep_rank,
            multimodal_enabled=multimodal,
            dspark_draft=dspark_draft,
        )
    ]
    if prepared:
        key = getattr(prepared[0], _KEY_ATTR)
        logger.info(
            "SGLANG_TPU_DSV41_FUSED_EP: %d of %d MoE layers run fused_ep_moe_v2 "
            "(op %s, ep rank %d); %d keep gmm_v2.",
            len(prepared),
            len(layers),
            _op_name(*key),
            ep_rank,
            len(layers) - len(prepared),
        )
    from sglang_tpu.models.deepseek_v41 import draft_router_check

    if dspark_draft and draft_router_check.limit():
        draft_router_check.register_model(model)
    # K32Z selected: whatever else still holds deferred checkpoint experts
    # keeps gmm_v2 and needs its block-512 layout.
    k32z.finish_deferred_as_k512(model)
    return len(prepared)


# --------------------------------------------------------------------------- #
# Forward.
# --------------------------------------------------------------------------- #
def check_equal_dp_rows(t_local: int, forward_batch, ep: int) -> None:
    """Trace-time check that every rank runs this many rows (MAX_LEN padding):
    the op is a collective over the EP ranks, so a rank with another row count
    would hang or corrupt the exchange."""
    mode = forward_batch.dp_padding_mode
    if mode is not None and not mode.is_max_len():
        raise RuntimeError(
            f"DeepSeek-V4.1 fused EP needs DpPaddingMode.MAX_LEN, got {mode}"
        )
    counts = forward_batch.global_num_tokens_cpu
    if counts is None:
        if ep > 1:
            raise RuntimeError(
                "DeepSeek-V4.1 fused EP over several ranks needs the DP "
                "per-rank token counts (global_num_tokens_cpu)"
            )
        return
    if len(counts) != ep:
        raise RuntimeError(f"expected {ep} per-rank token counts, got {list(counts)}")
    for count in counts:
        if int(count) != t_local:
            raise RuntimeError(
                f"DeepSeek-V4.1 fused EP needs equal rows on every rank: this "
                f"rank has {t_local}, the padded counts are {list(counts)}"
            )


def real_row_count(forward_batch) -> Optional[torch.Tensor]:
    """This rank's real rows as a device scalar, or None (treat all as real).

    ``num_token_non_padded`` is the LOCAL count derived from the batch's own
    token count (``ForwardBatch.set_local_num_token_non_padded``; set whenever
    ``moe_ep_size > 1``). With attention TP 1 it is the number of real rows at
    the head of this rank's hidden states: decode rows past the real batch,
    extend tokens past the real prompt chunk and every row of an idle rank
    (count 0) are padding. It is a tensor, so the compiled graph does not
    specialize on it.
    """
    return forward_batch.num_token_non_padded


def draft_live_rows(forward_batch) -> torch.Tensor:
    """A draft layer's real rows: the device count forward_draft_rows builds the
    draft block batch with (live requests x draft width, the head of the
    [padded bs x width] rows; 0 on an idle DP rank), never derived from a
    global count, so no verify count reaches it. Required: unmasked, every
    padding row routes to the same experts."""
    count = real_row_count(forward_batch)
    if count is None:
        raise RuntimeError(
            "SGLANG_TPU_DSV41_DRAFT_FUSED_EP: the draft forward carries no live "
            "row count (num_token_non_padded); its padding rows would be routed"
        )
    return count


def set_live_verify_rows(forward_batch, live_tokens: int) -> None:
    """TARGET_VERIFY: the real rows are the live requests' verify rows.

    The verify batch is built at the padded batch bucket, so init_new counts every
    row as real; fused EP then routes the padding rows (and every row of an idle DP
    rank) to experts. Live requests come first, so their rows are the prefix
    [0, live_tokens). The DP row counts stay physical: every rank still runs the
    same bucket, only the routing mask changes. A no-op unless fused EP is on and
    the batch carries the count (attention TP 1, so local == global). The TP8 layout's
    local MoE (SGLANG_TPU_DSV41_LOCAL_EXPERT_LIVE_ROWS) takes the same tag.
    """
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import local_expert_moe

    local_expert_live = local_expert_moe.live_rows_enabled()
    if not is_dsv41_fused_ep_enabled() and not local_expert_live:
        return
    if local_expert_live or tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS.get():
        # The local count does not exist yet here (ModelRunner.forward derives it
        # from the global one later), so keep the live count on the batch for
        # apply_live_verify_rows, which sets the local count in that derivation.
        setattr(forward_batch, LIVE_VERIFY_ROWS_ATTR, int(live_tokens))
        return
    if getattr(forward_batch, "num_token_non_padded", None) is None:
        return
    from sglang_tpu.host_upload import device_scalar

    count = device_scalar(
        int(live_tokens),
        forward_batch.num_token_non_padded.dtype,
        forward_batch.num_token_non_padded.device,
    ).reshape(forward_batch.num_token_non_padded.shape)
    forward_batch.num_token_non_padded = count
    if getattr(forward_batch, "global_num_token_non_padded", None) is not None:
        forward_batch.global_num_token_non_padded = count
        forward_batch.global_num_token_non_padded_cpu = int(live_tokens)


# Host int on a TARGET_VERIFY ForwardBatch: its live verify rows, left by
# set_live_verify_rows (SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS) for
# apply_live_verify_rows, which consumes it. An attribute, not a field: the compiled pytree never
# carries it; only the device count it sets does.
LIVE_VERIFY_ROWS_ATTR = "_dsv41_fused_ep_live_verify_rows"
_LIVE_ROWS_LOGGED = [0]


def _num_tokens_per_dp(forward_batch) -> int:
    """The per-DP padded width ForwardBatch.set_local_num_token_non_padded uses."""
    from sglang.srt.layers.dp_attention import dp_slot_in, require_mlp_tp_gather

    counts = forward_batch.global_num_tokens_cpu
    if counts is None:
        return forward_batch._forward_num_tokens()
    return counts[dp_slot_in(counts)] if require_mlp_tp_gather() else counts[0]


def apply_live_verify_rows(forward_batch, *, sharded: bool) -> bool:
    """Set the LOCAL num_token_non_padded from the live verify rows, in place of
    ForwardBatch.set_local_num_token_non_padded's derivation; True if it did.

    Only a TARGET_VERIFY batch tagged by set_live_verify_rows qualifies (the tag is
    consumed) and only with a global count (dtype, device and shape come from it).
    The count is the DP GROUP's live rows: core's host-int derivation
    (compute_local_num_token_non_padded_cpu, same per-DP width) unsharded, because
    fused EP masks by the group's rows on every member, never an attention-TP
    sequence shard. At attention TP 1 the shard is the whole width, so this is the
    same number; under the attention-TP2 token replica both pair members hold the
    group's rows and the op splits them itself, so a per-rank shard count would mask
    rank 1's routed rows. Computed on the host, so no eager device op runs. Only the
    local count is set: fused EP's routing mask is its sole reader on a verify
    batch; the global count keeps feeding the DP, attention and replay readers.
    `sharded` (the forward's attn-TP stamp) is accepted and logged, not used.
    """
    from sglang.srt.model_executor.forward_batch_info import (
        compute_local_num_token_non_padded_cpu,
    )

    live = forward_batch.__dict__.pop(LIVE_VERIFY_ROWS_ATTR, None)
    count = getattr(forward_batch, "global_num_token_non_padded", None)
    if live is None or count is None:
        return False
    from sglang_tpu.host_upload import device_scalar

    local = compute_local_num_token_non_padded_cpu(
        int(live), _num_tokens_per_dp(forward_batch), sharded=False
    )
    forward_batch.num_token_non_padded = device_scalar(
        local, count.dtype, count.device
    ).reshape(count.shape)
    _LIVE_ROWS_LOGGED[0] += 1
    n = _LIVE_ROWS_LOGGED[0]
    if n <= 3 or n % 20000 == 0:
        logger.info(
            "fused EP live verify rows: used=True live=%d local=%d total=%s "
            "sharded=%s (call %d)",
            int(live),
            local,
            getattr(forward_batch, "global_num_token_non_padded_cpu", None),
            sharded,
            n,
        )
    return True


def local_gating_logits(
    moe: torch.nn.Module,
    hidden_states: torch.Tensor,
    num_real: Optional[torch.Tensor],
) -> torch.Tensor:
    """FP32 router logits of this rank's rows; padding rows all -inf.

    The logits come from the layer's own MoEGate exactly as the gmm_v2 path
    computes them (on TPU with a BF16 gate weight: a BF16 x BF16 matmul with
    a BF16 result), then are upcast; the kernel applies sqrt(softplus) in FP32
    as vision_topk's torch fallback does.
    """
    logits = moe.gate(hidden_states).float()
    if num_real is None:
        return logits
    rows = torch.arange(logits.shape[0], device=logits.device, dtype=num_real.dtype)
    padding = (rows >= num_real).unsqueeze(-1)
    return logits.masked_fill(padding, float("-inf"))


def _rank_operand(experts: torch.nn.Module, ep_rank: int, ep: int) -> torch.Tensor:
    if ep > 1 and _TRACED_RANK is not None:
        traced = _TRACED_RANK(ep_rank, group_size=ep)
        if traced is not None:
            return traced.to(dtype=torch.int32).reshape(1, 1)
    return getattr(experts, RANK)


def apply_fused_ep(
    moe: torch.nn.Module,
    hidden_states: torch.Tensor,
    gating: torch.Tensor,
    *,
    key: Optional[tuple] = None,
) -> torch.Tensor:
    """The routed experts of this rank's rows, routed scale included; ``key``
    defaults to the layer's own op."""
    if key is None:
        key = getattr(moe, _KEY_ATTR)
    experts = moe.experts
    op = _get_op(*key)
    args = [
        hidden_states,
        gating,
        getattr(experts, W1),
        getattr(experts, W2),
        getattr(experts, W1_SCALE),
        getattr(experts, W2_SCALE),
        moe.gate.e_score_correction_bias,
        _rank_operand(experts, getattr(moe, _RANK_ATTR), key[0]),
    ]
    # A placed key (_op_key) has 12 fields: (..., True, with_load); a shared
    # one has 13: (..., placed, with_load, shared_limit).
    placed, with_load = key[10:12] if len(key) >= 12 else (False, False)
    if placed:
        args.append(getattr(experts, EXPERT_SLOT))
    if with_load:
        raise NotImplementedError("expert_load needs the routed-count diagnostic")
    if key_matched(key):
        args.extend(matched_mod.shared_operands(moe))
    elif key_has_shared(key):
        args.extend(shared_inop_operands(moe))
    return op(*args)


def key_has_shared(key: tuple) -> bool:
    """Whether the op of ``key`` runs the shared expert inside (13 fields, 14 for
    a matched op)."""
    return len(key) >= 13 and bool(key[12])


def key_matched(key: tuple) -> bool:
    """Whether ``key`` is a matched draft op (draft_fused_ep_matched): 14 fields,
    the last (tile_k1, tile_k2, shared shards)."""
    return len(key) == 14


def _route_reason(key: tuple) -> str:
    if key_matched(key):
        reason = matched_mod.reason(key[13][:2], key[13][2])
        return reason + (" router_check" if key_checks_router(key[13]) else "")
    if len(key) < 10 or key[8] == fe.DISPATCH:
        return "all_gather"
    return str(key[8]) + ("+shared_inop" if key_has_shared(key) else "")


def shared_inop_enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_PUSH_SHARED_INOP.get())


def _shared_linears(moe: torch.nn.Module):
    mlp = getattr(moe, "shared_experts", None)
    if mlp is None:
        raise ValueError("SGLANG_TPU_DSV41_FUSED_EP_PUSH_SHARED_INOP: no shared expert")
    return mlp, mlp.gate_up_proj, mlp.down_proj


def shared_inop_limit(moe: torch.nn.Module) -> float:
    """The shared expert's SwiGLU clamp limit, after checking that it runs the
    per-channel FP8 path (apply_tpu_fp8_linear: [K, N] float8_e4m3fn weight,
    [N, 1] float32 scale) the in-op fp8_swiglu_mlp computes op for op."""
    limit, problems = _shared_inop_check(moe)
    if problems:
        raise ValueError(
            "SGLANG_TPU_DSV41_FUSED_EP_PUSH_SHARED_INOP: the shared expert is not the "
            "per-channel FP8 SwiGLU the in-op path computes: " + "; ".join(problems)
        )
    return float(limit)


def _shared_inop_check(moe: torch.nn.Module) -> tuple[Optional[float], list[str]]:
    """(SwiGLU limit, why the in-op shared expert cannot compute this one)."""
    mlp, gate_up, down = _shared_linears(moe)
    limit = getattr(mlp, "swiglu_limit", None)
    problems = []
    if limit is None:
        problems.append("no swiglu_limit")
    for name, lin, k in (("gate_up", gate_up, None), ("down", down, None)):
        w, sc = getattr(lin, "weight", None), getattr(lin, "weight_scale", None)
        if w is None or w.dtype != torch.float8_e4m3fn or w.ndim != 2:
            problems.append(f"{name} weight is not a 2-D float8_e4m3fn [K, N]")
        elif sc is None or sc.dtype != torch.float32 or sc.numel() != w.shape[1]:
            problems.append(f"{name} scale is not per-output-channel float32")
        if getattr(lin, "weight_block_size", None):
            problems.append(f"{name} keeps block-FP8 scales")
    if not problems and gate_up.weight.shape[0] != down.weight.shape[1]:
        problems.append("gate_up K != down N")
    if not problems and gate_up.weight.shape[1] != 2 * down.weight.shape[0]:
        problems.append("gate_up N != 2 * down K")
    return limit, problems


def shared_inop_operands(moe: torch.nn.Module) -> list:
    """(w13 [H, 2I] fp8, s13 [2I] f32, w2 [I, H] fp8, s2 [H] f32) of the TP1
    shared expert, as apply_tpu_fp8_linear reads them (gate then up)."""
    _, gate_up, down = _shared_linears(moe)
    return [
        gate_up.weight,
        gate_up.weight_scale.reshape(-1),
        down.weight,
        down.weight_scale.reshape(-1),
    ]


def push_pad_rows(t_local: int, key: tuple, *, log: bool = True) -> int:
    """The row count a push op (K512 or K32Z) runs ``t_local`` local rows at:
    the smallest SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAD_ROWS bucket >= t_local.
    Else t_local: all-gather (or auto above its bound), the knob unset, or
    t_local in the set or above it. ``log=False``: a probe whose result may not
    be run (no pad line)."""
    if len(key) < 10:
        return t_local
    dispatch, bound = key[8], key[9]
    if dispatch == fe.DISPATCH:
        return t_local
    bigger = [b for b in fe.push_pad_buckets() if b >= t_local]
    rows = bigger[0] if bigger else t_local
    if dispatch == fe.DISPATCH_AUTO and rows > bound:
        return t_local  # auto all-gathers this shape
    if log:
        _log_pad_once(t_local, rows)
    return rows


_PAD_LOGGED: set = set()
# (layer, t_local) pairs whose draft engagement line was logged (eager forwards).
_DRAFT_LOGGED: set = set()


def _log_draft_engagement(
    moe: torch.nn.Module,
    *,
    mode: str,
    t_local: int,
    live,
    used: bool,
    reason: str,
) -> None:
    logger.info(
        "[moe] site=dsv41_draft_fused_ep layer=%s mode=%s t_local=%d live=%s "
        "used=%s reason=%s",
        moe.layer_id,
        mode,
        t_local,
        live,
        used,
        reason,
    )


def _log_draft_forward_once(
    moe: torch.nn.Module, forward_batch, *, t_local: int, key: tuple
) -> None:
    """Skipped only under Dynamo, where logging and the module-level set would
    break the graph or guard on the set. direct_compile sets torch.compiler's
    is_compiling flag while it traces the served forward, so that check would
    silence the line there."""
    if torch.compiler.is_dynamo_compiling():
        return
    if (moe.layer_id, t_local) in _DRAFT_LOGGED:
        return
    _DRAFT_LOGGED.add((moe.layer_id, t_local))
    mode = forward_batch.forward_mode
    reason = _route_reason(key)
    if key == getattr(moe, _LARGE_KEY_ATTR):
        reason += f" (push rows > PUSH_MAX_ROWS {fe.PUSH_MAX_ROWS})"
    logger.info(
        "[moe] site=dsv41_draft_fused_ep layer=%s mode=%s t_local=%d op_rows=%d "
        "used=True reason=%s",
        moe.layer_id,
        "decode" if mode.is_target_verify() or mode.is_decode_or_idle() else "extend",
        t_local,
        push_pad_rows(t_local, key),
        reason,
    )


def _log_pad_once(t_local: int, rows: int) -> None:
    # Skipped only under Dynamo, as _log_draft_forward_once.
    if torch.compiler.is_dynamo_compiling():
        return
    if t_local not in _PAD_LOGGED:
        _PAD_LOGGED.add(t_local)
        logger.info(
            "[moe] site=push_pad_rows used=%s t_local=%d rows=%d%s",
            rows != t_local,
            t_local,
            rows,
            ""
            if rows != t_local
            else " reason=no larger PAD_ROWS bucket or t_local in the set",
        )


def forward_fused_ep_moe(
    moe: torch.nn.Module,
    hidden_states: torch.Tensor,
    forward_batch,
    *,
    input_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """A prepared layer's ``dp_local_forward``: local rows in, this rank's
    complete MoE output out (routed + shared experts), with no DP
    gather/scatter and no post-experts all-reduce.

    ``input_ids`` is unused: hash-routed layers are never prepared, and vision
    routing is excluded by the text-only requirement."""
    key = getattr(moe, _KEY_ATTR)
    t_local = int(hidden_states.shape[0])
    check_equal_dp_rows(t_local, forward_batch, key[0])
    if t_local == 0:
        # Every rank has 0 rows (counts are equal), so no rank enters the op.
        return hidden_states.new_zeros(hidden_states.shape)
    key = _forward_key(moe, t_local)
    if getattr(moe, _DRAFT_ATTR):
        num_real = draft_live_rows(forward_batch)
        _log_draft_forward_once(moe, forward_batch, t_local=t_local, key=key)
    else:
        num_real = real_row_count(forward_batch)
    gating = local_gating_logits(moe, hidden_states, num_real)
    rows = push_pad_rows(t_local, key)
    if rows > t_local:
        # Padding rows: -inf logits route nowhere, so the kernel returns zeros
        # for them; the real rows are unchanged.
        pad = rows - t_local
        result = apply_fused_ep(
            moe,
            torch.nn.functional.pad(hidden_states, (0, 0, 0, pad)),
            torch.nn.functional.pad(gating, (0, 0, 0, pad), value=float("-inf")),
            key=key,
        )
    else:
        result = apply_fused_ep(moe, hidden_states, gating, key=key)
    if isinstance(result, tuple):
        # SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK: the op's whole
        # routing (push padding rows included), compared in this graph with the
        # default router's on the unmasked logits, live rows from num_real.
        out, ids, weights = result
        out = out[:t_local] if rows > t_local else out
        from sglang_tpu.models.deepseek_v41 import draft_router_check

        draft_router_check.record(
            moe, moe.gate(hidden_states).float(), ids, weights, num_real
        )
    elif rows > t_local:
        out = result[:t_local]
    else:
        out = result
    if key_has_shared(key):
        # The op ran the shared expert and added it inside its combine.
        return out
    shared = moe._forward_shared_experts(hidden_states)
    if shared is not None:
        out = out + shared
    return out
