# SPDX-License-Identifier: Apache-2.0
# NOTE: do *not* add `from __future__ import annotations` here: the op body
# built in `_make_jax_fn` is registered through
# `sglang_tpu.pallas_jax_op.cpu_export_jax_op`, which inspects
# `param.annotation is jax.Array`.
"""DeepSeek-V4.1 Flash routed experts on ``fused_ep_moe_v2`` inside SGLang.

The V4.1 provider of ``sglang_tpu.moe.fused_ep``: opt-in with
``SGLANG_TPU_MOE_FUSED_EP_KERNEL_IMPL=v2|push|auto``. Unset, nothing in this
module runs: the plugin hook that calls it (``sglang_tpu/hooks/moe_fused_ep.py``)
is not registered.

With the switch off, every V4.1 MoE layer under attention DP8 + EP8 gathers
all ranks' hidden states (``dp_gather_replicate``), runs gate, top-k and
gmm_v2 on the gathered rows, all-reduces the expert sums and scatters each
rank its rows back (``NonCudaDecoderMixin._run_moe_ffn_dp_sync`` in
``sglang.srt.models.deepseek_v4_platform_stage``). With it
on, preparation sets ``fused_ep.DP_LOCAL_FORWARD_ATTR`` on every eligible layer;
the plugin's AROUND hook on ``_run_moe_ffn_dp_sync``
(``sglang_tpu/hooks/moe_fused_ep.py``) calls it with this rank's own rows, and
it:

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

Expert location. With ``--init-expert-location`` (and ``--ep-num-redundant-experts``
for replica slots) SGLang's weight loader stores each target layer's experts in
physical slot order, so a layer holds more than E / EP experts when it has
replicas. Such a layer is placed: the op is the ``_placed`` variant, which takes
the replicated int32 ``[E, R]`` logical -> physical slot table (``expert_slot``)
cut from the same expert location metadata the loader read; the kernel splits
the rows of an expert over its slots. Gate logits, the score bias and the top-k
stay in logical order. Layers that do not load by the metadata (draft layers)
keep the unplaced op, its name and its cache key; a layer that loads by it and
has no row in it is refused.

Expert distribution recorder. A fused layer never runs the layer's TopK, where
SGLang counts routed experts. With ``--expert-distribution-recorder-mode stat``
a placed layer's op is the ``_load`` variant: it also returns the rows this
call sent to each physical slot (the kernel's ``expert_load``, from zero), and
``fused_ep.record_expert_load`` hands them to SGLang's recorder after every
execute. Unset, the op, its name and the compiled programs are unchanged.
"""

import contextlib
import functools
import logging
import zlib
from threading import Lock
from typing import Callable, Optional

import torch

from sglang_tpu.models.deepseek_v41 import fused_ep as fe
from sglang_tpu.moe.fused_ep import (
    DP_LOCAL_FORWARD_ATTR,
    IMPL_ENV,
    FusedEpImpl,
    expert_slot_replicas,
    expert_slot_table,
    record_expert_load,
    unmet_global_requirements,
)

logger = logging.getLogger(__name__)

# Set on a DeepseekV2MoE once its experts carry the fused-EP operands, together
# with its DP_LOCAL_FORWARD_ATTR (read by the _run_moe_ffn_dp_sync hook).
READY_ATTR = "_tpu_dsv41_fused_ep_ready"
_KEY_ATTR = "_tpu_dsv41_fused_ep_key"
_RANK_ATTR = "_tpu_dsv41_fused_ep_ep_rank"
# Set on a prepared layer whose op is the ``_load`` variant.
_LOAD_ATTR = "_tpu_dsv41_fused_ep_returns_load"

# Buffers registered on the FusedMoE (``moe.experts``).
W1, W2, W1_SCALE, W2_SCALE, RANK = (
    "_fused_ep_w1",
    "_fused_ep_w2",
    "_fused_ep_w1_scale",
    "_fused_ep_w2_scale",
    "_fused_ep_rank",
)
# int32 [E, R] logical -> physical slot table of a placed layer.
EXPERT_SLOT = "_fused_ep_expert_slot"

_DEFAULT_MESH_AXIS = "ep"
_EXPERTS_PER_CHUNK = 8

_OPS: dict[tuple, Callable] = {}
_OPS_LOCK = Lock()
# Test hook: replaces fused_ep_moe_v2 in ops built while set (kernel_override).
_KERNEL_FN: Optional[Callable] = None
# sglang_tpu.rank_local.traced_rank, resolved at preparation (needs torch_tpu).
_TRACED_RANK: Optional[Callable] = None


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


def _dispatch_tag(dispatch: str, push_options: tuple, push_max_rows: int = 0) -> str:
    if dispatch == fe.DISPATCH:
        return ""
    if dispatch == fe.DISPATCH_PUSH:
        tag = "_push"
    elif dispatch == fe.DISPATCH_AUTO:
        tag = f"_auto{int(push_max_rows)}"
    else:
        raise ValueError(f"dispatch must be one of {fe.DISPATCHES}, got {dispatch!r}")
    if push_options:
        tag += f"_o{zlib.crc32(repr(push_options).encode()):08x}"
    return tag


def _op_name(
    ep: int,
    topk: int,
    renormalize: bool,
    routed_scaling_factor: float,
    logical_intermediate_size: int,
    axis_name: str = _DEFAULT_MESH_AXIS,
    dispatch: str = fe.DISPATCH,
    push_options: tuple = (),
    push_max_rows: int = 0,
    placed: bool = False,
    load: bool = False,
) -> str:
    """One torch custom-op name per closure configuration (the kernel's other
    settings are module constants of fused_ep and part of the name too). A
    placed op takes the expert slot table as one more operand; a ``load`` op
    also returns the rows sent to each slot."""
    return (
        f"sglang_tpu_pallas::dsv41_fused_ep_ep{ep}_k{topk}_r{int(renormalize)}"
        f"_s{_tag(routed_scaling_factor)}_i{logical_intermediate_size}"
        f"_c{fe.CAPACITY}_q{fe.RHS_QB}_{axis_name}"
        f"{_dispatch_tag(dispatch, push_options, push_max_rows)}"
        f"{'_placed' if placed else ''}"
        f"{'_load' if load else ''}"
    )


def is_placed(experts: torch.nn.Module) -> bool:
    """Whether a prepared layer's op takes the ``expert_slot`` table: only a
    placed layer registers the ``EXPERT_SLOT`` buffer."""
    return getattr(experts, EXPERT_SLOT, None) is not None


def returns_load(moe: torch.nn.Module) -> bool:
    """Whether a prepared layer runs the ``_load`` op (placed, recorder on)."""
    return bool(getattr(moe, _LOAD_ATTR, False))


def _make_jax_fn(
    mesh,
    ep: int,
    topk: int,
    renormalize: bool,
    routed_scaling_factor: float,
    logical_intermediate_size: int,
    axis_name: str,
    dispatch: str = fe.DISPATCH,
    push_options: tuple = (),
    push_max_rows: int = 0,
    placed: bool = False,
    load: bool = False,
):
    """The exported JAX body, its input and its output partition specs.

    Arguments arrive as global arrays: rows of x/gating, experts of the
    weights and scales, and the rank vector are sharded on the EP axis (each
    rank's torch tensor is its shard); the correction bias is replicated, as
    it is indexed by global expert id. A placed op also takes the replicated
    int32 [E, R] logical -> physical slot table. A ``load`` op (placed only)
    also returns the replicated int32 [physical slots] rows this call sent to
    each slot.
    """
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    if load and not placed:
        raise ValueError("a load op is a placed op: slots come from the table")

    moe = fe.make_fused_ep_moe(
        mesh,
        ep=ep,
        topk=topk,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
        logical_intermediate_size=logical_intermediate_size,
        dispatch=dispatch,
        push_options=dict(push_options) or None,
        push_max_rows=push_max_rows,
        kernel_fn=_KERNEL_FN,
        jit=False,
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
    ) -> tuple[jax.Array, jax.Array]:
        # The kernel adds this call's rows to the counter it is given.
        zero_load = jnp.zeros((w1.shape[0],), jnp.int32)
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
            zero_load,
        )

    rows = P(axis_name)
    in_specs = (rows,) * 6 + (P(), rows)
    if load:
        return dsv41_fused_ep_placed_load, in_specs + (P(),), (rows, P())
    if placed:
        return dsv41_fused_ep_placed, in_specs + (P(),), (rows,)
    return dsv41_fused_ep, in_specs, (rows,)


def _fake_like_x(x, *_args):
    # The output is sharded like x, so the local result has x's shape and
    # dtype. Registered over cpu_export_jax_op's export-based fake so that a
    # Dynamo trace does not lower the Pallas kernel once per MoE layer.
    return torch.empty_like(x)


def _fake_with_load(ep: int):
    def fake(x, _gating, w1, *_args):
        # w1 is this rank's shard: one row per local slot.
        slots = int(w1.shape[0]) * ep
        return torch.empty_like(x), x.new_empty((slots,), dtype=torch.int32)

    return fake


def _build_op(
    ep: int,
    topk: int,
    renormalize: bool,
    routed_scaling_factor: float,
    logical_intermediate_size: int,
    axis_name: str = _DEFAULT_MESH_AXIS,
    dispatch: str = fe.DISPATCH,
    push_options: tuple = (),
    push_max_rows: int = 0,
    placed: bool = False,
    load: bool = False,
) -> Callable:
    mesh = _get_mesh(ep, axis_name)
    fn, in_specs, out_specs = _make_jax_fn(
        mesh,
        ep,
        topk,
        renormalize,
        routed_scaling_factor,
        logical_intermediate_size,
        axis_name,
        dispatch,
        push_options,
        push_max_rows,
        placed,
        load,
    )
    op = _export_op(
        _op_name(
            ep,
            topk,
            renormalize,
            routed_scaling_factor,
            logical_intermediate_size,
            axis_name,
            dispatch,
            push_options,
            push_max_rows,
            placed,
            load,
        ),
        fn,
        mesh=mesh,
        input_partition_specs=in_specs,
        output_partition_specs=out_specs,
    )
    if hasattr(op, "register_fake"):
        op.register_fake(_fake_with_load(ep) if load else _fake_like_x)
    return op


def _get_op(
    ep: int,
    topk: int,
    renormalize: bool,
    routed_scaling_factor: float,
    logical_intermediate_size: int,
    axis_name: str = _DEFAULT_MESH_AXIS,
    dispatch: str = fe.DISPATCH,
    push_options: tuple = (),
    push_max_rows: int = 0,
    placed: bool = False,
    load: bool = False,
) -> Callable:
    key = (
        int(ep),
        int(topk),
        bool(renormalize),
        float(routed_scaling_factor),
        int(logical_intermediate_size),
        str(axis_name),
        str(dispatch),
        tuple(push_options),
        int(push_max_rows),
    )
    if load:
        key += (bool(placed), True)
    elif placed:
        # An unplaced op's key stays the nine fields above.
        key += (True,)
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


def layer_skip_reason(moe: torch.nn.Module) -> Optional[str]:
    """Why a V4.1 MoE layer keeps the gmm_v2 path although the switch is on.
    The decision depends only on the model config, so all ranks agree."""
    if moe.is_nextn:
        return "NextN/MTP draft layer"
    if moe.is_hash:
        return "hash-routed layer (token-id top-k)"
    return None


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


def _placing_metadata(moe: torch.nn.Module):
    """The global expert location metadata when ``moe`` loads by it (its experts
    sit in physical slot order), else None: a draft layer, or no metadata."""
    if not getattr(moe.experts, "uses_expert_location", False):
        return None
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata

    return get_global_expert_location_metadata()


def unmet_layer_requirements(
    moe: torch.nn.Module, *, ep: int, multimodal_enabled: Optional[bool]
) -> list[str]:
    """Per-layer conditions (empty when all hold)."""
    config = moe.config
    experts = moe.experts
    gate = moe.gate
    n_routed = int(config.n_routed_experts)
    # A layer that loads by the expert location holds the slots it lists.
    metadata = _placing_metadata(moe)
    if metadata is None:
        n_slots = n_routed
        slots_requirement = (
            "routed experts split evenly over EP (replica slots need a "
            "non-trivial --init-expert-location)"
        )
    else:
        n_slots = int(metadata.num_physical_experts)
        slots_requirement = (
            f"{n_slots} expert slots over EP, as the expert location lists per "
            "layer (--ep-num-redundant-experts adds the replica slots)"
        )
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
            and _gmm_fp4_layout(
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
            slots_requirement,
            int(getattr(experts, "num_local_experts", -1)) * ep == n_slots,
        ),
        (
            # Core loads a layer the expert location does not list in logical
            # order (its fallback for draft layers): it would run unplaced.
            "a row for this layer in --init-expert-location",
            metadata is None or int(moe.layer_id) < metadata.num_layers,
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
def prepare_moe_layer_for_fused_ep(
    moe: torch.nn.Module,
    *,
    ep: int,
    ep_rank: int,
    multimodal_enabled: Optional[bool],
    impl: FusedEpImpl,
    replicas: Optional[int] = None,
    record_load: bool = False,
) -> bool:
    """Replace one layer's gmm-layout expert tensors by the kernel operands,
    build its op and set its DP_LOCAL_FORWARD_ATTR. Returns False for a layer
    that keeps the gmm_v2 path; raises when the switch cannot be honored.
    A layer that loads by the expert location metadata also gets its slot
    table; ``replicas`` is the table width shared by all layers (default: the
    metadata's). With ``record_load`` such a layer's op also returns the rows
    sent to each slot, for the expert distribution recorder."""
    if getattr(moe, READY_ATTR, False):
        return True
    reason = layer_skip_reason(moe)
    if reason is not None:
        logger.info(
            "%s=%s: layer %s keeps gmm_v2 (%s).",
            IMPL_ENV,
            impl.name,
            getattr(moe, "layer_id", "?"),
            reason,
        )
        return False
    unmet = unmet_layer_requirements(moe, ep=ep, multimodal_enabled=multimodal_enabled)
    if unmet:
        raise ValueError(
            f"{IMPL_ENV}={impl.name}, but MoE layer "
            f"{getattr(moe, 'layer_id', '?')} cannot run fused EP: needs "
            + "; ".join(unmet)
        )

    config = moe.config
    key = (
        int(ep),
        int(config.num_experts_per_tok),
        bool(config.norm_topk_prob),
        float(moe.routed_scaling_factor),
        int(config.moe_intermediate_size),
        _DEFAULT_MESH_AXIS,
        impl.dispatch,
        impl.push_options,
        impl.push_max_rows,
    )
    metadata = _placing_metadata(moe)
    slot_table = None
    load = False
    if metadata is not None:
        key += (True,)
        if replicas is None:
            replicas = expert_slot_replicas(metadata)
        slot_table = expert_slot_table(metadata, int(moe.layer_id), replicas)
        if record_load:
            key += (True,)
            load = True
    # Build the op first (outside Dynamo): a failure leaves the gmm-layout weights.
    _get_op(*key)

    experts = moe.experts
    hidden = int(experts.w13_weight.shape[1]) * 2
    padded_inter = int(experts.w2_weight.shape[1]) * 2
    device = experts.w13_weight.data.device
    w1 = _convert_weight(experts, "w13_weight")
    w2 = _convert_weight(experts, "w2_weight")
    s1 = _convert_scale(experts, "w13_weight_scale", k=hidden)
    s2 = _convert_scale(experts, "w2_weight_scale", k=padded_inter)
    rank = torch.tensor([[ep_rank]], dtype=torch.int32).to(device)
    for name, tensor in ((W1, w1), (W2, w2), (W1_SCALE, s1), (W2_SCALE, s2)):
        experts.register_buffer(name, tensor, persistent=False)
    experts.register_buffer(RANK, rank, persistent=False)
    if slot_table is not None:
        experts.register_buffer(EXPERT_SLOT, slot_table.to(device), persistent=False)

    setattr(moe, _KEY_ATTR, key)
    setattr(moe, _RANK_ATTR, int(ep_rank))
    setattr(moe, _LOAD_ATTR, load)
    # Read by the _run_moe_ffn_dp_sync hook: from now on this layer runs on
    # local rows only (the gmm_v2 tensors are gone).
    setattr(moe, DP_LOCAL_FORWARD_ATTR, functools.partial(forward_fused_ep_moe, moe))
    setattr(moe, READY_ATTR, True)
    return True


def prepare_model_for_fused_ep(model: torch.nn.Module, *, impl: FusedEpImpl) -> int:
    """Prepare every eligible V4.1 MoE layer of ``model`` for ``impl``; returns
    the count (the provider entry point of ``sglang_tpu.moe.fused_ep``)."""
    global _TRACED_RANK
    layers = [m for m in model.modules() if is_dsv41_moe(m)]
    if not layers:
        logger.info(
            "%s=%s: %s has no DeepSeek-V4.1 MoE layer.",
            IMPL_ENV,
            impl.name,
            type(model).__name__,
        )
        return 0

    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    from sglang.srt.layers.moe import get_moe_a2a_backend
    from sglang.srt.runtime_context import get_exec, get_parallel

    parallel = get_parallel()
    exec_ctx = get_exec()
    # Layers that load by the expert location get their slot table below (and,
    # with the recorder on, return their row counts).
    unmet = unmet_global_requirements(
        parallel,
        exec_ctx,
        get_moe_a2a_backend(),
        require_trivial_expert_location=False,
        records_expert_load=True,
    )
    if unmet:
        raise ValueError(f"{IMPL_ENV}={impl.name} needs " + "; ".join(unmet))
    record_load = exec_ctx.moe.expert_distribution_recorder_mode is not None
    ep = int(parallel.moe_ep_size)
    ep_rank = int(parallel.moe_ep_rank)
    _TRACED_RANK = _resolve_traced_rank()
    multimodal = _multimodal_enabled()

    # One table width for every layer, so the placed layers share one op.
    metadata = get_global_expert_location_metadata()
    replicas = None if metadata is None else expert_slot_replicas(metadata)
    prepared = [
        m
        for m in layers
        if prepare_moe_layer_for_fused_ep(
            m,
            ep=ep,
            ep_rank=ep_rank,
            multimodal_enabled=multimodal,
            impl=impl,
            replicas=replicas,
            record_load=record_load,
        )
    ]
    if record_load:
        # A placed layer that keeps gmm_v2 (hash-routed) would be missing from
        # the dump, so it is refused.
        unrecorded = [
            m.layer_id
            for m in layers
            if m not in prepared and _placing_metadata(m) is not None
        ]
        if unrecorded:
            raise ValueError(
                f"{IMPL_ENV}={impl.name} with --expert-distribution-recorder-mode: "
                f"MoE layers {unrecorded} keep gmm_v2, and the recorder is only "
                "supported when every layer that loads by the expert location "
                "runs fused EP"
            )
    if prepared:
        key = getattr(prepared[0], _KEY_ATTR)
        logger.info(
            "%s=%s: %d of %d MoE layers run fused_ep_moe_v2 (dispatch %s, op %s, "
            "ep rank %d); %d keep gmm_v2.",
            IMPL_ENV,
            impl.name,
            len(prepared),
            len(layers),
            impl.dispatch,
            _op_name(*key),
            ep_rank,
            len(layers) - len(prepared),
        )
        placed = [m for m in prepared if is_placed(m.experts)]
        if placed:
            logger.info(
                "Expert location: %d of %d prepared layers take an expert_slot "
                "table (%d slots per rank, up to %d slots per expert).",
                len(placed),
                len(prepared),
                int(placed[0].experts.num_local_experts),
                replicas,
            )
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


def real_row_count(forward_batch, *, count_live_requests: bool = False):
    """This rank's real rows as a device scalar, or None (treat all as real).

    ``num_token_non_padded`` is the LOCAL count derived from the batch's own
    token count (``ForwardBatch.set_local_num_token_non_padded``; set whenever
    ``moe_ep_size > 1``). With attention TP 1 it is the number of real rows at
    the head of this rank's hidden states: decode rows past the real batch,
    extend tokens past the real prompt chunk and every row of an idle rank
    (count 0) are padding. It is a tensor, so the compiled graph does not
    specialize on it.

    A target-verify batch is built at its batch bucket, so that count includes
    the padded requests' rows. With ``count_live_requests`` the count is
    instead the live requests (pool row != 0, the plan's padding row) times
    the rows each verifies: the live requests are the head of the bucket.
    """
    if count_live_requests and forward_batch.forward_mode.is_target_verify():
        live = (forward_batch.req_pool_indices != 0).sum(dtype=torch.int32)
        return live * int(forward_batch.spec_info.draft_token_num)
    return forward_batch.num_token_non_padded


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
    moe: torch.nn.Module, hidden_states: torch.Tensor, gating: torch.Tensor
) -> torch.Tensor:
    """The routed experts of this rank's rows, routed scale included."""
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
    if is_placed(experts):
        args.append(getattr(experts, EXPERT_SLOT))
    if returns_load(moe):
        out, load = op(*args)
        record_expert_load(load, int(moe.layer_id))
        return out
    return op(*args)


def forward_fused_ep_moe(
    moe: torch.nn.Module,
    hidden_states: torch.Tensor,
    forward_batch,
    *,
    input_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """A prepared layer's DP_LOCAL_FORWARD_ATTR: local rows in, this rank's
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
    # Only a layer whose counts are recorded needs the exact verify rows.
    num_real = real_row_count(forward_batch, count_live_requests=returns_load(moe))
    gating = local_gating_logits(moe, hidden_states, num_real)
    out = apply_fused_ep(moe, hidden_states, gating)
    shared = moe._forward_shared_experts(hidden_states)
    if shared is not None:
        out = out + shared
    return out
