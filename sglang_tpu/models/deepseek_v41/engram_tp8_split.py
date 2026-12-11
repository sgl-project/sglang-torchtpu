# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 Engram K/V projection split over the TP8 layout's ranks.

Under the TP8 layout every rank holds every live row, so every rank streams the
whole per-channel FP8 Engram ``wkv`` weight ([K, (hc_mult + 1) * dim] =
[6144, 25600], 157 MB per Engram layer) for a handful of rows: ~49.5 us per call
at the HBM floor, two Engram layers per forward.

With SGLANG_TPU_DSV41_ENGRAM_TP8_SPLIT each rank keeps one ``dim / W`` column
slice of every block of ``kv`` = [key (hc_mult blocks of dim) | value (dim)]:
rank r owns columns [r * dim / W, (r + 1) * dim / W) of each block. A decode
forward (at most ``MAX_SPLIT_ROWS`` rows, the bucket's rows on every rank)
multiplies its rows by that slice only (an eighth of the bytes), and the gate
(``engram_gate``) needs from the key just two reductions over ``dim`` per row
and hc head: sum(key^2) for its RMS and sum(h * q * k * key) for its dot. Each
rank computes both over its slice, then one all-to-all of copies (the vocab
head's gather idiom, cheaper here than XLA's all_gather) gives
every rank every rank's partial sums and value slice; every rank then finishes
the gate for whole rows (h is replicated). The output is identical on every
rank: the partials are summed in rank order.

Numerics: each kv column is apply_tpu_fp8_linear's (same per-row activation
scale, same full-K FP8 dot, same column scale). The gate's two sums over dim
become W partial sums plus a cross-rank sum (a different f32 order): not
bitwise to the replicated path. Larger forwards (prefill) keep the replicated
projection and the stock gate.
"""

from __future__ import annotations

import functools

import torch

from sglang.srt.layers.linear import ReplicatedLinear
from sglang_tpu._logging import get_logger

logger = get_logger(__name__)

_AXIS = "e"
# Largest decode bucket (verify / draft rows) that takes the split; prefill keeps
# the replicated wkv.
MAX_SPLIT_ROWS = 64
# Ranks the split runs over: the TP8 layout's attention TP group (the world).
WORLD = 8


def split_columns(width_cols: int, dim: int, rank: int, world: int) -> list[slice]:
    """This rank's column slices of kv = [key (hc blocks of dim) | value (dim)]:
    slice r of every block, in block order."""
    assert width_cols % dim == 0 and dim % world == 0
    part = dim // world
    return [
        slice(b * dim + rank * part, b * dim + (rank + 1) * part)
        for b in range(width_cols // dim)
    ]


def split_gate_local(
    x, kv_slice, weight, rank, *, eps: float, clamp_value: float, world: int
):
    """One rank's gate (inside a shard_map over ``_AXIS``): x [T, hc, dim] BF16 (whole
    rows, the same on every rank), kv_slice [T, (hc + 1) * dim / W] BF16 (this rank's
    key slices then value slice), weight [hc, dim] F32 (q_weight * k_weight), rank
    [1] int32 (this rank's mesh position, as data) -> [T, hc, dim] in x's dtype:
    hooks.tpu_dsv41_engram_gate for whole rows.

    The rank is an input, never ``lax.axis_index``: that lowers to partition-id,
    which the serving SPMD compile refuses (kernels/chip_pair.py)."""
    import jax
    import jax.numpy as jnp

    rows, hc, dim = x.shape
    part = dim // world
    rank = rank[0]
    h = x.astype(jnp.float32)
    h_s = jax.lax.dynamic_slice_in_dim(h, rank * part, part, axis=2)
    w_s = jax.lax.dynamic_slice_in_dim(weight, rank * part, part, axis=1)
    key_s = kv_slice[:, : hc * part].astype(jnp.float32).reshape(rows, hc, part)
    value_s = kv_slice[:, hc * part :]  # [T, part] BF16
    partials = jnp.concatenate(
        [jnp.sum(key_s * key_s, axis=-1), jnp.sum(h_s * w_s * key_s, axis=-1)], axis=-1
    )  # [T, 2 * hc] F32
    payload = jnp.concatenate(
        [
            jax.lax.bitcast_convert_type(value_s, jnp.uint16),
            jax.lax.bitcast_convert_type(partials, jnp.uint16).reshape(rows, -1),
        ],
        axis=-1,
    )  # [T, part + 4 * hc] uint16
    width = payload.shape[-1]
    copies = jnp.broadcast_to(payload[None], (world, rows, width)).reshape(-1, width)
    every = jax.lax.all_to_all(copies, _AXIS, 0, 0, tiled=True).reshape(
        world, rows, width
    )
    value = jax.lax.bitcast_convert_type(
        every[..., :part], jnp.bfloat16
    )  # [W, T, part]
    value = jnp.transpose(value, (1, 0, 2)).reshape(rows, dim)  # slices in rank order
    sums = jax.lax.bitcast_convert_type(
        every[..., part:].reshape(world, rows, 2 * hc, 2), jnp.float32
    )
    sums = jnp.sum(sums, axis=0)  # [T, 2 * hc], rank order on every rank
    key_sq, dot = sums[:, :hc], sums[:, hc:]
    rstd = jax.lax.rsqrt(jnp.mean(h * h, axis=-1) + eps) * jax.lax.rsqrt(
        key_sq / dim + eps
    )
    dot = dot * rstd * dim**-0.5
    magnitude = jnp.sqrt(jnp.maximum(jnp.abs(dot), clamp_value))
    negative = (
        jax.lax.bitcast_convert_type(dot, jnp.int32) < 0
    )  # mirrors engram_host.signed_sqrt: sign-bit test keeps -0.0 negative
    gate = jax.nn.sigmoid(jnp.where(negative, -magnitude, magnitude))
    out = h + gate[..., None] * value.astype(jnp.float32)[:, None, :]
    return out.astype(x.dtype)


def _op_name(world: int, hc: int, dim: int, eps: float, clamp_value: float) -> str:
    """eps / clamp are baked into the program, so they are part of the op's name
    (float reprs mapped to identifier characters: 1e+20 -> 1eP20, 1e-06 -> 1em06)."""
    consts = f"e{float(eps)!r}_c{float(clamp_value)!r}"
    consts = consts.replace(".", "p").replace("-", "m").replace("+", "P")
    return (
        f"sglang_tpu_pallas::dsv41_engram_tp8_split_gate_w{world}_h{hc}_d{dim}_{consts}"
    )


def _specs():
    from jax.sharding import PartitionSpec as P

    # x, kv_slice, weight, rank: one block per rank along the leading axis.
    return (P(_AXIS, None, None), P(_AXIS, None), P(_AXIS, None), P(_AXIS)), P(
        _AXIS, None, None
    )


def sharded_gate(mesh, world: int, eps: float, clamp_value: float):
    """The split gate as a shard_map over ``mesh`` (the op's program): (x, kv_slice,
    weight, rank) stacked per rank -> per-rank outputs."""
    import jax

    in_specs, out_spec = _specs()
    return jax.shard_map(
        functools.partial(
            split_gate_local, eps=eps, clamp_value=clamp_value, world=world
        ),
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_spec,
        check_vma=False,
    )


# Ops built at load by prepare_model, keyed (world, eps, clamp_value, hc, dim). The
# forward only reads this dict: Dynamo inlines a functools.cache wrapper and would
# trace the op (and mesh) construction itself, so nothing is built under a tracer.
_OPS: dict = {}


def _gate_op(world: int, eps: float, clamp_value: float, hc: int, dim: int):
    """Build (or return) the torch op of the split gate; builds the mesh, so call it
    at load on every rank."""
    key = (world, eps, clamp_value, hc, dim)
    if key in _OPS:
        return _OPS[key]
    import jax
    from torch_tpu._internal.pallas import get_pallas_mesh

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    # get_pallas_mesh is rank-aligned: mesh position i is distributed rank i.
    mesh = get_pallas_mesh((_AXIS,), (world,))
    from sglang_tpu.models.deepseek_v41.fused_ep_mesh_check import check_pallas_mesh

    check_pallas_mesh(
        mesh, site="engram_tp8_split", whole_chips=False
    )  # SGLANG_TPU_DSV41_FUSED_EP_MESH_CHECK
    sharded = sharded_gate(mesh, world, eps, clamp_value)
    in_specs, out_spec = _specs()

    def _wrapped(
        x: jax.Array, kv_slice: jax.Array, weight: jax.Array, rank: jax.Array
    ) -> jax.Array:
        return sharded(x, kv_slice, weight, rank)

    _wrapped.__annotations__ = {
        "x": jax.Array,
        "kv_slice": jax.Array,
        "weight": jax.Array,
        "rank": jax.Array,
        "return": jax.Array,
    }
    op = cpu_export_jax_op(
        _op_name(world, hc, dim, eps, clamp_value),
        _wrapped,
        mesh=mesh,
        input_partition_specs=in_specs,
        output_partition_specs=(out_spec,),
    )
    op.register_fake(lambda x, *_: torch.empty_like(x))
    _OPS[key] = op
    return op


class Tp8SplitWkv(ReplicatedLinear):
    """An Engram ``wkv`` that also holds this rank's per-block column slice: decode
    forwards (<= MAX_SPLIT_ROWS rows) return only the slice's columns, which the
    gate hook recognises by width and finishes with ``gate_op``; larger forwards
    run the replicated projection."""

    split_width = 0

    def forward(self, x: torch.Tensor):
        rows = x.shape[0] if x.dim() == 2 else 0
        if not 0 < rows <= MAX_SPLIT_ROWS or x.dtype != torch.bfloat16:
            return super().forward(x)
        from sglang_tpu.fp8_linear import apply_tpu_fp8_linear

        if not torch.compiler.is_dynamo_compiling():  # Dynamo cannot trace a logger
            _log_engaged(rows)
        out = apply_tpu_fp8_linear(x, self.split_weight, self.split_scale)
        return out, None


@functools.cache
def _log_engaged(rows: int) -> None:
    logger.info("[dsv41] site=engram_tp8_split used=True rows=%d", rows)


def gate(x, kv, q_weight, k_weight, eps, clamp_value, weight=None):
    """The split gate for a sliced ``kv`` (its width is the full kv width / WORLD), or
    None for the stock gate. ``weight``: the f32 q_weight * k_weight product if
    already built."""
    hc, dim = x.shape[-2:]
    if (
        x.dim() != 3
        or kv.dim() != 2
        or kv.shape[0] != x.shape[0]
        or kv.dtype != torch.bfloat16
        or kv.shape[-1] * WORLD != (hc + 1) * dim
    ):
        return None
    if weight is None:
        weight = q_weight.float() * k_weight.float()
    op = _OPS.get((WORLD, float(eps), float(clamp_value), int(hc), int(dim)))
    if op is None:
        # A sliced kv exists only after prepare_model, which builds the op; the
        # stock gate cannot take an eighth-width kv, so this is a wiring error.
        raise RuntimeError(
            "Engram TP8 split gate op was not built at load for these constants"
        )
    return op(
        x.contiguous(),
        kv.contiguous(),
        weight.float().contiguous(),
        _rank_tensor(x.device),
    )


def _rank_tensor(device: torch.device) -> torch.Tensor:
    """This rank's mesh position as [1] int32 data: the lifted attention-TP rank
    tensor (a program input on every rank; split_reason checks it is the world
    rank), as twoshot_all_reduce's rank-input op takes it."""
    from sglang.srt.layers import dp_attention

    return dp_attention._rank_tensor("attn_tp", device).to(torch.int32).reshape(1)


def split_reason(wkv, x_dim: int, hc: int) -> str | None:
    """Why ``wkv`` keeps only the replicated projection, or None to split it."""
    import torch.distributed as dist

    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
    from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled

    if not dsv41_tp8_layout_enabled():
        return "not the TP8 layout"
    if dist.get_world_size() != WORLD:
        return f"world {dist.get_world_size()} != {WORLD}"
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if parallel.attn_tp_size != WORLD or parallel.attn_tp_rank != dist.get_rank():
        # The gate takes its rank from the attention-TP rank tensor.
        return (
            f"attention TP {parallel.attn_tp_size} (rank {parallel.attn_tp_rank}) "
            f"is not the world's {WORLD} ranks (rank {dist.get_rank()})"
        )
    if type(wkv) is not ReplicatedLinear:
        return f"wkv is a {type(wkv).__name__}"
    method = wkv.quant_method
    if (
        type(method) is not Fp8LinearMethod
        or getattr(method, "use_marlin", False)
        or getattr(method, "use_mxfp8", False)
    ):
        return f"wkv's quant method {type(method).__name__} is not channelwise FP8"
    weight = getattr(wkv, "weight", None)
    scale = getattr(wkv, "weight_scale", None)
    shape = (wkv.input_size, (hc + 1) * x_dim)
    if (
        weight is None
        or scale is None
        or weight.dtype != torch.float8_e4m3fn
        or tuple(weight.shape) != shape
        or getattr(wkv, "weight_block_size", None) is not None
        or wkv.bias is not None
        or tuple(scale.shape) not in ((shape[1],), (shape[1], 1))
    ):
        return "it needs the per-channel FP8 [K, N] weight and [N] scales, no bias"
    if getattr(wkv, "input_scale", None) is not None:
        return "a static activation scale (the split GEMV uses dynamic row scales)"
    if x_dim % (WORLD * 128):
        return f"dim {x_dim} does not split into {WORLD} whole 128-lane slices"
    return None


def prepare_model(model) -> int:
    """Give every eligible Engram ``wkv`` its per-block column slice (after weight
    processing, on every rank) and build the gate op; returns how many."""
    import torch.distributed as dist

    from sglang.srt.layers.engram import Engram

    engrams = [m for m in model.modules() if isinstance(m, Engram)]
    if not engrams:
        return 0
    dims = {tuple(e.q_weight.shape) for e in engrams}
    if len(dims) != 1:
        logger.info("DSV4.1 Engram TP8 split: mixed q_weight shapes %s", dims)
        return 0
    hc, dim = next(iter(dims))
    consts = {(float(e.eps), float(e.clamp_value)) for e in engrams}
    if len(consts) != 1:
        logger.info("DSV4.1 Engram TP8 split: mixed eps / clamp %s", consts)
        return 0
    reasons = {split_reason(e.wkv, dim, hc) for e in engrams}
    reasons.discard(None)
    if reasons:
        logger.info("DSV4.1 Engram TP8 split off: %s", "; ".join(sorted(reasons)))
        return 0
    rank = dist.get_rank()
    for engram in engrams:
        wkv = engram.wkv
        cols = split_columns(wkv.weight.shape[1], dim, rank, WORLD)
        device = wkv.weight.device
        # Owned tensors from host copies (a device slice stays a deferred view
        # under DEFER_AND_FUSE, as engram_columns.prepare_model notes).
        host_w = wkv.weight.data.to("cpu", copy=True)
        host_s = wkv.weight_scale.data.to("cpu", torch.float32, copy=True).reshape(-1)
        split_weight = torch.cat([host_w[:, c] for c in cols], dim=1).contiguous()
        split_scale = torch.cat([host_s[c] for c in cols]).contiguous()
        wkv.__class__ = Tp8SplitWkv
        wkv.register_buffer("split_weight", split_weight.to(device), persistent=False)
        wkv.register_buffer("split_scale", split_scale.to(device), persistent=False)
        wkv.split_width = split_weight.shape[1]
        wkv._derived_weight_cache_error = (
            "Online weight updates are not supported with "
            "SGLANG_TPU_DSV41_ENGRAM_TP8_SPLIT: the Engram wkv column slices would "
            "keep the old weights. Restart without it to update weights."
        )
    _gate_op(WORLD, float(engrams[0].eps), float(engrams[0].clamp_value), hc, dim)
    # The rank tensors exist before any trace (a first request inside one raises).
    from sglang.srt.layers import dp_attention

    split_device = engrams[0].wkv.split_weight.device
    for dev in {split_device, torch.device(split_device.type)}:
        if ("attn_tp", dev) not in dp_attention._RANK_TENSORS:
            dp_attention._init_rank_tensors(dev)
    logger.info(
        "DSV4.1 Engram TP8 split on %d layers: rank %d holds %d of %d kv columns "
        "(+%.1f MB per layer), decode rows <= %d",
        len(engrams),
        rank,
        engrams[0].wkv.split_width,
        engrams[0].wkv.weight.shape[1],
        engrams[0].wkv.split_weight.numel() / 1e6,
        MAX_SPLIT_ROWS,
    )
    return len(engrams)
