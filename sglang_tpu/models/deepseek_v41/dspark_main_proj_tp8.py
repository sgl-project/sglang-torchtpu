# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 DSpark stage-0 ``main_proj`` column-sharded across the TP8 layout.

In ``DeepseekV4ForCausalLMDSpark``, stage 0 projects the concatenated target
auxiliary hidden states (``[T, 15360]`` -> ``[T, 5120]``) through a
``ReplicatedLinear`` before ``main_norm`` and the three draft stages' KV
projections. Under the TP8 layout every rank holds the same replicated rows,
so every rank streams the full ``78.64 MB`` FP8 weight matrix on every verify
/ commit cycle.

With ``SGLANG_TPU_DSV41_DSPARK_MAIN_PROJ_TP8=1`` each rank keeps its contiguous
``output_size / 8`` column slice (``640`` columns = ``5 x 128`` MXU lanes,
``9.83 MB`` in FP8) alongside the full weight. For decode / verify / commit
forwards (2-D BF16 inputs of at most ``MAX_SPLIT_ROWS`` rows), each rank
computes its local ``[T, 640]`` slice and gathers all 8 slices in rank order
into ``[T, 5120]`` via one ``all_to_all`` of copies (SPMD-safe without
``partition_id``, and async-overlappable under
``--xla_tpu_enable_async_all_to_all``). Prefill / extend forwards above
``MAX_SPLIT_ROWS`` keep the replicated projection to avoid large-M collective
traffic.

Numerics: every rank quantizes the exact same full-K ``[T, 15360]`` rows with
the exact same per-row scale, multiplies by the exact same per-column FP8
weights and FP32 column scales over the full ``K = 15360`` contraction, and
concatenates the 8 column slices with no extra arithmetic — bit-identical to
the replicated projection.
"""

from __future__ import annotations

import functools

import torch

from sglang.srt.layers.linear import ReplicatedLinear
from sglang_tpu._logging import get_logger

logger = get_logger(__name__)

_AXIS = "e"
# Largest decode / verify / commit row count that takes the column-parallel
# split; larger prefill / extend forwards keep the replicated projection.
MAX_SPLIT_ROWS = 64
# Ranks the split runs over: the TP8 layout's attention-TP group (the world).
WORLD = 8
# Output shard alignment (128 MXU lanes).
_LANE_ALIGN = 128


def split_column_slice(output_size: int, rank: int, world: int = WORLD) -> slice:
    """This rank's contiguous column slice of ``[0, output_size)``."""
    assert output_size % world == 0, f"output_size {output_size} not divisible by {world}"
    assert 0 <= rank < world, f"rank {rank} out of [0, {world})"
    part = output_size // world
    return slice(rank * part, (rank + 1) * part)


def gather_columns_local(part, *, world: int):
    """Gather ``[T, N / W]`` BF16 column slices across ``world`` ranks into
    ``[T, N]`` BF16 in rank order, inside a ``shard_map`` over ``_AXIS``.

    Uses an ``all_to_all`` of ``world`` copies rather than XLA ``all_gather``:
    it needs no rank id (no ``partition_id`` under shared SPMD compilation) and
    overlaps independent TensorCore work under
    ``--xla_tpu_enable_async_all_to_all``.
    """
    import jax
    import jax.numpy as jnp

    rows, width = part.shape
    copies = jnp.broadcast_to(part[None], (world, rows, width))
    every = jax.lax.all_to_all(
        copies.reshape(world * rows, width), _AXIS, 0, 0, tiled=True
    ).reshape(world, rows, width)
    return jnp.transpose(every, (1, 0, 2)).reshape(rows, world * width)


def _op_name(world: int, output_size: int) -> str:
    return f"sglang_tpu_pallas::dsv41_dspark_main_proj_gather_w{world}_n{output_size}"


def _specs():
    from jax.sharding import PartitionSpec as P

    return (P(_AXIS, None),), P(_AXIS, None)


def sharded_gather(mesh, world: int):
    """The column gather as a ``shard_map`` over ``mesh``: stacked per-rank
    ``[W * T, N / W]`` -> per-rank ``[W * T, N]``."""
    import jax

    in_specs, out_spec = _specs()
    return jax.shard_map(
        functools.partial(gather_columns_local, world=world),
        mesh=mesh,
        in_specs=in_specs,
        out_specs=out_spec,
        check_vma=False,
    )


# Ops built at load by prepare_model, keyed (world, output_size). The forward
# only reads this dict so nothing builds an op or mesh under a tracer.
_OPS: dict[tuple[int, int], object] = {}


def _gather_op(world: int, output_size: int):
    """Build (or return) the torch op of the column gather; call at load on
    every rank."""
    key = (world, output_size)
    if key in _OPS:
        return _OPS[key]
    import jax
    from torch_tpu._internal.pallas import get_pallas_mesh

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    mesh = get_pallas_mesh((_AXIS,), (world,))
    from sglang_tpu.models.deepseek_v41.fused_ep_mesh_check import check_pallas_mesh

    check_pallas_mesh(mesh, site="dspark_main_proj_tp8", whole_chips=False)
    sharded = sharded_gather(mesh, world)
    in_specs, out_spec = _specs()

    def _wrapped(part: jax.Array) -> jax.Array:
        return sharded(part)

    _wrapped.__annotations__ = {
        "part": jax.Array,
        "return": jax.Array,
    }
    op = cpu_export_jax_op(
        _op_name(world, output_size),
        _wrapped,
        mesh=mesh,
        input_partition_specs=in_specs,
        output_partition_specs=(out_spec,),
    )
    op.register_fake(
        lambda part: part.new_empty((part.shape[0], part.shape[1] * world))
    )
    _OPS[key] = op
    return op


def gather_columns(part: torch.Tensor, *, world: int = WORLD) -> torch.Tensor:
    """Gather local ``[T, N / world]`` BF16 slice into ``[T, N]`` BF16 via the
    load-time op."""
    output_size = int(part.shape[-1]) * world
    op = _OPS.get((world, output_size))
    if op is None:
        raise RuntimeError(
            "DSpark main_proj TP8 gather op was not built at load for "
            f"(world={world}, output_size={output_size})"
        )
    return op(part.contiguous())


class Tp8SplitMainProj(ReplicatedLinear):
    """A DSpark stage-0 ``main_proj`` that also holds this rank's column slice:
    decode / verify / commit forwards (2-D BF16, ``1 <= rows <= MAX_SPLIT_ROWS``)
    project only the local ``output_size / WORLD`` columns and gather across the
    TP8 group; larger forwards keep the replicated projection."""

    split_width: int = 0
    split_is_fp8: bool = False
    split_world: int = WORLD

    def forward(self, x: torch.Tensor):
        rows = x.shape[0] if x.dim() == 2 else 0
        if not 0 < rows <= MAX_SPLIT_ROWS or x.dtype != torch.bfloat16:
            return super().forward(x)
        if not torch.compiler.is_dynamo_compiling():
            _log_engaged(rows, self.split_is_fp8)
        if self.split_is_fp8:
            from sglang_tpu.fp8_linear import apply_tpu_fp8_linear

            local = apply_tpu_fp8_linear(x, self.split_weight, self.split_scale)
        else:
            local = torch.nn.functional.linear(x, self.split_weight)
        out = gather_columns(local, world=self.split_world)
        return out, None


@functools.cache
def _log_engaged(rows: int, is_fp8: bool) -> None:
    logger.info(
        "[dsv41] site=dspark_main_proj_tp8 used=True rows=%d fp8=%s",
        rows,
        is_fp8,
    )


def split_reason(main_proj) -> str | None:
    """Why ``main_proj`` keeps only the replicated projection, or None to split."""
    import torch.distributed as dist

    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled

    if not dsv41_tp8_layout_enabled():
        return "not the TP8 layout"
    if dist.get_world_size() != WORLD:
        return f"world {dist.get_world_size()} != {WORLD}"
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if parallel.attn_tp_size != WORLD or parallel.attn_tp_rank != dist.get_rank():
        return (
            f"attention TP {parallel.attn_tp_size} (rank {parallel.attn_tp_rank}) "
            f"is not the world's {WORLD} ranks (rank {dist.get_rank()})"
        )
    if type(main_proj) is not ReplicatedLinear:
        return f"main_proj is a {type(main_proj).__name__}"
    if main_proj.bias is not None:
        return "main_proj has a bias"
    output_size = int(main_proj.output_size)
    input_size = int(main_proj.input_size)
    if output_size % (WORLD * _LANE_ALIGN):
        return (
            f"output_size {output_size} does not split into {WORLD} whole "
            f"{_LANE_ALIGN}-lane slices"
        )
    method = main_proj.quant_method
    weight = getattr(main_proj, "weight", None)
    if type(method) is Fp8LinearMethod:
        if getattr(method, "use_marlin", False) or getattr(method, "use_mxfp8", False):
            return "main_proj FP8 method is marlin or mxfp8"
        scale = getattr(main_proj, "weight_scale", None)
        if (
            weight is None
            or scale is None
            or weight.dtype != torch.float8_e4m3fn
            or tuple(weight.shape) != (input_size, output_size)
            or getattr(main_proj, "weight_block_size", None) is not None
            or tuple(scale.shape) not in ((output_size,), (output_size, 1))
        ):
            return "needs channelwise FP8 [K, N] weight and [N] scales"
        if getattr(main_proj, "input_scale", None) is not None:
            return "static activation scale (split GEMV uses dynamic row scales)"
        return None
    if type(method) is UnquantizedLinearMethod:
        if (
            weight is None
            or weight.dtype != torch.bfloat16
            or tuple(weight.shape) != (output_size, input_size)
        ):
            return "needs unquantized BF16 [N, K] weight"
        return None
    return f"unsupported quant method {type(method).__name__}"


def prepare_model(model) -> int:
    """Slice ``stages[0].main_proj`` on ``DeepseekV4ForCausalLMDSpark`` (after
    weight postprocessing, on every rank) and build the gather op. Returns 1 if
    prepared, 0 otherwise."""
    import torch.distributed as dist

    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
    from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark

    if not isinstance(model, DeepseekV4ForCausalLMDSpark):
        return 0
    stages = getattr(model, "stages", None)
    if not stages or not hasattr(stages[0], "main_proj"):
        return 0
    main_proj = stages[0].main_proj
    reason = split_reason(main_proj)
    if reason is not None:
        logger.info("[dsv41] site=dspark_main_proj_tp8 used=False why=%s", reason)
        return 0

    rank = dist.get_rank()
    output_size = int(main_proj.output_size)
    cols = split_column_slice(output_size, rank, WORLD)
    device = main_proj.weight.device
    is_fp8 = type(main_proj.quant_method) is Fp8LinearMethod

    # Copy through host so the slice is an owned contiguous tensor rather than
    # a deferred view under DEFER_AND_FUSE.
    host_w = main_proj.weight.data.to("cpu", copy=True)
    if is_fp8:
        split_weight = host_w[:, cols].contiguous()
        host_s = main_proj.weight_scale.data.to(
            "cpu", torch.float32, copy=True
        ).reshape(-1)
        split_scale = host_s[cols].contiguous()
    else:
        split_weight = host_w[cols, :].contiguous()
        split_scale = None

    main_proj.__class__ = Tp8SplitMainProj
    main_proj.register_buffer(
        "split_weight", split_weight.to(device), persistent=False
    )
    if split_scale is not None:
        main_proj.register_buffer(
            "split_scale", split_scale.to(device), persistent=False
        )
    main_proj.split_width = output_size // WORLD
    main_proj.split_is_fp8 = is_fp8
    main_proj.split_world = WORLD
    main_proj._derived_weight_cache_error = (
        "Online weight updates are not supported with "
        "SGLANG_TPU_DSV41_DSPARK_MAIN_PROJ_TP8: the DSpark main_proj column "
        "slice would keep the old weights. Restart without it to update weights."
    )
    _gather_op(WORLD, output_size)
    logger.info(
        "[dsv41] site=dspark_main_proj_tp8 prepared=True rank=%d cols=%d/%d "
        "fp8=%s (+%.2f MB) max_rows=%d",
        rank,
        main_proj.split_width,
        output_size,
        is_fp8,
        split_weight.numel() * split_weight.element_size() / 1e6,
        MAX_SPLIT_ROWS,
    )
    return 1
