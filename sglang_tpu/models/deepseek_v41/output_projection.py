"""DeepSeek-V4.1 attention output projection, wo_a then wo_b, as one Pallas call.

``SGLANG_TPU_DSV41_FUSED_OPROJ=1`` routes the target model's ``MQALayer`` output
projection through ``sglang_tpu.kernels.dsv41_output_projection`` (see its header). The kernel keeps the wo_a result in VMEM and starts streaming
wo_b's weights while the last wo_a groups compute.

Numerics against the default path:
- wo_b is unchanged in substance: the default TPU FP8 linear already quantizes
  each input row to FP8 with an FP32 ``amax / 448`` scale against the
  per-channel FP8 weight (``apply_tpu_fp8_linear``).
- wo_a changes. The default runs a BF16 einsum against the dequantized
  checkpoint weight. The kernel quantizes each token's group row (8 heads x 512)
  to FP8 with a BF16 scale, against wo_a requantized per output channel from that
  BF16 weight (``quantize_wo_a``). ``reference_output_projection`` spells out the
  kernel's math in torch.

The BF16 wo_a weight is released after the requantization. Every token count
runs the kernel (``fused_any_tokens``: the vendored tiling, including the
``MAX_TILE < T < TWO_TILE_MIN`` counts the vendored code leaves to a two-kernel chain, e.g.
the 384-row bs64 verify). There is no per-call dequantization.

``SGLANG_TPU_DSV41_OPROJ_CHIP_SPLIT=1`` (with the fused kernel) runs forwards of
at most 64 rows per rank through ``kernels/dsv41_output_projection_pair.py``:
the two ranks on a chip each stream half of the weights for both cores' rows
and swap results by remote DMA, bit for bit the fused kernel's output. Rows pad
to a multiple of 16. The op holds a barrier between chip-mates, so every rank
calls it in the same order with equal shapes (attention DP pads every rank to
the same bucket, as the fused EP MoE also requires).

``SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ=1`` gives the DSpark draft's three stages
(``DSparkAttention``) the same kernel, independently of the target's env, and the
pair op when ``SGLANG_TPU_DSV41_OPROJ_CHIP_SPLIT`` builds it. The draft forward
carries the target's DP metadata (MAX_LEN, one padded count per rank), so it gates
the pair op on ``dp_rows_uniform`` as the target does.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch

from sglang_tpu._logging import get_logger

logger = get_logger(__name__)

HEADS = 64
HEAD_DIM = 512
GROUPS = 8
RANK = 1024
HIDDEN = 5120
FP8_MAX = 448.0

_OP: Optional[Callable] = None
_ENABLED_ATTR = "_dsv41_fused_oproj"
# Set on a prepared layer's attn_mqa: the backend leaves padded output rows
# unmasked and project_wo_a/_wo_b zero them on the [T, 5120] projection result
# (6.4x fewer bytes than the [T, 64, 512] attention output; rows project
# independently, so this is bitwise).
DEFER_ROW_MASK_ATTR = "_dsv41_defer_row_mask"
_LOGGED: set = set()


def _log_engagement(rows: int, used: bool, path: str) -> None:
    """Once per traced row count and path: whether the fused kernel engaged.

    Runs in Python while the direct tracer builds a bucket; skipped under Dynamo,
    where a logger call breaks a fullgraph capture.
    """
    is_dynamo_compiling = getattr(torch.compiler, "is_dynamo_compiling", None)
    if is_dynamo_compiling is not None and is_dynamo_compiling():
        return
    key = (rows, path)
    if key in _LOGGED:
        return
    _LOGGED.add(key)
    logger.info(
        "SGLANG_TPU_DSV41_FUSED_OPROJ engagement: site=MQALayer.o_proj rows=%d "
        "used=%s path=%s",
        rows,
        used,
        path,
    )


def is_enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_FUSED_OPROJ.get())


def draft_enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ.get())


def token_count_supported(tokens: int) -> bool:
    """Token counts routed to the kernel: every positive count.

    The vendored ``is_supported`` also excludes ``MAX_TILE < T < TWO_TILE_MIN``,
    only because a two-kernel chain is about as fast there. Our alternative
    there is a per-call FP8
    dequantization, so ``fused_any_tokens`` runs those counts as two tiles.
    """
    return tokens > 0


def _decode_vmem_headroom(*, count: int, tokens: int, rest: int) -> bool:
    """SGLANG_TPU_DSV41_DECODE_VMEM_SEAM, read at trace time. Logs once per
    tile that takes the decode VMEM limit."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.kernels import dsv41_output_projection as k

    if not tpu_envs.SGLANG_TPU_DSV41_DECODE_VMEM_SEAM.get():
        return False
    for n, rows in ((count, tokens), (int(rest > 0), rest)):
        limit = k.decode_vmem_limit(rows, n, True)
        key = ("decode_vmem_seam", rows)
        if n and limit == k.DECODE_VMEM_LIMIT_BYTES and key not in _LOGGED:
            _LOGGED.add(key)
            logger.info(
                "decode_vmem_seam oproj_vmem=%dMiB tokens=%d", limit >> 20, rows
            )
    return True


def _log_tile_384(rows: int, used: bool, tiles: int, tile: int) -> None:
    """Once per traced row count with SGLANG_TPU_DSV41_OPROJ_TILE_384 set: whether
    the 384-row tiling (output windows in y) engaged, and its tiles."""
    from sglang_tpu.envs import envs as tpu_envs

    key = ("oproj_tile_384", rows)
    if not tpu_envs.SGLANG_TPU_DSV41_OPROJ_TILE_384.get() or key in _LOGGED:
        return
    _LOGGED.add(key)
    logger.info(
        "[dsv41] site=oproj_tile_384 used=%s rows=%d tiles=%d tile=%d",
        used,
        rows,
        tiles,
        tile,
    )


def fused_any_tokens(x, wa, sa, wb, sb, valid=None):
    """``fused_output_projection`` for any token count: the vendored kernel's own
    tiling (``token_tiles`` + ``_call``) without its token-range exclusion.
    The weight/dtype contract is checked as in ``is_supported``. ``valid`` ([T]
    int32, SGLANG_TPU_DSV41_OPROJ_ROW_MASK_IN_KERNEL): rows with 0 come out as
    zeros, stored by the kernel's epilogue instead of a masked_fill pass."""
    from sglang_tpu.kernels import dsv41_output_projection as k

    if not (
        x.ndim == 3
        and x.shape[0] > 0
        and x.shape[1:] == (HEADS, HEAD_DIM)
        and wa.shape == (HEADS * HEAD_DIM // GROUPS, GROUPS * RANK)
        and sa.shape == (GROUPS * RANK,)
        and wb.shape == (GROUPS * RANK, HIDDEN)
        and sb.shape == (HIDDEN,)
        and str(x.dtype) == "bfloat16"
        and str(wa.dtype) == "float8_e4m3fn"
        and str(wb.dtype) == "float8_e4m3fn"
    ):
        raise ValueError("Fused output projection requires the DSv4.1 v7 contract")
    total = x.shape[0]
    sa = sa.reshape(1, wa.shape[1])
    if valid is not None:
        if valid.shape != (total,):
            raise ValueError(f"row validity {valid.shape} != ({total},)")
        valid = valid.astype("int32").reshape(total, 1)
    ob_in_y = k._tile_384(total)
    count, tokens, rest = k.token_tiles(total, tile_384=ob_in_y)
    _log_tile_384(total, ob_in_y, count + int(rest > 0), tokens or rest)
    headroom = _decode_vmem_headroom(count=count, tokens=tokens, rest=rest)
    out = None
    if count:
        out = k._call(
            x,
            wa,
            sa,
            wb,
            sb,
            None,
            tokens=tokens,
            count=count,
            start=None,
            headroom=headroom,
            valid=valid,
            ob_in_y=ob_in_y,
        )
    if rest:
        start = count * tokens
        out = k._call(
            x,
            wa,
            sa,
            wb,
            sb,
            out,
            tokens=rest,
            count=1,
            start=start,
            headroom=headroom,
            valid=valid,
            ob_in_y=ob_in_y,
        )
    return out[:total] if out.shape[0] != total else out


def register_op() -> Callable:
    """Build the torch op once; call before the model is traced."""
    global _OP
    if _OP is not None:
        return _OP

    import jax

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    def _op(x, wa, sa, wb, sb):
        return fused_any_tokens(x, wa, sa, wb, sb)

    # torch_tpu's signature check needs annotation objects; this module's
    # `from __future__ import annotations` would leave strings.
    _op.__annotations__ = {
        **{name: jax.Array for name in ("x", "wa", "sa", "wb", "sb")},
        "return": jax.Array,
    }

    op = cpu_export_jax_op("sglang_tpu_pallas::dsv41_fused_oproj", _op)

    def _fake(x, wa, sa, wb, sb):
        del wa, sa, sb
        return x.new_empty((x.shape[0], wb.shape[1]))

    op.register_fake(_fake)
    _OP = op
    return op


_MASKED_OP: Optional[Callable] = None


def row_mask_in_kernel_enabled() -> bool:
    """SGLANG_TPU_DSV41_OPROJ_ROW_MASK_IN_KERNEL: the fused
    kernel's epilogue zeroes the padded rows instead of a masked_fill pass over
    the [T, 5120] output."""
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_OPROJ_ROW_MASK_IN_KERNEL.get())


def t1_row_mask_guard() -> bool:
    """SGLANG_TPU_DSV41_OPROJ_T1_ROW_MASK_GUARD: a one-row projection keeps the
    unmasked op and the masked_fill instead of the in-kernel row mask."""
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_OPROJ_T1_ROW_MASK_GUARD.get())


def pair_row_mask_enabled() -> bool:
    """SGLANG_TPU_DSV41_OPROJ_PAIR_ROW_MASK (with OPROJ_ROW_MASK_IN_KERNEL): the
    chip-pair op also takes the in-kernel row mask (its masked variant)."""
    from sglang_tpu.envs import envs as tpu_envs

    return row_mask_in_kernel_enabled() and bool(
        tpu_envs.SGLANG_TPU_DSV41_OPROJ_PAIR_ROW_MASK.get()
    )


def register_masked_op() -> Callable:
    """The fused op with a [T] int32 row-validity input; build before tracing."""
    global _MASKED_OP
    if _MASKED_OP is not None:
        return _MASKED_OP

    import jax

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    def _op(x, wa, sa, wb, sb, valid):
        return fused_any_tokens(x, wa, sa, wb, sb, valid)

    _op.__annotations__ = {
        **{name: jax.Array for name in ("x", "wa", "sa", "wb", "sb", "valid")},
        "return": jax.Array,
    }
    op = cpu_export_jax_op("sglang_tpu_pallas::dsv41_fused_oproj_masked", _op)

    def _fake(x, wa, sa, wb, sb, valid):
        del wa, sa, sb, valid
        return x.new_empty((x.shape[0], wb.shape[1]))

    op.register_fake(_fake)
    _MASKED_OP = op
    return op


# --------------------------------------------------------------------------- #
# Chip-pair split (SGLANG_TPU_DSV41_OPROJ_CHIP_SPLIT).
# --------------------------------------------------------------------------- #
# Single character: torch_tpu's local-shape helper iterates a spec entry.
PAIR_AXIS = "d"
# The pair kernel's row contract: a multiple of 16. The split runs up to 64 rows
# per core by default; SGLANG_TPU_DSV41_OPROJ_PAIR_MAX_ROWS raises the cap up to
# the kernel's (c256 decode runs T96).
PAIR_ROW_STEP = 16
PAIR_MAX_ROWS = 64
_PAIR_OP: Optional[Callable] = None
_PAIR_MASKED_OP: Optional[Callable] = None


def pair_enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_OPROJ_CHIP_SPLIT.get())


def pair_max_rows() -> int:
    """The most rows per rank the pair split runs at: PAIR_MAX_ROWS, or
    SGLANG_TPU_DSV41_OPROJ_PAIR_MAX_ROWS (a multiple of 16, at most the kernel's
    cap)."""
    from sglang_tpu.envs import envs as tpu_envs

    rows = tpu_envs.SGLANG_TPU_DSV41_OPROJ_PAIR_MAX_ROWS.get()
    if rows is None:
        return PAIR_MAX_ROWS
    from sglang_tpu.kernels.dsv41_output_projection_pair import (
        PAIR_MAX_ROWS as KERNEL_MAX_ROWS,
    )

    rows = int(rows)
    if rows % PAIR_ROW_STEP or not PAIR_ROW_STEP <= rows <= KERNEL_MAX_ROWS:
        raise ValueError(
            f"SGLANG_TPU_DSV41_OPROJ_PAIR_MAX_ROWS={rows}: needs a multiple of "
            f"{PAIR_ROW_STEP} in [{PAIR_ROW_STEP}, {KERNEL_MAX_ROWS}]"
        )
    return rows


def pair_rows(tokens: int) -> Optional[int]:
    """Rows a forward of ``tokens`` rows per rank runs the pair kernel at (padded
    to a multiple of 16), or None when it keeps the fused kernel."""
    if tokens <= 0 or tokens > pair_max_rows():
        return None
    return -(-tokens // PAIR_ROW_STEP) * PAIR_ROW_STEP


def pair_ids_table(groups) -> tuple[tuple[int, int], ...]:
    """Per mesh position: (the chip-mate's mesh position, this rank's half), the
    pair kernel's ``ids``. ``groups`` are ``engram_columns.chip_groups``: the mesh
    positions on each chip, in core order."""
    table: dict[int, tuple[int, int]] = {}
    for group in groups:
        if len(group) != 2:
            raise ValueError(f"the paired output projection needs chip pairs: {groups}")
        for half, rank in enumerate(group):
            table[rank] = (group[1 - half], half)
    if sorted(table) != list(range(len(table))):
        raise ValueError(f"chip groups do not cover mesh positions 0..W-1: {groups}")
    return tuple(table[rank] for rank in range(len(table)))


def project_pair_local(
    x, wa, sa, wb, sb, ids, valid=None, inkernel_pad=False, wb_chunks=1
):
    """One rank's projection inside ``shard_map`` over ``PAIR_AXIS``: the pair
    kernel for rows ``pair_rows`` accepts (padded, then sliced back), else the
    fused kernel. Every rank runs the same row count (attention DP pads to the
    max), so both cores of a pair take the same branch. ``ids`` [2] i32 is this
    rank's (chip-mate rank, half): an input, not a lookup by ``axis_index``,
    whose partition-id the serving SPMD compile refuses ("partitionId
    instruction is not supported for SPMD partitioning")."""
    import jax.numpy as jnp

    from sglang_tpu.kernels import dsv41_output_projection_pair as kp

    tokens = x.shape[0]
    rows = pair_rows(tokens)
    if wb_chunks > 1:
        used = rows is not None and rows <= WB_CHUNKS_MAX_ROWS
        _log_wb_chunks(tokens, wb_chunks, used)
    if rows is None:
        if valid is None:
            return fused_any_tokens(x, wa, sa, wb, sb)
        return fused_any_tokens(x, wa, sa, wb, sb, valid)
    # SGLANG_TPU_DSV41_OPROJ_ROW_MASK_IN_KERNEL: the pair kernel's epilogue stores
    # +0 for rows with valid == 0; padding rows past ``tokens`` read 0.
    mask_kw = {}
    if valid is not None:
        mask_kw["valid"] = jnp.pad(valid.astype(jnp.int32), (0, rows - tokens))
    # SGLANG_TPU_DSV41_OPROJ_PAIR_WB_CHUNKS: chunked wo_b waits up to 48 rows.
    chunk_kw = (
        {"wb_chunks": wb_chunks} if wb_chunks > 1 and rows <= WB_CHUNKS_MAX_ROWS else {}
    )
    if inkernel_pad_applies(tokens, rows, inkernel_pad):
        # SGLANG_TPU_DSV41_OPROJ_PAIR_INKERNEL_PAD: the kernel copies the real
        # rows and zeroes its padding rows in VMEM (no XLA pad op; bitwise).
        out = kp.fused_output_projection_pair(
            x, wa, sa, wb, sb, ids, rows=rows, **chunk_kw, **mask_kw
        )
        return out[:tokens]
    if rows != tokens:
        x = jnp.pad(x, ((0, rows - tokens), (0, 0), (0, 0)))
    out = kp.fused_output_projection_pair(x, wa, sa, wb, sb, ids, **chunk_kw, **mask_kw)
    return out[:tokens] if rows != tokens else out


# Rows per rank up to which SGLANG_TPU_DSV41_OPROJ_PAIR_WB_CHUNKS applies; larger
# buckets keep one copy per window.
WB_CHUNKS_MAX_ROWS = 48


def _log_wb_chunks(tokens: int, chunks: int, used: bool) -> None:
    # Engagement, once per traced row count (SGLANG_TPU_DSV41_OPROJ_PAIR_WB_CHUNKS).
    key = ("oproj_pair_wb_chunks", tokens, used)
    if key in _LOGGED:
        return
    _LOGGED.add(key)
    logger.info(
        "[dsv41] site=oproj_pair_wb_chunks used=%s rows=%d chunks=%d",
        used,
        tokens,
        chunks,
    )


def pair_wb_chunks() -> int:
    """SGLANG_TPU_DSV41_OPROJ_PAIR_WB_CHUNKS, or 1 when unset."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.kernels.dsv41_output_projection_pair import PAIR_WB_CHUNK_CHOICES

    chunks = tpu_envs.SGLANG_TPU_DSV41_OPROJ_PAIR_WB_CHUNKS.get()
    if chunks is None:
        return 1
    if chunks not in PAIR_WB_CHUNK_CHOICES:
        raise ValueError(
            f"SGLANG_TPU_DSV41_OPROJ_PAIR_WB_CHUNKS={chunks}: needs one of "
            f"{PAIR_WB_CHUNK_CHOICES}"
        )
    return chunks


def inkernel_pad_applies(tokens: int, rows: Optional[int], enabled: bool) -> bool:
    """project_pair_local's gate for SGLANG_TPU_DSV41_OPROJ_PAIR_INKERNEL_PAD: the
    pair kernel runs (``rows`` from pair_rows) at a padded row count."""
    return bool(enabled) and rows is not None and rows != tokens


def pair_inkernel_pad_enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_OPROJ_PAIR_INKERNEL_PAD.get())


def make_pair_projection(
    mesh, inkernel_pad: bool = False, wb_chunks: int = 1, masked: bool = False
):
    """The SPMD projection over ``mesh`` (axis ``PAIR_AXIS``): x [W*T, 64, 512],
    wa [W*4096, 8192], sa [W*8192], wb [W*8192, 5120], sb [W*5120], ids [W*2]
    (``pair_ids_table`` rows), all sharded on axis 0 -> [W*T, 5120].
    ``inkernel_pad``: pad x's rows inside the pair kernel, not with an XLA pad."""
    import functools

    import jax
    from jax.sharding import PartitionSpec as P

    rows3, rows2, rows1 = (
        P(PAIR_AXIS, None, None),
        P(PAIR_AXIS, None),
        P(PAIR_AXIS),
    )

    # masked: one more input, valid [W*T] i32 (OPROJ_ROW_MASK_IN_KERNEL).
    specs = (rows3, rows2, rows1, rows2, rows1, rows1) + ((rows1,) if masked else ())
    local = functools.partial(
        project_pair_local,
        inkernel_pad=inkernel_pad,
        **({"wb_chunks": wb_chunks} if wb_chunks > 1 else {}),
    )

    def project(*args):
        return jax.shard_map(
            local, mesh=mesh, in_specs=specs, out_specs=rows2, check_vma=False
        )(*args)

    return project, specs, rows2


def register_pair_op(world: int, groups) -> Callable:
    """Build the SPMD torch op once at load, on every rank (it builds the mesh);
    with OPROJ_PAIR_ROW_MASK also its masked variant."""
    global _PAIR_OP, _PAIR_MASKED_OP
    if _PAIR_OP is None:
        _PAIR_OP = _build_pair_op(world, groups, masked=False)
    if _PAIR_MASKED_OP is None and pair_row_mask_enabled():
        _PAIR_MASKED_OP = _build_pair_op(world, groups, masked=True)
    return _PAIR_OP


def _build_pair_op(world: int, groups, *, masked: bool) -> Callable:
    import jax
    from torch_tpu._internal.pallas import get_pallas_mesh

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    # get_pallas_mesh is rank-aligned: mesh position i is distributed rank i, and
    # a Mosaic DeviceIdType.MESH id names a rank, whatever physical device the
    # runtime maps it to (rank -> device [0, 1, 4, 5, 6, 7, 2, 3] on a 2x2x1
    # host; the fused-RS reduce-scatter and the one-shot all-to-all address peers
    # the same way). So the ids hold ranks, and the chip groups come from the
    # runtime's rank -> (chip, core) map.
    mesh = get_pallas_mesh((PAIR_AXIS,), (world,))
    from sglang_tpu.models.deepseek_v41.fused_ep_mesh_check import check_pallas_mesh

    check_pallas_mesh(
        mesh, site="oproj_pair", whole_chips=True
    )  # SGLANG_TPU_DSV41_FUSED_EP_MESH_CHECK
    inkernel_pad = pair_inkernel_pad_enabled()
    wb_chunks = pair_wb_chunks()
    project, in_specs, out_spec = make_pair_projection(
        mesh, inkernel_pad, wb_chunks, masked=masked
    )
    names = ("x", "wa", "sa", "wb", "sb", "ids") + (("valid",) if masked else ())
    if masked:

        def _op(x, wa, sa, wb, sb, ids, valid):
            return project(x, wa, sa, wb, sb, ids, valid)

    else:

        def _op(x, wa, sa, wb, sb, ids):
            return project(x, wa, sa, wb, sb, ids)

    _op.__annotations__ = {**{name: jax.Array for name in names}, "return": jax.Array}
    op = cpu_export_jax_op(
        f"sglang_tpu_pallas::dsv41_fused_oproj_pair_w{world}"
        + ("_inpad" if inkernel_pad else "")
        + (f"_wbc{wb_chunks}" if wb_chunks > 1 else "")
        + ("_masked" if masked else ""),
        _op,
        mesh=mesh,
        input_partition_specs=in_specs,
        output_partition_specs=(out_spec,),
    )

    def _fake(x, wa, sa, wb, sb, ids, *valid):
        del wa, sa, sb, ids, valid
        return x.new_empty((x.shape[0], wb.shape[1]))

    op.register_fake(_fake)
    if masked:
        return op
    logger.info(
        "SGLANG_TPU_DSV41_OPROJ_CHIP_SPLIT: output projection split over chip "
        "pairs %s for forwards of <= %d rows per rank (wo_b chunks %d at <= %d)",
        groups,
        pair_max_rows(),
        wb_chunks,
        WB_CHUNKS_MAX_ROWS,
    )
    return op


def register_pair_op_cached() -> Callable:
    """The pair op built at load (a layer holds pair ids only after that)."""
    if _PAIR_OP is None:
        raise RuntimeError("the paired output projection op was not built")
    return _PAIR_OP


def register_pair_masked_op_cached() -> Callable:
    """The masked pair op (OPROJ_PAIR_ROW_MASK), built at load."""
    if _PAIR_MASKED_OP is None:
        raise RuntimeError("the masked paired output projection op was not built")
    return _PAIR_MASKED_OP


def pair_split_reason(parallel, world: int) -> Optional[str]:
    """Why the pair split cannot run, or None."""
    if parallel.attn_dp_size != world or world < 2 or parallel.attn_tp_size != 1:
        return (
            "it needs attention DP over the whole world at attention TP 1, got "
            f"attn_dp_size {parallel.attn_dp_size} attn_tp_size "
            f"{parallel.attn_tp_size} world {world}"
        )
    if parallel.pp_size != 1:
        return f"pipeline parallel {parallel.pp_size}"
    return None


# Non-persistent buffer on every prepared layer: this rank's pair ids. One
# tensor shared by all layers, so the direct tracer lifts it as one input.
PAIR_IDS_ATTR = "dsv41_oproj_pair_ids"


def _prepare_pair(device=None) -> Optional[torch.Tensor]:
    """Build the pair op when the env asks and the deployment allows it; returns
    this rank's ids [2] i32 (chip-mate rank, half), or None."""
    if not pair_enabled():
        return None
    import torch.distributed as dist

    from sglang.srt.runtime_context import get_parallel
    from sglang_tpu.models.deepseek_v41.engram_columns import (
        _rank_locations,
        chip_groups,
    )

    world = dist.get_world_size()
    reason = pair_split_reason(get_parallel(), world)
    groups = None
    if reason is None:
        try:
            groups = chip_groups(_rank_locations(world))
            pair_ids_table(groups)
        except ValueError as error:
            reason = f"no chip pairs: {error}"
    if reason is not None:
        logger.info("SGLANG_TPU_DSV41_OPROJ_CHIP_SPLIT off: %s", reason)
        return None
    register_pair_op(world, groups)
    row = pair_ids_table(groups)[dist.get_rank()]
    return torch.tensor(row, dtype=torch.int32).to(device)


def dp_rows_uniform(forward_batch) -> bool:
    """Whether every rank runs the same row count in this forward, from
    rank-global batch info only (MAX_LEN padding, equal padded per-rank counts),
    so every rank reaches the same answer. Gate a chip-pair op on this as well as
    on the row count: a local-only decision can send the two cores of a chip down
    different branches, and the one at the barrier hangs."""
    mode = getattr(forward_batch, "dp_padding_mode", None)
    counts = getattr(forward_batch, "global_num_tokens_cpu", None)
    if mode is None or not mode.is_max_len() or not counts or len(counts) < 2:
        return False
    return len({int(count) for count in counts}) == 1


def pair_allowed(uniform: bool) -> bool:
    """A chip-pair op may run: rows uniform across ranks (``dp_rows_uniform``)
    and the forward is being compiled (direct_compile sets torch.compiler's
    compiling flag while it traces). Compiled forwards share one row bucket on
    every rank, decoder-replay tails included; an eager forward can run a
    rank-local row count (an uncompiled decoder-replay tail keeps each rank's
    own tail length, under a forward_batch whose counts still read uniform), so
    eager forwards always take the per-rank op."""
    return uniform and torch.compiler.is_compiling()


def _log_pair_engagement(rows: int, used: bool, padded: int) -> None:
    is_dynamo_compiling = getattr(torch.compiler, "is_dynamo_compiling", None)
    if is_dynamo_compiling is not None and is_dynamo_compiling():
        return
    key = ("oproj_pair", rows)
    if key in _LOGGED:
        return
    _LOGGED.add(key)
    logger.info("[dsv41] site=oproj_pair used=%s rows=%d padded=%d", used, rows, padded)


# --------------------------------------------------------------------------- #
# Weights.
# --------------------------------------------------------------------------- #
def quantize_wo_a(weight: torch.Tensor, groups: int = GROUPS):
    """BF16 wo_a ``[G * R, D]`` (core's grouped layout, viewed ``[G, R, D]``) to
    the kernel's FP8 ``[D, G * R]`` with an FP32 per-output-channel scale ``[G * R]``.

    Column ``g * R + r`` of the result is group ``g``'s output channel ``r``, so
    group ``g``'s columns are the contiguous slice the kernel reads for it.
    """
    gr, d = weight.shape
    w = weight.view(groups, gr // groups, d).permute(2, 0, 1).reshape(d, gr)
    w = w.float()
    scale = torch.clamp(w.abs().amax(dim=0) / FP8_MAX, min=1e-12)
    # The permute+reshape is a transposed view, and the elementwise ops keep its
    # strides: materialize [D, G * R] row-major for the kernel.
    wa = torch.clamp(w / scale, -FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).contiguous()
    return wa, scale.contiguous()


def dequantize_wo_a(wa: torch.Tensor, sa: torch.Tensor, groups: int = GROUPS):
    """Inverse layout of ``quantize_wo_a``: BF16 ``[G, R, D]`` for the einsum."""
    d, gr = wa.shape
    w = (wa.float() * sa.reshape(1, -1)).to(torch.bfloat16)
    return w.reshape(d, groups, gr // groups).permute(1, 2, 0)


def reference_output_projection(
    x: torch.Tensor,
    wa: torch.Tensor,
    sa: torch.Tensor,
    wb: torch.Tensor,
    sb: torch.Tensor,
) -> torch.Tensor:
    """The fused kernel's arithmetic in torch (CPU tests).

    wo_a: per token and group, the 8 x 512 row quantizes to FP8 with a BF16
    inverse scale ``448 / max(amax, 1e-30)``; the FP32 product divides by that
    inverse, takes the channel scale and rounds to BF16. wo_b: each BF16 row of
    8192 quantizes with the FP32 scale ``amax / 448`` (1 for an all-zero row),
    clipped to +-448; the FP32 product takes the row and channel scales.
    """
    t, heads, head_dim = x.shape
    groups = heads // (wa.shape[0] // head_dim)
    width = wa.shape[1] // groups
    xg = x.reshape(t, groups, -1)
    ys = []
    for g in range(groups):
        v = xg[:, g]
        amax = v.abs().amax(dim=1, keepdim=True)
        inv = (FP8_MAX / torch.clamp(amax, min=1e-30)).to(torch.bfloat16)
        q = (v * inv).to(torch.float8_e4m3fn)
        part = q.float() @ wa[:, g * width : (g + 1) * width].float()
        part = part * (1.0 / inv.float())
        ys.append(
            (part * sa[g * width : (g + 1) * width].reshape(1, -1)).to(torch.bfloat16)
        )
    y = torch.cat(ys, dim=1)
    s = y.float().abs().amax(dim=1, keepdim=True) * (1.0 / FP8_MAX)
    xs = torch.where(s == 0, torch.ones_like(s), s)
    qb = torch.clamp(y.float() / xs, -FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    z = qb.float() @ wb.float()
    return ((z * xs) * sb.reshape(1, -1).float()).to(x.dtype)


# --------------------------------------------------------------------------- #
# Preparation (after the quant methods' weight processing).
# --------------------------------------------------------------------------- #
def _is_target_model(model: torch.nn.Module) -> bool:
    return type(model).__name__ == "DeepseekV4ForCausalLM"


def _is_mqa_layer(module: torch.nn.Module) -> bool:
    return type(module).__name__ == "MQALayer" and hasattr(module, "_project_wo_b")


def unmet_layer_requirements(attn: torch.nn.Module) -> list[str]:
    """Why ``attn`` cannot take the kernel; empty when it can."""
    unmet = []
    if not getattr(attn, "is_dsv41", False):
        unmet.append("not a V4.1 layer")
    if getattr(attn, "use_mega_attention", False):
        # _forward_mega computes wo_a itself and hands _project_wo_b a tensor.
        unmet.append("mega attention path")
    if getattr(attn, "attn_tp_size", None) != 1:
        unmet.append(f"attn_tp_size {getattr(attn, 'attn_tp_size', None)} != 1")
    if (attn.n_local_heads, attn.n_local_groups, attn.o_lora_rank) != (
        HEADS,
        GROUPS,
        RANK,
    ):
        unmet.append(
            "heads/groups/rank "
            f"{(attn.n_local_heads, attn.n_local_groups, attn.o_lora_rank)} != "
            f"{(HEADS, GROUPS, RANK)}"
        )
    wo_a = getattr(getattr(attn, "wo_a", None), "weight", None)
    if (
        wo_a is None
        or wo_a.dtype != torch.bfloat16
        or tuple(wo_a.shape)
        != (
            GROUPS * RANK,
            HEADS * HEAD_DIM // GROUPS,
        )
    ):
        unmet.append(
            "wo_a must be BF16 [8192, 4096], got "
            f"{None if wo_a is None else (wo_a.dtype, tuple(wo_a.shape))}"
        )
    wo_b = getattr(attn, "wo_b", None)
    wb = getattr(wo_b, "weight", None)
    sb = getattr(wo_b, "weight_scale", None)
    if (
        wb is None
        or wb.dtype != torch.float8_e4m3fn
        or tuple(wb.shape)
        != (
            GROUPS * RANK,
            HIDDEN,
        )
    ):
        unmet.append(
            "wo_b must be FP8 [K=8192, N=5120], got "
            f"{None if wb is None else (wb.dtype, tuple(wb.shape))}"
        )
    if sb is None or sb.dtype != torch.float32 or sb.numel() != HIDDEN:
        unmet.append(
            "wo_b scale must be FP32 per channel [5120], got "
            f"{None if sb is None else (sb.dtype, tuple(sb.shape))}"
        )
    if getattr(wo_b, "bias", None) is not None:
        unmet.append("wo_b has a bias")
    return unmet


def _release(param: torch.nn.Parameter) -> None:
    """Point ``param`` at an empty tensor and free its old device buffer."""
    old = param.data
    param.data = torch.empty(0, dtype=old.dtype, device=old.device)
    storage = old.untyped_storage()
    if storage.data_ptr() != param.data.untyped_storage().data_ptr():
        try:
            storage.resize_(0)
        except RuntimeError:
            pass
    del old


def prepare_layer(
    attn: torch.nn.Module,
    *,
    env: str = "SGLANG_TPU_DSV41_FUSED_OPROJ",
    defer_row_mask: bool = True,
) -> None:
    """Requantize ``attn``'s wo_a for the kernel and release the BF16 copy."""
    wa, sa = quantize_wo_a(attn.wo_a.weight.data)
    attn.dsv41_oproj_wa = torch.nn.Parameter(wa, requires_grad=False)
    attn.dsv41_oproj_sa = torch.nn.Parameter(sa.contiguous(), requires_grad=False)
    # A plain [N] buffer built from a host copy of wo_b's [N, 1] scale, with nothing
    # derived on device. A view argument to a compiled program is materialized per call,
    # and under DEFER_AND_FUSE a device-side reshape + clone stays a deferred
    # as_strided over the [N, 1] scale that re-runs as its own eager program before
    # every verify.
    scale = attn.wo_b.weight_scale.data
    host = scale.to("cpu", torch.float32, copy=True).reshape(-1)
    attn.dsv41_oproj_sb = torch.nn.Parameter(host.to(scale.device), requires_grad=False)
    _release(attn.wo_a.weight)
    # The FP8 wo_a and the copied wo_b scale are derived at load; an in-place
    # weight update would not refresh them (and a released wo_a cannot take one).
    attn._derived_weight_cache_error = (
        f"Online weight updates are not supported with {env}=1: "
        "the fused output projection keeps load-time FP8 copies of wo_a and the wo_b "
        "scale. Restart without it to update weights."
    )
    setattr(attn, _ENABLED_ATTR, True)
    if defer_row_mask and hasattr(attn, "attn_mqa"):
        setattr(attn.attn_mqa, DEFER_ROW_MASK_ATTR, True)


def _deferred_valid(attn, o, forward_batch) -> Optional[torch.Tensor]:
    """Row validity [T] when the backend left this layer's padded rows unmasked.

    Idle and empty forwards never reach the backend's masking (it returns zeros
    or nothing), so there is nothing deferred and no metadata to read."""
    mqa = getattr(attn, "attn_mqa", None)
    if not getattr(mqa, DEFER_ROW_MASK_ATTR, False):
        return None
    if o is None or o.shape[0] == 0 or forward_batch.forward_mode.is_idle():
        return None
    from sglang.srt.model_executor.forward_context import get_attn_backend

    return get_attn_backend().get_or_create_metadata(forward_batch).valid


def _on_kernel_tpu(env: str) -> bool:
    """The vendored kernel's contract (and its tiling/VMEM budget) is v7's."""
    from sglang_tpu.attention.pallas import util as pallas_util

    version = pallas_util.get_tpu_version()
    if version != 7:
        logger.info(
            "%s: TPU v%s is not the kernel's v7; keeping the default output "
            "projection.",
            env,
            version,
        )
    return version == 7


def prepare_model(model: torch.nn.Module) -> int:
    """Prepare every eligible layer of the target model, or the DSpark draft's
    stages; returns the count."""
    if _is_draft_model(model):
        return prepare_draft_model(model) if draft_enabled() else 0
    if not is_enabled() or not _is_target_model(model):
        return 0
    if not _on_kernel_tpu("SGLANG_TPU_DSV41_FUSED_OPROJ"):
        return 0
    layers = [m for m in model.modules() if _is_mqa_layer(m)]
    prepared, skipped, ready = 0, {}, []
    for attn in layers:
        unmet = unmet_layer_requirements(attn)
        if unmet:
            skipped[attn.layer_id] = unmet
            continue
        prepare_layer(attn)
        ready.append(attn)
        prepared += 1
    if prepared:
        register_op()
        if row_mask_in_kernel_enabled():
            register_masked_op()
        ids = _prepare_pair(ready[0].dsv41_oproj_wa.device)
        if ids is not None:
            for attn in ready:
                attn.register_buffer(PAIR_IDS_ATTR, ids, persistent=False)
    logger.info(
        "SGLANG_TPU_DSV41_FUSED_OPROJ: %d of %d attention layers use the fused "
        "wo_a+wo_b kernel.",
        prepared,
        len(layers),
    )
    if skipped:
        first = next(iter(skipped.items()))
        logger.info(
            "SGLANG_TPU_DSV41_FUSED_OPROJ: %d layers keep the default path, "
            "e.g. layer %s: %s",
            len(skipped),
            first[0],
            "; ".join(first[1]),
        )
    return prepared


def _is_draft_model(model: torch.nn.Module) -> bool:
    return type(model).__name__ == "DeepseekV4ForCausalLMDSpark"


def _is_draft_attention(module: torch.nn.Module) -> bool:
    return type(module).__name__ == "DSparkAttention"


def prepare_draft_model(model: torch.nn.Module) -> int:
    """SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ: prepare every draft stage or none.

    The target's layer filter and min-tokens gate do not apply; the pair op
    follows the target's gating (``_prepare_pair``)."""
    env = "SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ"
    if not _on_kernel_tpu(env):
        return 0
    layers = [m for m in model.modules() if _is_draft_attention(m)]
    unmet = {attn.layer_id: unmet_layer_requirements(attn) for attn in layers}
    unmet = {layer_id: why for layer_id, why in unmet.items() if why}
    if not layers or unmet:
        logger.warning(
            "%s: the draft keeps the default output projection (%s)",
            env,
            "no DSparkAttention stage" if not layers else unmet,
        )
        return 0
    for attn in layers:
        prepare_layer(attn, env=env, defer_row_mask=False)
    register_op()
    ids = _prepare_pair(layers[0].dsv41_oproj_wa.device)
    if ids is not None:
        for attn in layers:
            attn.register_buffer(PAIR_IDS_ATTR, ids, persistent=False)
    logger.info(
        "%s: %d draft stages use the fused wo_a+wo_b kernel%s.",
        env,
        len(layers),
        "" if ids is None else f", the chip pair at <= {pair_max_rows()} rows",
    )
    return len(layers)


# --------------------------------------------------------------------------- #
# Forward.
# --------------------------------------------------------------------------- #
class PreWoA:
    """The inverse-RoPE'd attention output ``[T, 64, 512]`` that
    ``MQALayer._project_wo_a`` hands to ``_project_wo_b`` for a prepared layer."""

    __slots__ = ("o", "valid", "uniform")

    def __init__(
        self,
        o: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
        uniform: bool = False,
    ) -> None:
        self.o = o
        # [T] row validity whose padded rows project_wo_b zeroes (ROW_MASK).
        self.valid = valid
        # dp_rows_uniform of the forward: the pair op may run.
        self.uniform = uniform


def project_wo_a(
    original, attn, o, *, positions, forward_batch, inv_rope, wo_a_quant_freqs
):
    """AROUND MQALayer._project_wo_a: for a prepared layer, apply the inverse RoPE
    as the default TPU path does and defer wo_a to ``project_wo_b``."""
    valid = _deferred_valid(attn, o, forward_batch)
    if not getattr(attn, _ENABLED_ATTR, False):
        if valid is not None:
            # The default path gets the attention output exactly as before.
            o = o.masked_fill(~valid[:, None, None], 0)
        return original(
            attn,
            o,
            positions=positions,
            forward_batch=forward_batch,
            inv_rope=inv_rope,
            wo_a_quant_freqs=wo_a_quant_freqs,
        )
    if inv_rope is not None or wo_a_quant_freqs is not None:
        raise RuntimeError(
            "SGLANG_TPU_DSV41_FUSED_OPROJ: unexpected inv_rope / wo_a_quant_freqs "
            "for a prepared layer (HIP-only arguments)"
        )
    from sglang.srt.model_executor.forward_context import get_attn_backend

    backend = get_attn_backend()
    if not hasattr(backend, "apply_mqa_inv_rope"):
        raise RuntimeError(
            "SGLANG_TPU_DSV41_FUSED_OPROJ needs an attention backend with "
            f"apply_mqa_inv_rope; got {type(backend).__name__}"
        )
    return PreWoA(
        backend.apply_mqa_inv_rope(attn, o, positions),
        valid,
        dp_rows_uniform(forward_batch),
    )


def project_wo_b(original, attn, o, defer_all_reduce: bool = False):
    """AROUND MQALayer._project_wo_b: run wo_a + wo_b for a ``PreWoA``."""
    if not isinstance(o, PreWoA):
        return original(attn, o, defer_all_reduce)
    x = o.o
    tokens = x.shape[0]
    if tokens == 0:
        return x.new_zeros((0, HIDDEN))
    if x.dtype != torch.bfloat16:
        # The kernel's contract is BF16 activations (the attention output already is).
        _log_engagement(int(tokens), True, "kernel_cast_bf16")
        x = x.to(torch.bfloat16)
    else:
        _log_engagement(
            int(tokens), True, "kernel" if o.valid is None else "kernel_row_mask"
        )
    args = (
        x.contiguous(),
        attn.dsv41_oproj_wa,
        attn.dsv41_oproj_sa,
        attn.wo_b.weight,
        attn.dsv41_oproj_sb,
    )
    ids = getattr(attn, PAIR_IDS_ATTR, None)
    # Gate on rank-global info as well (o.uniform), so both chip-mates always
    # take the same branch.
    rows = (
        pair_rows(int(tokens)) if ids is not None and pair_allowed(o.uniform) else None
    )
    if ids is not None:
        _log_pair_engagement(int(tokens), rows is not None, rows or 0)
    if rows is not None:
        if o.valid is not None and pair_row_mask_enabled():
            # The pair kernel's epilogue stores +0 for the padded rows (each
            # core sends its validity with its rows): same bits as the masked_fill.
            _log_once(
                ("oproj_pair_row_mask_in_kernel", int(tokens)),
                "[dsv41] site=oproj_pair_row_mask_in_kernel used=True rows=%d",
                int(tokens),
            )
            return register_pair_masked_op_cached()(*args, ids, o.valid.to(torch.int32))
        out = register_pair_op_cached()(*args, ids)
    elif (
        o.valid is not None
        and row_mask_in_kernel_enabled()
        and (int(tokens) > 1 or not t1_row_mask_guard())
    ):
        # The kernel's epilogue stores +0 for the padded rows: the same bits as
        # the masked_fill below, without its read + write of [T, 5120].
        _log_once(
            ("oproj_row_mask_in_kernel", int(tokens)),
            "[dsv41] site=oproj_row_mask_in_kernel used=True rows=%d",
            int(tokens),
        )
        return register_masked_op()(*args, o.valid.to(torch.int32))
    else:
        out = register_op()(*args)
    if o.valid is not None:
        # Rows project independently and a zero row projects to zero, so this
        # equals masking the attention output first, at 5120 instead of 32768
        # values per row.
        out = out.masked_fill(~o.valid[:, None], 0)
    return out


def is_prepared(attn: torch.nn.Module) -> bool:
    return getattr(attn, _ENABLED_ATTR, False)


def _log_once(key, msg: str, *args) -> None:
    """Once per key, at trace time; skipped under Dynamo (a logger call breaks a
    fullgraph capture)."""
    is_dynamo_compiling = getattr(torch.compiler, "is_dynamo_compiling", None)
    if is_dynamo_compiling is not None and is_dynamo_compiling():
        return
    if key in _LOGGED:
        return
    _LOGGED.add(key)
    logger.info(msg, *args)


def project_draft(attn, o: torch.Tensor, forward_batch) -> torch.Tensor:
    """wo_a + wo_b of a prepared DSpark draft stage. ``o`` [T, 64, 512] is the
    CSA2 attention output, which is already inverse-rotated."""
    tokens = int(o.shape[0])
    if tokens == 0:
        return o.new_zeros((0, HIDDEN))
    _log_once("draft_fused_oproj", "[dsv41] site=draft_fused_oproj used=True")
    args = (
        o.to(torch.bfloat16).contiguous(),
        attn.dsv41_oproj_wa,
        attn.dsv41_oproj_sa,
        attn.wo_b.weight,
        attn.dsv41_oproj_sb,
    )
    ids = getattr(attn, PAIR_IDS_ATTR, None)
    # Rank-global gate, as the target's: both chip-mates take the same branch.
    rows = (
        pair_rows(tokens)
        if ids is not None and dp_rows_uniform(forward_batch)
        else None
    )
    if ids is not None:
        _log_once(
            ("oproj_pair_draft", tokens, rows is not None),
            "[dsv41] site=oproj_pair path=draft used=%s rows=%d",
            rows is not None,
            tokens,
        )
    if rows is not None:
        return register_pair_op_cached()(*args, ids)
    return register_op()(*args)
