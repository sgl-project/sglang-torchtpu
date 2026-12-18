# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 LM head split over the vocab across the attention-DP ranks.

Under attention DP at attention TP 1 every rank holds the whole head [V, D]
(1.32 GB in BF16 for V4.1-Flash) and reads all of it at every target verify and
every DSpark draft call, only to score its own few rows. Split, rank i holds the
vocab rows [i*V/W, (i+1)*V/W):

1. every rank's rows are gathered on every rank ([W*T, D]);
2. each rank scores them against its vocab slice ([W*T, V/W]);
3. an all-to-all returns each rank its own T rows over every slice, laid side
   by side into [T, V].

Each logit is the same dot product over D, accumulated in FP32 and rounded once
to BF16: bit-equal on CPU, but the smaller TPU matmul may reorder the FP32
reduction, so a value near a BF16 rounding boundary can move by one ulp
(vllm-torchtpu measured 493 of 5,171,200 logits). The collectives pair across
ranks: every rank must call the head with the same row count, which the DP
lockstep buckets (and the idle-rank mirror of a decode step) guarantee for the
compiled target and draft forwards. An eager head call on one rank would hang:
the prompt-logprob gather after a compiled prefill (compiled_forward_shim) is
one, so serving prompt logprobs needs the whole head (the TPU spec workers
reject logprobs outright).

TP8 layout (sglang_tpu.attn_tp_runtime.dsv41_tp8_layout_enabled, tp 8 without
DP attention): the server runs without --enable-dp-lm-head, so core loads the
head 8-way over the full TP group, rank r holding vocab rows [r*V/W, (r+1)*V/W)
exactly as the split above (no ownership remap). Every rank holds the same rows,
and the head scores rank 0's rows only and returns their logits to all 8 ranks:
rank 0 decides the logits inside the head's compiled op (an in-graph
broadcast), so greedy and same-seed sampling commit the same tokens on every
rank, at the same head bytes and FLOPs per rank. With
SGLANG_TPU_DSV41_HEAD_TOP1_LOCAL_ROWS the top-1 head skips that row exchange and
trusts the replication instead (the L2 MK reduces in one chunk order on every rank).

Ported from vllm-torchtpu models/vllm/deepseek_v41/common/vocab_parallel_head.py.
"""

import functools
import logging
from collections.abc import Callable

import torch

from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead

logger = logging.getLogger(__name__)

_AXIS = "model"


class VocabParallelLMHead(ParallelLMHead):
    """A ParallelLMHead whose ``weight`` holds only this rank's vocab slice.

    The class of the target's head is swapped in place (shard_lm_head), so every
    other attribute (org_vocab_size, tp_size 1, quant_method) still describes
    the whole vocab the logits cover.
    """

    # None once VOCAB_PARALLEL_FP8_DROP_BF16 dropped the BF16 slice.
    head_op: "Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None"
    full_vocab: int


def make_head(mesh, world: int, vocab: int, tp: int = 1):
    """The SPMD head over ``mesh``: (rows [W*T, D] bf16, weight [V, D] bf16),
    both sharded on axis 0, -> logits [W*T, V] bf16 sharded on axis 0.

    ``tp`` > 1: mesh ranks ``g*tp .. g*tp + tp-1`` are one attention-TP group
    holding the same rows; only the group's first rank's rows are scored, and
    every rank of the group gets that group's logits."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    assert vocab % world == 0, f"vocab {vocab} is not divisible by {world} ranks"
    assert tp >= 1 and world % tp == 0, f"attention TP {tp} does not divide {world}"
    shard = vocab // world
    groups = world // tp

    def local(x, w):
        rows, width = x.shape
        # The gather of every rank's rows as an all-to-all of W copies: XLA's
        # all-gather returned wrong logits in a batched-prefill graph
        # (SGLANG_TPU_LOGITS_GATHER_ALLREDUCE), and its SparseCore offload was
        # unsafe on multi-rank decode in vllm-torchtpu; the all-to-all is neither.
        copies = jnp.broadcast_to(x[None], (world, rows, width))
        every = jax.lax.all_to_all(
            copies.reshape(world * rows, width), _AXIS, 0, 0, tiled=True
        )
        if tp > 1:
            # One row set per group: its TP rank 0's (a static slice, no rank).
            every = every.reshape(world, rows, width)[::tp].reshape(
                groups * rows, width
            )
        part = jax.lax.dot_general(
            every,
            w,
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)
        part = part.reshape(groups, rows, shard)
        if tp > 1:
            # Each group's block to every TP slot of the group, in rank order.
            part = jnp.repeat(part, tp, axis=0)
        # [owner rank, T, V/W] -> [vocab slice, T, V/W] -> [T, V].
        mine = jax.lax.all_to_all(part, _AXIS, 0, 0, tiled=True)
        return jnp.transpose(mine, (1, 0, 2)).reshape(rows, vocab)

    def head(x, w):
        return jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(P(_AXIS, None), P(_AXIS, None)),
            out_specs=P(_AXIS, None),
            check_vma=False,
        )(x, w)

    return head


_FP8_MAX = 448.0


def _quantize_rows_fp8(x):
    """Per-row FP8 e4m3 with an FP32 scale: x ~= values * scale[:, None]."""
    import jax.numpy as jnp

    values = x.astype(jnp.float32)
    scale = jnp.maximum(jnp.max(jnp.abs(values), axis=-1) / _FP8_MAX, 1e-12)
    return (values / scale[:, None]).astype(jnp.float8_e4m3fn), scale


_HEAD_3D_LOGGED: set = set()


def _head_3d_dot() -> bool:
    """SGLANG_TPU_DSV41_VOCAB_HEAD_3D_DOT, read at trace time."""
    from sglang_tpu.envs import envs as tpu_envs

    on = bool(tpu_envs.SGLANG_TPU_DSV41_VOCAB_HEAD_3D_DOT.get())
    if on and not _HEAD_3D_LOGGED:
        _HEAD_3D_LOGGED.add(True)
        logger.info("[dsv41] site=vocab_head_3d_dot used=True")
    return on


def _score_fp8_blocks(x, w, w_scale, *, world: int, tp: int, local_rows: bool = False):
    """``make_head_fp8``'s scoring inside the shard map: this rank's head rows
    [T, D] bf16 -> the BF16 logits of every rank's rows over this rank's vocab
    slice, [world, T, V/W] in destination-rank order (the block the head's last
    all-to-all sends to rank r is [r]).

    ``local_rows`` (tp == world only): score this rank's own rows, which equal
    rank 0's when every rank holds the same rows, instead of exchanging them."""
    import jax
    import jax.numpy as jnp

    rows, width = x.shape
    groups = world // tp
    x8, x_scale = _quantize_rows_fp8(x)
    if local_rows:
        assert tp == world, f"local head rows need one TP group over the world, tp {tp}"
        every, every_scale = x8, x_scale
    else:
        copies = jnp.broadcast_to(x8[None], (world, rows, width))
        every = jax.lax.all_to_all(
            copies.reshape(world * rows, width), _AXIS, 0, 0, tiled=True
        )
        scales = jnp.broadcast_to(x_scale[None], (world, rows)).reshape(-1)
        every_scale = jax.lax.all_to_all(scales, _AXIS, 0, 0, tiled=True)
    if tp > 1 and not local_rows:
        # One row set per group: its TP rank 0's (a static slice, no rank).
        every = every.reshape(world, rows, width)[::tp].reshape(groups * rows, width)
        every_scale = every_scale.reshape(world, rows)[::tp].reshape(-1)
    if _head_3d_dot():
        # One dot per row group straight into [groups, rows, V/W]: the 2-D dot's
        # vocab-major output needs a layout copy at the reshape; same contraction
        # and scale order (bitwise).
        part = jax.lax.dot_general(
            every.reshape(groups, rows, width),
            w,
            (((2,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        part = (
            part * every_scale.reshape(groups, rows, 1) * w_scale[None, None, :]
        ).astype(jnp.bfloat16)
    else:
        part = jax.lax.dot_general(
            every,
            w,
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        part = (part * every_scale[:, None] * w_scale[None, :]).astype(jnp.bfloat16)
        part = part.reshape(groups, rows, w.shape[0])
    if tp > 1:
        # Each group's block to every TP slot of the group, in rank order.
        part = jnp.repeat(part, tp, axis=0)
    return part


def make_head_fp8(mesh, world: int, vocab: int, tp: int = 1):
    """``make_head`` over an FP8 e4m3 vocab slice with one FP32 scale per vocab
    row (quantized at load): each rank quantizes its own head rows to FP8 with a
    per-row scale before the exchange, scores FP8 x FP8 into FP32 and applies
    both scales (SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8).
    (rows [W*T, D] bf16, weight [V, D] fp8, scale [V] f32) -> [W*T, V] bf16.

    ``tp`` > 1: as in ``make_head``, only each attention-TP group's first rank's
    rows (and their scales) are scored, and every rank of the group gets that
    group's logits."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    assert vocab % world == 0, f"vocab {vocab} is not divisible by {world} ranks"
    assert tp >= 1 and world % tp == 0, f"attention TP {tp} does not divide {world}"

    def local(x, w, w_scale):
        rows = x.shape[0]
        part = _score_fp8_blocks(x, w, w_scale, world=world, tp=tp)
        mine = jax.lax.all_to_all(part, _AXIS, 0, 0, tiled=True)
        return jnp.transpose(mine, (1, 0, 2)).reshape(rows, vocab)

    def head(x, w, w_scale):
        return jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(P(_AXIS, None), P(_AXIS, None), P(_AXIS)),
            out_specs=P(_AXIS, None),
            check_vma=False,
        )(x, w, w_scale)

    return head


# ``tp`` is required (no default), as for ``_build_head_op``.
@functools.cache
def _build_head_op_fp8(world: int, vocab: int, width: int, tp: int) -> Callable:
    """The torch op of ``make_head_fp8``; built at load time like ``_build_head_op``."""
    import jax
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal.pallas import get_pallas_mesh

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    mesh = get_pallas_mesh((_AXIS,), (world,))
    from sglang_tpu.models.deepseek_v41.fused_ep_mesh_check import check_pallas_mesh

    check_pallas_mesh(
        mesh, site="vocab_head_fp8", whole_chips=False
    )  # SGLANG_TPU_DSV41_FUSED_EP_MESH_CHECK
    head = make_head_fp8(mesh, world, vocab, tp)

    def _wrapped(x: jax.Array, w: jax.Array, w_scale: jax.Array) -> jax.Array:
        return head(x, w, w_scale)

    return cpu_export_jax_op(
        # Attention TP in the name (TP1 keeps its name, so its export is unchanged).
        f"sglang_tpu_pallas::dsv41_vocab_parallel_head_fp8_w{world}"
        f"{f'_t{tp}' if tp > 1 else ''}_v{vocab}_d{width}",
        _wrapped,
        mesh=mesh,
        input_partition_specs=(P(_AXIS, None), P(_AXIS, None), P(_AXIS)),
        output_partition_specs=(P(_AXIS, None),),
    )


def make_head_fp8_top1(
    mesh, world: int, vocab: int, tp: int = 1, local_rows: bool = False
):
    """``make_head_fp8`` reduced to each row's top-1 (verify_top1_wanted).

    The same BF16 logits (``_score_fp8_blocks``), but each rank keeps only the
    max of every block over its vocab slice and that max's first column, and the
    last all-to-all carries [T, 2] (value, column) pairs per rank instead of the
    [T, V/W] block. The merge takes the max over ranks, the lowest rank on ties:
    the lowest global id among the row's maxima, i.e. ``argmax`` over the [T, V]
    row ``make_head_fp8`` returns. The source rank of a pair is its position in
    the received array (rank r's slice starts at column r * V/W), so no rank id
    enters the program.
    (rows [W*T, D] bf16, weight [V, D] fp8, scale [V] f32) ->
    (values [W*T, 1] f32, ids [W*T, 1] int32).

    ``local_rows`` (tp == world, SGLANG_TPU_DSV41_HEAD_TOP1_LOCAL_ROWS): each rank
    scores its own rows (``_score_fp8_blocks``); equal to the exchange of rank 0's
    rows only while every rank holds the same rows."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    assert vocab % world == 0, f"vocab {vocab} is not divisible by {world} ranks"
    assert tp >= 1 and world % tp == 0, f"attention TP {tp} does not divide {world}"
    assert not local_rows or tp == world, f"local head rows need tp == {world}"
    shard = vocab // world
    assert shard <= 1 << 24, f"vocab shard {shard}: its columns are not exact in f32"

    def local(x, w, w_scale):
        part = _score_fp8_blocks(
            x, w, w_scale, world=world, tp=tp, local_rows=local_rows
        )
        # f32 holds every BF16 value and every column (< 2**24) exactly.
        best = jnp.max(part, axis=-1).astype(jnp.float32)
        column = jnp.argmax(part, axis=-1).astype(jnp.float32)
        pairs = jnp.stack([best, column], axis=-1)  # [world, T, 2]
        mine = jax.lax.all_to_all(pairs, _AXIS, 0, 0, tiled=True)  # by source rank
        values, columns = mine[..., 0], mine[..., 1]
        rank = jnp.argmax(values, axis=0)  # first max: the lowest rank
        top = jnp.take_along_axis(values, rank[None], axis=0)[0]
        column = jnp.take_along_axis(columns, rank[None], axis=0)[0]
        ids = rank.astype(jnp.int32) * shard + column.astype(jnp.int32)
        return top[:, None], ids[:, None]

    def head(x, w, w_scale):
        return jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(P(_AXIS, None), P(_AXIS, None), P(_AXIS)),
            out_specs=(P(_AXIS, None), P(_AXIS, None)),
            check_vma=False,
        )(x, w, w_scale)

    return head


# ``tp`` is required (no default), as for ``_build_head_op``.
@functools.cache
def _build_head_op_fp8_top1(
    world: int, vocab: int, width: int, tp: int, local_rows: bool = False
) -> Callable:
    """The torch op of ``make_head_fp8_top1``; built at load time like the others."""
    import jax
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal.pallas import get_pallas_mesh

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    mesh = get_pallas_mesh((_AXIS,), (world,))
    from sglang_tpu.models.deepseek_v41.fused_ep_mesh_check import check_pallas_mesh

    check_pallas_mesh(
        mesh, site="vocab_head_fp8_top1", whole_chips=False
    )  # SGLANG_TPU_DSV41_FUSED_EP_MESH_CHECK
    head = make_head_fp8_top1(mesh, world, vocab, tp, local_rows)

    def _wrapped(
        x: jax.Array, w: jax.Array, w_scale: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return head(x, w, w_scale)

    return cpu_export_jax_op(
        # The program is keyed by this name, so local_rows needs no env in the key.
        f"sglang_tpu_pallas::dsv41_vocab_parallel_head_fp8_top1_w{world}"
        f"{f'_t{tp}' if tp > 1 else ''}_v{vocab}_d{width}"
        f"{'_lr' if local_rows else ''}",
        _wrapped,
        mesh=mesh,
        input_partition_specs=(P(_AXIS, None), P(_AXIS, None), P(_AXIS)),
        output_partition_specs=(P(_AXIS, None), P(_AXIS, None)),
    )


def production_top1() -> bool:
    """SGLANG_TPU_DSV41_VERIFY_TOP1_PRODUCTION: the top-1 verify also serves real
    (non-simulated) eligible greedy batches, under the attention-DP vote."""
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_VERIFY_TOP1_PRODUCTION.get())


def verify_top1_wanted() -> bool:
    """Whether the FP8 vocab-parallel head builds its top-1 verify op.

    With VERIFY_TOP1_PRODUCTION: whenever VOCAB_PARALLEL_FP8 and VERIFY_TOP1 are
    both set, in real serving and under simulated acceptance alike, so eligible
    greedy verify batches (``can_use_greedy_top1``) can run top-1 (including
    ``HEAD_TOP1_LOCAL_ROWS`` and ``HEAD_TOP1_PALLAS``) instead of materializing
    full ``[T, V]`` logits; other batches fall back to full logits. Without it:
    only under simulated real-draft-token acceptance (SGLANG_SIMULATE_ACC_LEN
    > 0, SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token), the only accept that
    reads nothing but the target's top-1 token.
    ``SGLANG_TPU_DSV41_VERIFY_TOP1=0`` disables the top-1 op altogether."""
    from sglang_tpu.envs import envs as tpu_envs

    if not (
        tpu_envs.SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8.get()
        and tpu_envs.SGLANG_TPU_DSV41_VERIFY_TOP1.get()
    ):
        return False
    if production_top1():
        return True
    from sglang.srt.environ import envs as core_envs

    return bool(
        core_envs.SGLANG_SIMULATE_ACC_LEN.get() > 0
        and core_envs.SGLANG_SIMULATE_ACC_TOKEN_MODE.get() == "real-draft-token"
    )


def can_use_greedy_top1(batch, sampling_info=None) -> bool:
    """Delegate to ``sglang_tpu.sampler.can_use_greedy_top1``."""
    from sglang_tpu.sampler import can_use_greedy_top1 as _can_use_greedy_top1

    return _can_use_greedy_top1(batch, sampling_info)


def _top1_local_rows(*, world: int, tp: int) -> bool:
    """SGLANG_TPU_DSV41_HEAD_TOP1_LOCAL_ROWS, where it applies: one attention-TP
    group over the whole mesh (the TP8 layout), whose ranks hold the same rows."""
    from sglang_tpu.envs import envs as tpu_envs

    wanted = tpu_envs.SGLANG_TPU_DSV41_HEAD_TOP1_LOCAL_ROWS.get()
    used = wanted and tp == world
    if wanted:
        logger.info(
            "[dsv41] site=head_top1_local_rows used=%s world=%d tp=%d%s",
            used,
            world,
            tp,
            "" if used else " why=attention TP group is not the world",
        )
    return used


def _top1_pallas(*, world: int, tp: int, local_rows: bool) -> bool:
    """SGLANG_TPU_DSV41_HEAD_TOP1_PALLAS, where it applies: TP8 local-rows top-1."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.envs import mega_v4_bitwise_flag

    wanted = mega_v4_bitwise_flag(tpu_envs.SGLANG_TPU_DSV41_HEAD_TOP1_PALLAS)
    used = bool(wanted and local_rows and tp == world)
    if wanted:
        logger.info(
            "[dsv41] site=head_top1_pallas used=%s world=%d tp=%d local_rows=%s",
            used,
            world,
            tp,
            local_rows,
        )
    return used


@functools.cache
def _build_head_op_fp8_top1_pallas(
    world: int, vocab: int, width: int, tp: int, *, k_major_tiled: bool = True
) -> Callable:
    """The torch op of ``make_pallas_head_fp8_top1``; built at load time."""
    import jax
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal.pallas import get_pallas_mesh

    from sglang_tpu.models.deepseek_v41.fused_ep_mesh_check import check_pallas_mesh
    from sglang_tpu.models.deepseek_v41.kernels.fp8_lmhead_top1 import (
        make_pallas_head_fp8_top1,
    )
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    mesh = get_pallas_mesh((_AXIS,), (world,))
    check_pallas_mesh(mesh, site="vocab_head_fp8_top1_pallas", whole_chips=False)
    head = make_pallas_head_fp8_top1(
        mesh, world, vocab, width, k_major_tiled=k_major_tiled
    )

    def _wrapped(
        x: jax.Array, w_pad: jax.Array, ws_pad: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return head(x, w_pad, ws_pad)

    w_spec = P(_AXIS, None, None) if k_major_tiled else P(_AXIS, None)
    layout = "km" if k_major_tiled else "nm"
    return cpu_export_jax_op(
        f"sglang_tpu_pallas::dsv41_vocab_parallel_head_fp8_top1_pallas_{layout}"
        f"_w{world}_t{tp}_v{vocab}_d{width}",
        _wrapped,
        mesh=mesh,
        input_partition_specs=(P(_AXIS, None), w_spec, P(_AXIS)),
        output_partition_specs=(P(_AXIS, None), P(_AXIS, None)),
    )


@functools.cache
def _log_fp8_rows(rows: int) -> None:
    logger.info("[dsv41] site=vocab_parallel_fp8 rows=%d used=True", rows)


def quantize_slice_fp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[S, D] BF16 slice -> (FP8 e4m3 [S, D], FP32 per-row scale [S]), computed
    in FP32 on the slice's device once at load."""
    values = weight.float()
    scale = (values.abs().amax(dim=-1) / _FP8_MAX).clamp_min(1e-12)
    return (values / scale[:, None]).to(torch.float8_e4m3fn), scale


# ``tp`` is required (no default): functools.cache keys a defaulted and an
# explicit 1 differently, and both would register the same op name.
@functools.cache
def _build_head_op(world: int, vocab: int, width: int, tp: int) -> Callable:
    """The torch op of ``make_head``; builds the mesh, so call it at load time on
    every rank, never first inside a trace."""
    import jax
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal.pallas import get_pallas_mesh

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    # get_pallas_mesh is rank-aligned: mesh position i is distributed rank i.
    mesh = get_pallas_mesh((_AXIS,), (world,))
    from sglang_tpu.models.deepseek_v41.fused_ep_mesh_check import check_pallas_mesh

    check_pallas_mesh(
        mesh, site="vocab_head", whole_chips=False
    )  # SGLANG_TPU_DSV41_FUSED_EP_MESH_CHECK
    head = make_head(mesh, world, vocab, tp)

    def _wrapped(x: jax.Array, w: jax.Array) -> jax.Array:
        return head(x, w)

    return cpu_export_jax_op(
        # Attention TP in the name (TP1 keeps its name, so its export is unchanged).
        f"sglang_tpu_pallas::dsv41_vocab_parallel_head_w{world}"
        f"{f'_t{tp}' if tp > 1 else ''}_v{vocab}_d{width}",
        _wrapped,
        mesh=mesh,
        input_partition_specs=(P(_AXIS, None), P(_AXIS, None)),
        output_partition_specs=(P(_AXIS, None),),
    )


def whole_head_reason(
    *, model, lm_head, parallel, world_size: int, attn_tp: bool = False
) -> str | None:
    """Why the target's ``lm_head`` must stay whole, or None to split it.

    ``attn_tp``: the DeepSeek-V4.1 TP8 layout is on; the head then arrives
    sharded 8-way over the full TP group (no --enable-dp-lm-head)."""
    if attn_tp:
        return _attn_tp_head_reason(
            model=model, lm_head=lm_head, parallel=parallel, world_size=world_size
        )
    if parallel.attn_dp_size <= 1 or parallel.attn_tp_size != 1:
        return (
            "it needs attention DP at attention TP 1, got attn_dp_size "
            f"{parallel.attn_dp_size} attn_tp_size {parallel.attn_tp_size}"
        )
    if parallel.tp_size != world_size or parallel.pp_size != 1:
        return (
            f"its mesh spans the world of {world_size} ranks in rank order; got "
            f"tp_size {parallel.tp_size} pp_size {parallel.pp_size}"
        )
    if type(lm_head) is not ParallelLMHead:
        return f"the head is a {type(lm_head).__name__}, not a plain ParallelLMHead"
    if lm_head is model.model.embed_tokens:
        return "the head is tied to the input embedding"
    if lm_head.tp_size != 1:
        return f"the head is already sharded over {lm_head.tp_size} ranks"
    if not isinstance(lm_head.quant_method, UnquantizedEmbeddingMethod):
        return "the head is quantized"
    if lm_head.bias is not None:
        return "the head has a bias"
    if model.logits_processor.use_fp32_lm_head:
        return "the logits processor projects in FP32"
    weight = lm_head.weight
    vocab = weight.shape[0]
    if (
        weight.dtype != torch.bfloat16
        or vocab % world_size
        or vocab != lm_head.org_vocab_size
    ):
        return (
            f"it needs an unpadded BF16 vocab divisible by {world_size}; got "
            f"{tuple(weight.shape)} {weight.dtype}, org vocab {lm_head.org_vocab_size}"
        )
    return None


def _drop_bf16_slice() -> bool:
    """SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8_DROP_BF16 (with VOCAB_PARALLEL_FP8): free the
    BF16 vocab slice. Only with SGLANG_TPU_DSV41_MARKOV_FP8_HEAD, which moves its last
    reader (the DSpark Markov head) to the FP8 slice; logged once."""
    from sglang_tpu.envs import envs as tpu_envs

    flag = tpu_envs.SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8_DROP_BF16.get()
    markov = tpu_envs.SGLANG_TPU_DSV41_MARKOV_FP8_HEAD.get()
    used = bool(flag and markov)
    if used and tpu_envs.SGLANG_TPU_DSV41_DRAFT_BF16_LOGITS.get():
        raise ValueError(
            "SGLANG_TPU_DSV41_DRAFT_BF16_LOGITS=1 reads the LM head's BF16 vocab "
            "slice, which SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8_DROP_BF16 frees: unset "
            "one of them."
        )
    why = (
        "flag_off"
        if not flag
        else ("markov_fp8_head" if markov else "markov_reads_bf16")
    )
    if why not in _LOGGED_DROP:
        _LOGGED_DROP.add(why)
        logger.info("[dsv41] site=vocab_fp8_drop_bf16 used=%s why=%s", used, why)
    return used


_LOGGED_DROP: set = set()


def _attn_tp_head_reason(*, model, lm_head, parallel, world_size: int) -> str | None:
    """whole_head_reason under attention TP (the TP8 layout): the head
    must be core's 8-way split over the full TP group, which is the
    vocab-parallel ownership."""
    if parallel.attn_dp_size * parallel.attn_tp_size != world_size:
        return (
            f"attention TP needs attn_dp_size x attn_tp_size == {world_size}; got "
            f"{parallel.attn_dp_size} x {parallel.attn_tp_size}"
        )
    if parallel.enable_dp_lm_head:
        return (
            "attention TP runs without --enable-dp-lm-head (the head must be "
            "split over the full TP group, not the attention-TP group)"
        )
    from sglang_tpu.envs import envs as tpu_envs

    if tpu_envs.SGLANG_TPU_ENABLE_PROMPT_LOGPROB.get():
        # Prompt logprobs run the head eagerly on the ranks that need them only;
        # the split head's collectives would hang (module docstring), and under
        # attention TP there is no whole-head fallback.
        return "prompt logprobs (SGLANG_TPU_ENABLE_PROMPT_LOGPROB) need the whole head"
    if parallel.tp_size != world_size or parallel.pp_size != 1:
        return (
            f"its mesh spans the world of {world_size} ranks in rank order; got "
            f"tp_size {parallel.tp_size} pp_size {parallel.pp_size}"
        )
    if type(lm_head) is not ParallelLMHead:
        return f"the head is a {type(lm_head).__name__}, not a plain ParallelLMHead"
    if lm_head is model.model.embed_tokens:
        return "the head is tied to the input embedding"
    pair_group = bool(getattr(lm_head, "use_attn_tp_group", False))
    if lm_head.tp_size != world_size or pair_group:
        return (
            f"it needs the head split over all {world_size} ranks; got tp_size "
            f"{lm_head.tp_size} (attention-TP group: {pair_group})"
        )
    if not isinstance(lm_head.quant_method, UnquantizedEmbeddingMethod):
        return "the head is quantized"
    if lm_head.bias is not None:
        return "the head has a bias"
    if model.logits_processor.use_fp32_lm_head:
        return "the logits processor projects in FP32"
    weight = lm_head.weight
    shard = weight.shape[0]
    if weight.dtype != torch.bfloat16 or shard * world_size != lm_head.org_vocab_size:
        return (
            f"it needs an unpadded BF16 vocab split {world_size} ways; got "
            f"{tuple(weight.shape)} {weight.dtype} per rank, org vocab "
            f"{lm_head.org_vocab_size}"
        )
    return None


def shard_lm_head(model) -> bool:
    """Keep only this rank's vocab slice of ``model.lm_head`` where the head can
    be split; returns whether it was split. Run before the KV pool is sized and
    before a draft shares the head."""
    import torch.distributed as dist

    from sglang.srt.runtime_context import get_parallel
    from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled

    lm_head = model.lm_head
    world = dist.get_world_size()
    parallel = get_parallel()
    # The TP8 layout: the head arrives split over the full TP group.
    attn_tp = dsv41_tp8_layout_enabled()
    reason = whole_head_reason(
        model=model,
        lm_head=lm_head,
        parallel=parallel,
        world_size=world,
        attn_tp=attn_tp,
    )
    if reason is not None:
        logger.info("DeepSeek-V4.1 LM head kept whole: %s", reason)
        return False
    rank = dist.get_rank()
    from sglang_tpu.envs import envs as tpu_envs

    fp8 = tpu_envs.SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8.get()
    if attn_tp:
        # Core already loaded this rank's slice: tp_rank r holds rows [r*shard, ...).
        if lm_head.tp_rank != rank:
            raise RuntimeError(
                f"DeepSeek-V4.1 attention TP head: TP rank {lm_head.tp_rank} is not "
                f"distributed rank {rank}; the vocab ownership would not match the mesh"
            )
        shard, width = lm_head.weight.shape
        vocab = shard * world
        piece = lm_head.weight.data
        tp = parallel.attn_tp_size
    else:
        vocab, width = lm_head.weight.shape
        shard = vocab // world
        piece = lm_head.weight.data[rank * shard : (rank + 1) * shard].clone()
        tp = 1
    drop = fp8 and _drop_bf16_slice()
    # With the BF16 slice dropped nothing reads the BF16 op: do not build it.
    op = None if drop else _build_head_op(world, vocab, width, tp)
    lm_head.__class__ = VocabParallelLMHead
    lm_head.weight = torch.nn.Parameter(piece, requires_grad=False)
    lm_head.head_op = op
    lm_head.full_vocab = vocab

    if fp8:
        w8, scale = quantize_slice_fp8(piece)
        lm_head.register_buffer("weight_fp8", w8, persistent=False)
        lm_head.register_buffer("weight_fp8_scale", scale, persistent=False)
        lm_head.head_op_fp8 = _build_head_op_fp8(world, vocab, width, tp)
        local_rows = _top1_local_rows(world=world, tp=tp)
        use_pallas_top1 = verify_top1_wanted() and _top1_pallas(
            world=world, tp=tp, local_rows=local_rows
        )
        if use_pallas_top1:
            from sglang_tpu.models.deepseek_v41.kernels.fp8_lmhead_top1 import (
                pack_fp8_head_slice_torch,
            )

            w_p, ws_p = pack_fp8_head_slice_torch(w8, scale, k_major_tiled=True)
            lm_head.register_buffer("weight_fp8_top1_w", w_p, persistent=False)
            lm_head.register_buffer("weight_fp8_top1_scale", ws_p, persistent=False)
            lm_head.head_op_fp8_top1 = _build_head_op_fp8_top1_pallas(
                world, vocab, width, tp, k_major_tiled=True
            )
            lm_head._top1_pallas = True
        else:
            lm_head.head_op_fp8_top1 = (
                _build_head_op_fp8_top1(world, vocab, width, tp, local_rows)
                if verify_top1_wanted()
                else None
            )
            lm_head._top1_pallas = False
        # The BF16 slice stays only for the DSpark Markov head; with its FP8 head
        # every reader takes the FP8 slice, and dropping it frees HBM for the KV pool.
        if drop:
            freed = piece.numel() * piece.element_size()
            # A 1-row placeholder, not 0 rows: compiled programs still take the
            # parameter as an input, and a 0-element [0, D] tensor lowers to bf16[0]
            # with a rank-2 layout that XLA rejects at boot.
            lm_head.weight = torch.nn.Parameter(
                piece.new_zeros((1, width)), requires_grad=False
            )
            del piece
            # The FP8 buffers are not persistent: an export would save no LM head.
            lm_head._weight_export_error = (
                "Weight export is not supported with "
                "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8_DROP_BF16: the LM head keeps "
                "only its FP8 slice. Restart without it to export weights."
            )
            logger.info(
                "[dsv41] site=vocab_fp8_drop_bf16 rank=%d freed_mb=%.1f",
                rank,
                freed / 2**20,
            )
        # An in-place update of the BF16 slice would not reach the FP8 copy:
        # the weight updater refuses up front (every rank alike).
        lm_head._derived_weight_cache_error = (
            "Online weight updates are not supported with "
            "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8: the LM head's FP8 copy would "
            "keep the old weights. Restart without it to update weights."
        )
        logger.info(
            "DeepSeek-V4.1 LM head vocab-parallel FP8: rank %d slice [%d, %d] fp8 "
            "with per-row scales",
            rank,
            shard,
            width,
        )
    if attn_tp:
        # Every reader now sees a whole-vocab head (the class contract) and no
        # logits gather: the op already returns [T, V] on each rank.
        lm_head.tp_size = 1
        lm_head.tp_rank = 0
        lm_head.enable_tp = False
        lm_head.use_attn_tp_group = False
        lm_head.tp_group = None
        lm_head.num_embeddings_per_partition = vocab
        lm_head.num_org_embeddings_per_partition = vocab
        processor = model.logits_processor
        processor.do_tensor_parallel_all_gather = False
        processor.do_tensor_parallel_all_gather_dp_attn = False
    logger.info(
        "DeepSeek-V4.1 LM head vocab-parallel: rank %d holds vocab rows [%d, %d) of %d "
        "(attention TP %d)",
        rank,
        rank * shard,
        (rank + 1) * shard,
        vocab,
        tp,
    )
    return True


def check_attn_tp_head_split(model) -> None:
    """Under attention TP (the TP8 layout), raise unless a DeepSeek-V4.1
    target's LM head is the vocab-parallel one. Runs after any loader
    (TPUPlatform.post_load_model), before the KV pool is sized: the load_weights
    hook does not run for every loader (dummy, sharded-state, remote), so a head
    still unsplit here is split first (with the vocab-parallel switch on); an
    unsplit 8-way head would reach core's logits gather."""
    from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled

    config = getattr(model, "config", None)
    if (
        type(model).__name__ != "DeepseekV4ForCausalLM"
        or getattr(config, "model_type", None) != "deepseek_v41"
        or not dsv41_tp8_layout_enabled()
    ):
        return
    from sglang_tpu.envs import envs as tpu_envs

    if (
        not isinstance(getattr(model, "lm_head", None), VocabParallelLMHead)
        and tpu_envs.SGLANG_TPU_ENABLE_DSV41_VOCAB_PARALLEL_HEAD.get()
    ):
        # A loader that skips load_weights (dummy, sharded-state, remote) left
        # the head as core built it; split it here, once.
        if not shard_lm_head(model):
            raise RuntimeError(
                "DeepSeek-V4.1 TP8 layout needs the vocab-parallel LM head, and the "
                "head could not be split (see the 'LM head kept whole' log line)"
            )
    if not isinstance(getattr(model, "lm_head", None), VocabParallelLMHead):
        raise RuntimeError(
            "DeepSeek-V4.1 attention TP needs the vocab-parallel LM head; the "
            f"loaded target has {type(getattr(model, 'lm_head', None)).__name__} "
            "(set SGLANG_TPU_ENABLE_DSV41_VOCAB_PARALLEL_HEAD=1 and load through "
            "DeepseekV4ForCausalLM.load_weights)"
        )


def vocab_parallel_logits(
    lm_head: VocabParallelLMHead, hidden: torch.Tensor, *, bf16: bool = False
) -> torch.Tensor:
    """[T, D] rows of this rank -> [T, V] BF16 logits over the whole vocab.

    ``bf16`` scores against the BF16 slice even when the FP8 copy exists."""
    op_fp8 = getattr(lm_head, "head_op_fp8", None)
    if op_fp8 is not None and not bf16:
        _log_fp8_rows(int(hidden.shape[0]))
        return op_fp8(
            hidden.to(torch.bfloat16), lm_head.weight_fp8, lm_head.weight_fp8_scale
        )
    if lm_head.head_op is None:
        raise RuntimeError(
            "The LM head's BF16 vocab slice was dropped "
            "(SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8_DROP_BF16) but its FP8 op is missing"
        )
    return lm_head.head_op(hidden.to(torch.bfloat16), lm_head.weight)


@functools.cache
def _log_top1_rows(rows: int) -> None:
    logger.info("[dsv41] site=verify_top1 rows=%d used=True", rows)


def vocab_parallel_top1(
    lm_head: VocabParallelLMHead, hidden: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """[T, D] rows of this rank -> (values [T, 1] f32, ids [T, 1] int32): each row's
    top-1 over the whole vocab, the token ``vocab_parallel_logits``'s argmax picks."""
    op = getattr(lm_head, "head_op_fp8_top1", None)
    if op is None:
        raise RuntimeError(
            "The LM head has no top-1 op (top-1 verify needs "
            "SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8 and SGLANG_TPU_DSV41_VERIFY_TOP1)"
        )
    _log_top1_rows(int(hidden.shape[0]))
    if getattr(lm_head, "_top1_pallas", False):
        return op(
            hidden.to(torch.bfloat16),
            lm_head.weight_fp8_top1_w,
            lm_head.weight_fp8_top1_scale,
        )
    return op(hidden.to(torch.bfloat16), lm_head.weight_fp8, lm_head.weight_fp8_scale)
