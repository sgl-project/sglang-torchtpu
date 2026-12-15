# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic linear-attention state sharding and replication-aware slicing.

Linear-attention (GDN / KDA / Mamba2) convolution state rows concatenate
independently head-sharded sub-blocks such as ``[query | key | value]``.
A sub-block descriptor in ``conv_shard_groups`` is either:

  * ``(full_dim, head_dim)``: head-sharded at ``head_dim`` granularity across
    ``num_heads = full_dim // head_dim`` heads. When ``attn_tp_size <= num_heads``,
    each rank owns ``num_heads // attn_tp_size`` distinct heads; when
    ``attn_tp_size > num_heads``, consecutive groups of
    ``tp_rep = attn_tp_size // num_heads`` ranks replicate the same single head
    so each rank still owns ``head_dim`` channels.
  * ``int`` (``full_dim``): unreplicated sub-block that must divide evenly by
    ``attn_tp_size``.

This module stays free of ``torch`` and ``sglang.srt`` imports (mirroring
``reshard_schedule.py``) so both Raiden pool transfer and TPU plugin hooks can
share a single source of truth without model-specific dependencies.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import List, Optional, Tuple, Union

ConvShardGroup = Union[int, Tuple[int, int], Sequence[int]]


def resolve_conv_subblock(entry: ConvShardGroup, tp_size: int) -> Tuple[int, int]:
    """Return ``(local_sub_dim, tp_rep)`` for one conv sub-block at ``tp_size``.

    ``entry`` is either ``(full_dim, head_dim)`` (head-sharded at ``head_dim``
    granularity and replicated when ``tp_size > full_dim // head_dim``) or a
    plain ``int`` ``full_dim`` (unreplicated; must divide evenly by ``tp_size``).
    """
    if tp_size <= 0:
        raise ValueError(f"Attention TP size must be positive: tp_size={tp_size}")
    if isinstance(entry, (tuple, list)):
        if len(entry) != 2:
            raise ValueError(
                f"Expected (full_dim, head_dim) conv_shard_groups entry, got {entry!r}"
            )
        full_sd, head_sd = int(entry[0]), int(entry[1])
        if full_sd <= 0 or head_sd <= 0 or full_sd % head_sd != 0:
            raise ValueError(
                f"Invalid conv_shard_groups entry {(full_sd, head_sd)}: "
                "full_dim must be positive and divisible by head_dim"
            )
        num_heads = full_sd // head_sd
        if num_heads >= tp_size:
            if num_heads % tp_size != 0:
                raise ValueError(
                    f"Conv sub-block num_heads={num_heads} (full_dim={full_sd}, "
                    f"head_dim={head_sd}) is not divisible by attn_tp_size={tp_size}"
                )
            return full_sd // tp_size, 1
        if tp_size % num_heads != 0:
            raise ValueError(
                f"attn_tp_size={tp_size} is not divisible by conv sub-block "
                f"num_heads={num_heads} (full_dim={full_sd}, head_dim={head_sd})"
            )
        return head_sd, tp_size // num_heads

    full_sd = int(entry)
    if full_sd <= 0:
        raise ValueError(
            f"Invalid conv_shard_groups entry {full_sd}: full_dim must be positive"
        )
    if full_sd % tp_size != 0:
        raise ValueError(
            f"Unreplicated conv sub-block full_dim={full_sd} is not divisible by "
            f"attn_tp_size={tp_size}"
        )
    return full_sd // tp_size, 1


def conv_subblock_full_dim(entry: ConvShardGroup) -> int:
    """Return the unreplicated logical width of one ``conv_shard_groups`` entry."""
    if isinstance(entry, (tuple, list)):
        if len(entry) != 2:
            raise ValueError(
                f"Expected (full_dim, head_dim) conv_shard_groups entry, got {entry!r}"
            )
        full_sd, head_sd = int(entry[0]), int(entry[1])
        if full_sd <= 0 or head_sd <= 0 or full_sd % head_sd != 0:
            raise ValueError(
                f"Invalid conv_shard_groups entry {(full_sd, head_sd)}: "
                "full_dim must be positive and divisible by head_dim"
            )
        return full_sd
    full_sd = int(entry)
    if full_sd <= 0:
        raise ValueError(
            f"Invalid conv_shard_groups entry {full_sd}: full_dim must be positive"
        )
    return full_sd


def normalize_conv_shard_groups(
    groups: Sequence[ConvShardGroup],
) -> List[Union[int, List[int]]]:
    """Validate and normalize ``conv_shard_groups`` into JSON-serializable entries."""
    normalized: List[Union[int, List[int]]] = []
    for entry in groups:
        if isinstance(entry, (tuple, list)):
            if len(entry) != 2:
                raise ValueError(
                    "Expected (full_dim, head_dim) conv_shard_groups entry, "
                    f"got {entry!r}"
                )
            full_sd, head_sd = int(entry[0]), int(entry[1])
            if full_sd <= 0 or head_sd <= 0 or full_sd % head_sd != 0:
                raise ValueError(
                    f"Invalid conv_shard_groups entry {(full_sd, head_sd)}: "
                    "full_dim must be positive and divisible by head_dim"
                )
            normalized.append([full_sd, head_sd])
        else:
            full_sd = int(entry)
            if full_sd <= 0:
                raise ValueError(
                    f"Invalid conv_shard_groups entry {full_sd}: "
                    "full_dim must be positive"
                )
            normalized.append(full_sd)
    return normalized


def resolve_conv_shard_groups(
    groups: Sequence[ConvShardGroup],
    tp_size: int,
    *,
    expected_local_dim: Optional[int] = None,
) -> Tuple[int, int]:
    """Validate ``groups`` at ``tp_size`` and return ``(local_dim, logical_full_dim)``."""
    resolved = [resolve_conv_subblock(entry, tp_size) for entry in groups]
    local_dim = sum(local_sub for local_sub, _ in resolved)
    logical_full_dim = sum(conv_subblock_full_dim(entry) for entry in groups)
    if expected_local_dim is not None and local_dim != expected_local_dim:
        raise ValueError(
            f"conv_shard_groups={list(groups)} resolves to local_dim={local_dim} "
            f"(logical_full_dim={logical_full_dim}) at attn_tp_size={tp_size}, "
            f"expected {expected_local_dim}"
        )
    return local_dim, logical_full_dim


def compute_state_slice_blocks(
    src_dim: int,
    dst_dim: int,
    src_attn_tp_size: int,
    dst_attn_tp_size: int,
    dst_tp_rank_in_group: int,
    local_tp_rank_in_group: int,
    conv_shard_groups: Optional[Sequence[ConvShardGroup]] = None,
) -> List[Tuple[int, int, int]]:
    """Return ``(src_start, dst_start, length)`` slices along the sharded state axis.

    Handles equal-TP, scatter (``src_attn_tp_size < dst_attn_tp_size``), and
    aggregation (``src_attn_tp_size > dst_attn_tp_size``) transfers, including
    head-granularity ``(full_dim, head_dim)`` sub-blocks that replicate across
    attention-TP ranks when ``tp_size > full_dim // head_dim``. On aggregation,
    only one rank per replicated writer group emits a block so destination bytes
    are written once.
    """
    if src_attn_tp_size <= 0 or dst_attn_tp_size <= 0:
        raise ValueError(
            f"Attention TP sizes must be positive: src={src_attn_tp_size}, "
            f"dst={dst_attn_tp_size}"
        )
    if src_dim <= 0 or dst_dim <= 0:
        raise ValueError(
            f"State shard dims must be positive: src_dim={src_dim}, dst_dim={dst_dim}"
        )
    larger_tp = max(src_attn_tp_size, dst_attn_tp_size)
    smaller_tp = min(src_attn_tp_size, dst_attn_tp_size)
    if larger_tp % smaller_tp != 0:
        raise ValueError(
            "One attention TP size must divide the other for Mamba state slice "
            f"transfer: src={src_attn_tp_size}, dst={dst_attn_tp_size}"
        )

    if conv_shard_groups is None:
        if src_dim * src_attn_tp_size != dst_dim * dst_attn_tp_size:
            raise ValueError(
                "Mamba state tensor has replicated channels across attention TP "
                f"(src_dim={src_dim} * src_tp={src_attn_tp_size} != "
                f"dst_dim={dst_dim} * dst_tp={dst_attn_tp_size}), which requires "
                "conv_shard_groups metadata for heterogeneous TP transfer"
            )
        if src_attn_tp_size > dst_attn_tp_size:
            writers_per_decode = src_attn_tp_size // dst_attn_tp_size
            local_writer_idx = local_tp_rank_in_group % writers_per_decode
            return [(0, local_writer_idx * src_dim, src_dim)]
        src_dim_start = (dst_tp_rank_in_group * dst_dim) % src_dim
        return [(src_dim_start, 0, dst_dim)]

    src_subs = [resolve_conv_subblock(e, src_attn_tp_size) for e in conv_shard_groups]
    dst_subs = [resolve_conv_subblock(e, dst_attn_tp_size) for e in conv_shard_groups]
    expected_src_dim = sum(s for s, _ in src_subs)
    expected_dst_dim = sum(d for d, _ in dst_subs)
    if expected_src_dim != src_dim or expected_dst_dim != dst_dim:
        raise ValueError(
            "Mamba conv_shard_groups does not match per-rank conv dims: "
            f"conv_shard_groups={conv_shard_groups}, "
            f"src_dim={src_dim} (expected {expected_src_dim} at tp={src_attn_tp_size}), "
            f"dst_dim={dst_dim} (expected {expected_dst_dim} at tp={dst_attn_tp_size})"
        )

    blocks: List[Tuple[int, int, int]] = []
    src_off = 0
    dst_off = 0
    if src_attn_tp_size > dst_attn_tp_size:
        for (src_sub, src_rep), (dst_sub, dst_rep) in zip(src_subs, dst_subs):
            dup_writers = max(1, src_rep // dst_rep)
            if local_tp_rank_in_group % dup_writers == 0:
                dst_sub_off = ((local_tp_rank_in_group // src_rep) * src_sub) % dst_sub
                blocks.append((src_off, dst_off + dst_sub_off, src_sub))
            src_off += src_sub
            dst_off += dst_sub
        return blocks

    for (src_sub, _), (dst_sub, dst_rep) in zip(src_subs, dst_subs):
        src_sub_off = ((dst_tp_rank_in_group // dst_rep) * dst_sub) % src_sub
        blocks.append((src_off + src_sub_off, dst_off, dst_sub))
        src_off += src_sub
        dst_off += dst_sub
    return blocks
