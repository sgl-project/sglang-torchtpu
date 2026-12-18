# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-project/vllm-torchtpu (Apache-2.0): make_lookup and build_lookup_op from
# src/vllm_torchtpu/models/vllm/deepseek_v41/common/engram_hbm.py
"""One DeepSeek-V4.1 Engram layer's table in HBM, split over the attention-DP ranks.

Rank r holds the rows of a contiguous run of whole hash columns (the
``(n-gram, head)`` segments of ``EngramLayout.column_bounds``), padded to one
row count for every rank. ``make_lookup`` is the SPMD lookup over a 1-D mesh:
each rank sends every owner the hash ids of that owner's columns (one
all-to-all), the owner gathers its row words (FP8, or MXFP4 E2M1 pairs) and
E8M0 words, a second all-to-all returns them, and each rank lays its tokens
out as the flat ``int32`` buffer ``engram_host.pack_rows`` builds on the host,
word for word, so ``staged_lookup`` consumes either unchanged. An MXFP4
shard is stored as int32 words (four little-endian bytes each) and looked up
in words at every token count, so a column's payload and scales must be whole
words; an FP8 shard stays uint8 and is looked up in bytes (on TPU7x the int32
FP8 lookup is slower at every T <= 64).

A negative hash id is a padding token: zero row bytes and the invalid scale,
as ``pack_rows`` writes for tokens past the rank's count.

Serving (SGLANG_TPU_DSV41_ENGRAM_HBM): ``prepare_engram_hbm`` uploads the shard
at load and sets the embedding's ``tpu_hbm_op``; the host coordinator then
stages that layer's int32 hash ids instead of packed rows. Every DP rank runs
the op in each forward, an idle rank with only -1 rows. Under the TP8 layout
(one attention group over the world) the ranks are the group's: each stages the
same ids, so each owner serves every rank the same rows, the redundant form of
the same exchange.
"""

import functools
import logging
from collections.abc import Callable

import msgspec
import numpy as np
import torch

from sglang_tpu.models.deepseek_v41.engram_host import (
    _FP8_BLOCK_SIZE,
    _INVALID_SCALE,
    _row_payload_bytes,
    pack_rows,
    packed_row_words,
)

logger = logging.getLogger(__name__)

_AXIS = "model"
# FP8: token counts up to this exchange rows and scales in one all-to-all; above it
# the appended scale bytes would pad every row to the next 128-byte tile.
# Taken from a decode microbenchmark with FP8 rows (256 + 8 bytes
# merge into 384 lanes vs 256 + 128 split), not re-measured here. An MXFP4 row
# (128 + 8 bytes) merges into 256 lanes, as many as the split exchange moves,
# so its threshold needs its own TPU measurement.
_MERGED_EXCHANGE_MAX_TOKENS = 64
# Arbitrary bound on one host-to-device copy of the table upload.
_UPLOAD_CHUNK_BYTES = 256 << 20
# Packed MXFP4 shards (used by the SparseCore gather): table rows of
# this many int32 words share one 128-lane row, so the device array is
# lane-dense in its row-major layout and a row gather reads one contiguous run.
# An unpacked [rows, 32] / [rows, 2] int32 array gets the row dim minor (to
# avoid padding 32 or 2 lanes to 128), which makes every gathered row strided:
# a large gather becomes slow.
_PACKED_LANES = 128


def engram_hbm_gather_v1_enabled() -> bool:
    """True when SGLANG_TPU_DSV41_ENGRAM_HBM_GATHER_V1 is enabled (default off;
    enabled by SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE, V-847)."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.envs import mega_v4_bitwise_flag

    return mega_v4_bitwise_flag(tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_GATHER_V1)


def packed_shape(rows: int, words: int, *, row_align: int = 1) -> tuple[int, int]:
    """Device shape of a packed shard of ``rows`` rows of ``words`` int32 words."""
    if words <= 0 or _PACKED_LANES % words:
        raise ValueError(f"{words}-word rows do not pack into {_PACKED_LANES} lanes")
    per = _PACKED_LANES // words
    packed_rows = (rows + per - 1) // per
    if row_align > 1:
        packed_rows = ((packed_rows + row_align - 1) // row_align) * row_align
    return packed_rows, _PACKED_LANES


class EngramShardPlan(msgspec.Struct, frozen=True):
    """Hash columns ``[col_starts[r], col_starts[r + 1])`` live on rank r, whose
    table holds their rows padded to ``rows``."""

    column_bounds: tuple[int, ...]
    col_starts: tuple[int, ...]
    rows: int

    @property
    def world(self) -> int:
        return len(self.col_starts) - 1

    @property
    def num_cols(self) -> int:
        return len(self.column_bounds) - 1

    @property
    def part_cols(self) -> int:
        """Column slots per rank: the most columns any rank owns."""
        return max(b - a for a, b in zip(self.col_starts, self.col_starts[1:]))

    def row_range(self, rank: int) -> tuple[int, int]:
        """Rank's ``[start, end)`` rows of the layer's table."""
        return (
            self.column_bounds[self.col_starts[rank]],
            self.column_bounds[self.col_starts[rank + 1]],
        )


def plan_shards(column_bounds: tuple[int, ...], world: int) -> EngramShardPlan:
    """Split the columns contiguously, ``C // W`` or one more per rank when they
    do not divide (so a rank may own none)."""
    num_cols = len(column_bounds) - 1
    if num_cols < 1 or world < 1 or list(column_bounds) != sorted(column_bounds):
        raise ValueError("Invalid Engram column bounds or world size")
    col_starts = tuple(r * num_cols // world for r in range(world + 1))
    sizes = [
        column_bounds[b] - column_bounds[a] for a, b in zip(col_starts, col_starts[1:])
    ]
    # At least one row, so a rank without columns still has a takeable table.
    return EngramShardPlan(
        column_bounds=tuple(column_bounds),
        col_starts=col_starts,
        rows=max(1, *sizes),
    )


def _host_words(t: torch.Tensor) -> torch.Tensor:
    """A host byte table [N, B] as int32 words [N, B / 4] (little-endian), no copy."""
    raw = t.view(torch.uint8)
    if raw.shape[1] % 4:
        raise ValueError(
            "The MXFP4 HBM Engram lookup moves int32 words: a table row's payload and "
            f"its scales must be whole words, got {raw.shape[1]} bytes"
        )
    return raw.view(torch.int32)


def upload_shard(
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    plan: EngramShardPlan,
    rank: int,
    device: torch.device | str,
    mxfp4: bool = False,
    chunk_bytes: int = _UPLOAD_CHUNK_BYTES,
    packed: bool = False,
    fp8_words: bool = False,
    host_assemble: bool = False,
    row_align: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rank's rows of the full host table (FP8 [N, dim] or MXFP4 [N, dim / 2],
    E8M0 [N, dim / block]), copied in bounded chunks: FP8 as device uint8
    [rows, row bytes] and [rows, dim / block]; MXFP4 as int32 words
    [rows, row bytes / 4] and [rows, dim / block / 4], bitcast on the host.
    Padded rows hold zero payload and the invalid scale (255 bytes, -1 words).
    ``packed`` (word shards only): the same words laid out ``packed_shape``
    (several rows per 128-lane row), the same bytes in row-major order.
    ``fp8_words`` (SGLANG_TPU_DSV41_ENGRAM_HBM_FP8_WORDS): an FP8 table as int32
    words like MXFP4, bitcast on the host. ``host_assemble``
    (SGLANG_TPU_DSV41_ENGRAM_HBM_HOST_ASSEMBLE): the shard is built on the host
    and each array moves to ``device`` in one transfer (no device slice copies)."""
    if host_assemble:
        table, scales = upload_shard(
            weight,
            scale,
            plan=plan,
            rank=rank,
            device="cpu",
            mxfp4=mxfp4,
            chunk_bytes=chunk_bytes,
            packed=packed,
            fp8_words=fp8_words,
            row_align=row_align,
        )
        return table.to(device), scales.to(device)
    words = mxfp4 or fp8_words
    if packed and not words:
        raise ValueError(
            "Packed Engram HBM shards are int32 words (MXFP4 or FP8 words)"
        )
    start, end = plan.row_range(rank)
    if words:
        src, src_scale = _host_words(weight), _host_words(scale)
        dtype, invalid = torch.int32, -1
    else:
        src, src_scale = weight.view(torch.uint8), scale.view(torch.uint8)
        dtype, invalid = torch.uint8, _INVALID_SCALE
    if src.shape[0] < end or src_scale.shape[0] != src.shape[0]:
        raise ValueError("Engram host table does not cover the shard plan")
    row_bytes = (src.shape[1] + src_scale.shape[1]) * src.element_size()
    step = max(1, chunk_bytes // row_bytes)
    if packed:
        return _upload_packed(
            src, src_scale, start, end, plan.rows, step, device, row_align=row_align
        )
    table = torch.zeros((plan.rows, src.shape[1]), dtype=dtype, device=device)
    scales = torch.full(
        (plan.rows, src_scale.shape[1]), invalid, dtype=dtype, device=device
    )
    for first in range(start, end, step):
        last = min(first + step, end)
        table[first - start : last - start].copy_(src[first:last])
        scales[first - start : last - start].copy_(src_scale[first:last])
    return table, scales


def _upload_packed(src, src_scale, start, end, rows, step, device, *, row_align: int = 1):
    """upload_shard's packed MXFP4 copy: host rows [start, end) of int32 words
    into ``packed_shape`` device arrays, in chunks of whole packed rows (a
    chunk's tail is padded on the host: zero payload, -1 scale words)."""
    words, scale_words = src.shape[1], src_scale.shape[1]
    table = torch.zeros(
        packed_shape(rows, words, row_align=row_align), dtype=torch.int32, device=device
    )
    scales = torch.full(
        packed_shape(rows, scale_words, row_align=row_align),
        -1,
        dtype=torch.int32,
        device=device,
    )
    # Chunks start on a row that begins a packed row of both arrays.
    align = (_PACKED_LANES // words) * (_PACKED_LANES // scale_words)
    align //= np.gcd(_PACKED_LANES // words, _PACKED_LANES // scale_words)
    step = max(align, step // align * align)
    for first in range(start, end, step):
        last = min(first + step, end)
        for dst, part, per, fill in (
            (table, src[first:last], _PACKED_LANES // words, 0),
            (scales, src_scale[first:last], _PACKED_LANES // scale_words, -1),
        ):
            n = last - first
            whole = (n + per - 1) // per
            if n % per:
                pad = torch.full(
                    (whole * per - n, part.shape[1]), fill, dtype=torch.int32
                )
                part = torch.cat([part, pad])
            lo = (first - start) // per
            dst[lo : lo + whole].copy_(part.reshape(whole, _PACKED_LANES))
    return table, scales


def _column_tables(plan: EngramShardPlan) -> tuple[np.ndarray, np.ndarray]:
    """(column of owner d's slot j, or -1 when d owns fewer columns [W, P];
    flat ``owner * P + slot`` of each column [C])."""
    part = plan.part_cols
    slots = np.full((plan.world, part), -1, np.int32)
    source = np.zeros(plan.num_cols, np.int32)
    for owner, (a, b) in enumerate(zip(plan.col_starts, plan.col_starts[1:])):
        slots[owner, : b - a] = np.arange(a, b)
        source[a:b] = owner * part + np.arange(b - a)
    return slots, source


def make_lookup(
    mesh,
    plan: EngramShardPlan,
    *,
    dim: int,
    block_size: int = _FP8_BLOCK_SIZE,
    padded_tokens: int | None = None,
    mxfp4: bool = False,
    packed: bool = False,
    sparse_core: bool = False,
    sc_min_tokens: int = 0,
    spread_pad: bool = False,
    glue_fuse: bool = False,
    fp8_words: bool = False,
    tp8_dedup: bool = False,
    pallas_gather: bool = False,
) -> Callable:
    """The SPMD lookup over ``mesh``: (hash ids [W*T, C] int32, tables, scales,
    ranks [W, 1] int32), all sharded on axis 0, -> packed rows
    [W * P * row_words] int32 sharded on axis 0, with ``P = padded_tokens``
    (default ``T``) per rank. Tables and scales are ``upload_shard``'s: with
    ``mxfp4`` int32 words of ``dim / 2`` bytes of E2M1 pairs and of the E8M0
    scales, else uint8 ``dim`` FP8 bytes and scales. ``glue_fuse`` (MXFP4,
    SGLANG_TPU_DSV41_ENGRAM_GLUE_FUSE): the fourth operand is each rank's row
    range ``[start, end)`` [W, 2] int32 instead of its rank (``row_range``), and
    identity column tables become reshapes (``column_tables``). ``fp8_words``
    (SGLANG_TPU_DSV41_ENGRAM_HBM_FP8_WORDS): FP8 tables as int32 words on the
    word path, whose packed rows equal the byte path's byte for byte.
    ``tp8_dedup`` (glue_fuse, SGLANG_TPU_DSV41_ENGRAM_HBM_TP8_DEDUP): every rank
    holds the same hash ids (the TP8 layout), so each owner takes its own columns
    locally and gathers them once: no ids all-to-all, 1/W of the gathered rows."""
    words = mxfp4 or fp8_words
    if tp8_dedup and not glue_fuse:
        raise ValueError("The TP8 Engram dedup lookup takes the glue_fuse row range")
    if packed and not words:
        raise ValueError(
            "Packed Engram HBM shards are int32 words (MXFP4 or FP8 words)"
        )
    if sparse_core and not packed:
        raise ValueError("The SparseCore Engram gather reads packed shards")
    if glue_fuse and not words:
        raise ValueError(
            "The Engram glue fuse lookup takes int32 word shards (MXFP4 or FP8 words)"
        )
    if words:
        return _word_lookup(
            mesh,
            plan,
            dim=dim,
            block_size=block_size,
            padded_tokens=padded_tokens,
            mxfp4=mxfp4,
            packed=packed,
            sparse_core=sparse_core,
            sc_min_tokens=sc_min_tokens,
            spread_pad=spread_pad,
            glue_fuse=glue_fuse,
            tp8_dedup=tp8_dedup,
            pallas_gather=pallas_gather,
        )
    return _byte_lookup(
        mesh,
        plan,
        dim=dim,
        block_size=block_size,
        padded_tokens=padded_tokens,
        mxfp4=mxfp4,
    )


def _word_lookup(
    mesh,
    plan: EngramShardPlan,
    *,
    dim: int,
    block_size: int = _FP8_BLOCK_SIZE,
    padded_tokens: int | None = None,
    mxfp4: bool = False,
    packed: bool = False,
    sparse_core: bool = False,
    sc_min_tokens: int = 0,
    spread_pad: bool = False,
    glue_fuse: bool = False,
    tp8_dedup: bool = False,
    pallas_gather: bool = False,
) -> Callable:
    """make_lookup over int32 word shards (MXFP4, or FP8 words): tables
    [W*rows, row bytes / 4] int32, scales [W*rows, dim / block / 4] int32."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    world, part, num_cols = plan.world, plan.part_cols, plan.num_cols
    blocks = dim // block_size
    payload = _row_payload_bytes(dim, mxfp4)
    if payload % 4 or blocks % 4:
        raise ValueError(
            "The MXFP4 HBM Engram lookup moves int32 words: a column's payload "
            f"({payload} bytes) and scales ({blocks} bytes) must be whole words"
        )
    # Words of one column's payload and scales; pack_rows' row has no tail.
    raw_words, scale_words = payload // 4, blocks // 4
    if packed:
        (
            packed_shape(1, raw_words),
            packed_shape(1, scale_words),
        )  # raise unless they pack
    row_words = packed_row_words(num_cols, dim, 1, block_size, mxfp4=mxfp4)
    assert row_words == num_cols * (raw_words + scale_words)
    slots_np, source_np = _column_tables(plan)
    ranges = np.array([plan.row_range(r) for r in range(world)], np.int32)
    # Logical rows per packed lane row of the sparser table (the scales): a
    # spread of this stride gives each pad slot a distinct lane row of both.
    spread_stride = max(1, _PACKED_LANES // min(raw_words, scale_words))
    spread_traced = set()
    pallas_traced = set()
    # column_tables: when every owner holds exactly P columns in order, both column tables
    # are the identity and their gathers are reshapes (XLA does not prove a
    # constant index table is an iota).
    identity = (
        glue_fuse
        and num_cols == world * part
        and bool((slots_np.ravel() == np.arange(num_cols)).all())
        and bool((source_np == np.arange(num_cols)).all())
    )
    if tp8_dedup and not identity:
        raise ValueError(
            "The TP8 Engram dedup lookup needs every rank to own the same number "
            f"of columns in order; got {num_cols} columns over {world} ranks"
        )
    if glue_fuse:
        from sglang_tpu.models.deepseek_v41 import engram_glue

        engram_glue.log_part(
            "column_tables",
            identity,
            "identity_columns" if identity else "uneven_columns",
        )
        engram_glue.log_part("row_range", True, "range_operand")

    def send_hashes(h):
        # [T, C] -> [W(owner), T, P]: each owner's columns, -1 in unused slots.
        if identity:
            ids = h.reshape(h.shape[0], world, part).transpose(1, 0, 2)
            return jax.lax.all_to_all(ids, _AXIS, 0, 0, tiled=True)
        slots = jnp.asarray(slots_np)
        ids = jnp.take(h, jnp.maximum(slots, 0), axis=1)
        ids = jnp.where(slots[None] >= 0, ids, -1).transpose(1, 0, 2)
        return jax.lax.all_to_all(ids, _AXIS, 0, 0, tiled=True)

    def own_columns(h, me):
        # tp8_dedup: [T, C] -> [1, T, P], this rank's columns, picked by matching
        # its range start (a vector compare: no scalar read of a traced array).
        starts = jnp.asarray(ranges[:, 0])
        hot = (starts[None, :] == me[:, 0:1])[:, :, None]  # [1, W, 1]
        cols = h.reshape(h.shape[0], world, part)
        return jnp.sum(jnp.where(hot, cols, 0), axis=1, dtype=h.dtype)[None]

    def owned_words(ids, table, scales, me):
        # [W(source), T, P] ids -> [W, T, P * (raw + scale words)]: each slot's
        # payload words then its scale words; a row this rank does not own (an
        # unused slot, a padding id) is zero payload and the invalid scale.
        if glue_fuse:
            # row_range: the local [1, 2] range operand, kept as [1, 1] arrays that
            # broadcast against ids: no scalar read out of a traced array (a
            # vector-to-scalar round trip on TPU).
            start, end = me[:, 0:1], me[:, 1:2]
        else:
            start, end = jnp.asarray(ranges)[me, 0], jnp.asarray(ranges)[me, 1]
        valid = ((ids >= start) & (ids < end))[..., None]
        # The SparseCore gather has a fixed cost and loses below ~256 rows per
        # rank on TPU (it wins from 256), so smaller
        # lookups (decode, small verify buckets) keep the TensorCore gather.
        # Static per program.
        sc_here = sparse_core and ids.shape[1] >= sc_min_tokens
        if spread_pad:
            # An idle source's -1 rows and unused slots would all clip to row 0,
            # and gathers serialize repeated reads of one address: the
            # SparseCore kernel, XLA's SparseCore offload and the TensorCore
            # gather alike (one owner: 7/8 of the rows). Point each invalid slot
            # at its own packed lane row of both tables; `valid` masks them.
            if ids.shape[1] not in spread_traced:
                # Once per traced bucket. The slots are this program's static
                # count; how many are invalid depends on the step's owners.
                spread_traced.add(ids.shape[1])
                logger.info(
                    "kernel engaged: site=dsv41_engram_spread_pad tokens=%d "
                    "slots=%d stride=%d sc_eligible=%s",
                    ids.shape[1],
                    ids.size,
                    spread_stride,
                    bool(sc_here and packed),
                )
            spread = jnp.arange(ids.size, dtype=ids.dtype).reshape(ids.shape)
            spread = (spread * spread_stride) % plan.rows
            row = jnp.where(valid[..., 0], ids - start, spread).reshape(-1)
        else:
            row = jnp.clip(ids - start, 0, plan.rows - 1).reshape(-1)
        if packed:
            if pallas_gather and not sc_here:
                from sglang_tpu.models.deepseek_v41.kernels import (
                    engram_hbm_gather as ehg,
                )
                from sglang_tpu.pallas_export import get_tpu_info_or_none

                if get_tpu_info_or_none() is not None and ehg.can_use_pallas_gather(
                    tokens=int(ids.shape[1]),
                    n_slots=int(row.shape[0]),
                    raw_words=raw_words,
                    scale_words=scale_words,
                    table_rows=int(table.shape[0]),
                    scale_rows=int(scales.shape[0]),
                ):
                    if ids.shape[1] not in pallas_traced:
                        pallas_traced.add(ids.shape[1])
                        logger.info(
                            "[dsv41] site=engram_hbm_gather_v1 tokens=%d slots=%d used=True",
                            ids.shape[1],
                            row.shape[0],
                        )
                    gathered = ehg.engram_hbm_gather_owned_words(
                        row,
                        valid[..., 0].reshape(-1),
                        table,
                        scales,
                        raw_words=raw_words,
                        scale_words=scale_words,
                        interpret=False,
                    )
                    return gathered.reshape(*ids.shape[:2], -1)
            raw = gather_packed(table, row, raw_words, sc_here).reshape(
                *ids.shape, raw_words
            )
            scale = gather_packed(scales, row, scale_words, sc_here).reshape(
                *ids.shape, scale_words
            )
        else:
            raw = jnp.take(table, row, axis=0).reshape(*ids.shape, raw_words)
            scale = jnp.take(scales, row, axis=0).reshape(*ids.shape, scale_words)
        both = jnp.concatenate(
            [jnp.where(valid, raw, 0), jnp.where(valid, scale, -1)], axis=-1
        )
        # One wide trailing axis for the exchange: rows and scales go together,
        # with no per-slot lane padding.
        return both.reshape(*ids.shape[:2], -1)

    def to_columns(x, tokens):
        # [W(source), T, P * X] -> [T, C, X] in hash column order.
        x = jax.lax.all_to_all(x, _AXIS, 0, 0, tiled=True)
        x = x.reshape(world, tokens, part, raw_words + scale_words)
        x = x.transpose(1, 0, 2, 3).reshape(tokens, world * part, -1)
        if identity:
            return x
        return jnp.take(x, jnp.asarray(source_np), axis=1)

    def pack_words(cols, out_tokens):
        # pack_rows' row: C * payload words, then C * scale words; padded tokens
        # are zero payload words and invalid-scale words.
        tokens = cols.shape[0]
        rows = jnp.concatenate(
            [
                cols[..., :raw_words].reshape(tokens, num_cols * raw_words),
                cols[..., raw_words:].reshape(tokens, num_cols * scale_words),
            ],
            axis=1,
        )
        pad = jnp.concatenate(
            [
                jnp.zeros((out_tokens - tokens, num_cols * raw_words), jnp.int32),
                jnp.full((out_tokens - tokens, num_cols * scale_words), -1, jnp.int32),
            ],
            axis=1,
        )
        return jnp.concatenate([rows, pad]).reshape(-1)

    def local(h, table, scales, rank):
        # A rank operand: lax.axis_index lowers to partition-id, which the
        # torch_tpu SPMD path rejects. With glue_fuse it is the range [1, 2].
        out_tokens = h.shape[0] if padded_tokens is None else padded_tokens
        if h.shape[0] > out_tokens:
            raise ValueError("Engram hash rows exceed the padded token count")
        me = rank if glue_fuse else rank[0, 0]
        if tp8_dedup:
            # Every source would send this rank the same ids and get the same
            # rows back: gather once, then send one copy to every rank.
            words = owned_words(own_columns(h, me), table, scales, me)
            words = jnp.broadcast_to(words, (world, *words.shape[1:]))
        else:
            words = owned_words(send_hashes(h), table, scales, me)
        return pack_words(to_columns(words, h.shape[0]), out_tokens)

    def lookup(h, table, scales, rank):
        return jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(P(_AXIS, None),) * 4,
            out_specs=P(_AXIS),
            check_vma=False,
        )(h, table, scales, rank)

    return lookup


def gather_packed(packed_table, row, words: int, sparse_core: bool = False):
    """Rows ``row`` [N] of a ``packed_shape`` array of ``words``-word rows ->
    [N, words]: one contiguous 128-lane row read per id, then the id's slice.
    ``sparse_core``: the 128-lane rows are gathered by the SparseCore row
    gather (moe/pallas/sparse_core/ragged_gather_v2) instead of an XLA gather,
    which the serving flag --xla_tpu_offload_gather_to_sparsecore=false keeps on
    the TensorCore (5x slower at 49K rows)."""
    import jax.numpy as jnp

    from sglang_tpu.pallas_export import get_tpu_info_or_none

    per = _PACKED_LANES // words
    # The lowering target, not jax.default_backend(): the served op is exported
    # on the CPU with TPU target metadata (cpu_export_jax_op). Without a TPU
    # target (CPU tests) the same rows come from an XLA gather.
    info = get_tpu_info_or_none()
    if (
        sparse_core
        and row.shape[0] > 0
        and info is not None
        and getattr(info, "sparse_core", None) is not None
    ):
        from sglang_tpu.moe.pallas.sparse_core.ragged_gather_v2 import (
            ragged_gather_v2,
        )

        n = jnp.int32(row.shape[0])
        lanes = ragged_gather_v2(packed_table, row // per, jnp.int32(0), n)
    else:
        lanes = jnp.take(packed_table, row // per, axis=0)
    # The row's slice by a one-hot select, not take_along_axis: that is another
    # gather, and on the TensorCore it costs as much as the row gather itself.
    lanes = lanes.reshape(-1, per, words)
    hot = (row % per)[:, None] == jnp.arange(per, dtype=row.dtype)[None, :]
    return jnp.sum(jnp.where(hot[..., None], lanes, 0), axis=1, dtype=lanes.dtype)


def _byte_lookup(
    mesh,
    plan: EngramShardPlan,
    *,
    dim: int,
    block_size: int = _FP8_BLOCK_SIZE,
    padded_tokens: int | None = None,
    mxfp4: bool = False,
) -> Callable:
    """make_lookup over uint8 shards (FP8): tables [W*rows, row bytes] uint8,
    scales [W*rows, dim / block] uint8."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    world, part, num_cols = plan.world, plan.part_cols, plan.num_cols
    blocks = dim // block_size
    payload = _row_payload_bytes(dim, mxfp4)
    raw_bytes, scale_bytes = num_cols * payload, num_cols * blocks
    row_words = packed_row_words(num_cols, dim, 1, block_size, mxfp4=mxfp4)
    slots_np, source_np = _column_tables(plan)
    ranges = np.array([plan.row_range(r) for r in range(world)], np.int32)

    def send_hashes(h):
        # [T, C] -> [W(owner), T, P]: each owner's columns, -1 in unused slots.
        slots = jnp.asarray(slots_np)
        ids = jnp.take(h, jnp.maximum(slots, 0), axis=1)
        ids = jnp.where(slots[None] >= 0, ids, -1).transpose(1, 0, 2)
        return jax.lax.all_to_all(ids, _AXIS, 0, 0, tiled=True)

    def owned_bytes(ids, table, scales, me):
        start, end = jnp.asarray(ranges)[me, 0], jnp.asarray(ranges)[me, 1]
        valid = (ids >= start) & (ids < end)
        row = jnp.clip(ids - start, 0, plan.rows - 1).reshape(-1)
        raw = jnp.take(table, row, axis=0).reshape(*ids.shape, payload)
        scale = jnp.take(scales, row, axis=0).reshape(*ids.shape, blocks)
        raw = jnp.where(valid[..., None], raw, jnp.uint8(0))
        scale = jnp.where(valid[..., None], scale, jnp.uint8(_INVALID_SCALE))
        return raw, scale

    def to_columns(x):
        # [W(source), T, P, X] -> [T, C, X] in hash column order.
        x = jax.lax.all_to_all(x, _AXIS, 0, 0, tiled=True)
        x = x.transpose(1, 0, 2, 3).reshape(x.shape[1], world * part, x.shape[3])
        return jnp.take(x, jnp.asarray(source_np), axis=1)

    def return_bytes(raw, scale):
        if raw.shape[1] <= _MERGED_EXCHANGE_MAX_TOKENS:
            both = to_columns(jnp.concatenate([raw, scale], axis=-1))
            return both[..., :payload], both[..., payload:]
        return to_columns(raw), to_columns(scale)

    def pack_words(raw, scale, out_tokens):
        # pack_rows' row: C*payload row bytes, C*blocks scale bytes, invalid-scale
        # bytes up to the int32 boundary; padded tokens are zero bytes, then that.
        tokens = raw.shape[0]
        tail = jnp.full((tokens, row_words * 4 - raw_bytes - scale_bytes), 255)
        rows = jnp.concatenate(
            [
                raw.reshape(tokens, raw_bytes),
                scale.reshape(tokens, scale_bytes),
                tail.astype(jnp.uint8),
            ],
            axis=1,
        )
        pad = jnp.concatenate(
            [
                jnp.zeros((out_tokens - tokens, raw_bytes), jnp.uint8),
                jnp.full((out_tokens - tokens, rows.shape[1] - raw_bytes), 255),
            ],
            axis=1,
        ).astype(jnp.uint8)
        quads = jnp.concatenate([rows, pad]).reshape(-1, 4).astype(jnp.uint32)
        words = quads[:, 0] | quads[:, 1] << 8 | quads[:, 2] << 16 | quads[:, 3] << 24
        return jax.lax.bitcast_convert_type(words, jnp.int32)

    def local(h, table, scales, rank):
        # A rank operand: lax.axis_index lowers to partition-id, which the
        # torch_tpu SPMD path rejects.
        out_tokens = h.shape[0] if padded_tokens is None else padded_tokens
        if h.shape[0] > out_tokens:
            raise ValueError("Engram hash rows exceed the padded token count")
        raw, scale = owned_bytes(send_hashes(h), table, scales, rank[0, 0])
        raw, scale = return_bytes(raw, scale)
        return pack_words(raw, scale, out_tokens)

    def lookup(h, table, scales, rank):
        return jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(P(_AXIS, None),) * 4,
            out_specs=P(_AXIS),
            check_vma=False,
        )(h, table, scales, rank)

    return lookup


# One op per layer and table format, shared by every token bucket; never evicted,
# since a rebuilt op would re-register the same op name while serving. Call it
# positionally, so one op has one cache key.
@functools.cache
def build_lookup_op(
    layer: int,
    plan: EngramShardPlan,
    dim: int,
    mxfp4: bool = False,
    packed: bool = False,
    sparse_core: bool = False,
    sc_min_tokens: int = 0,
    spread_pad: bool = False,
    glue_fuse: bool = False,
    fp8_words: bool = False,
    tp8_dedup: bool = False,
    pallas_gather: bool = False,
) -> Callable:
    """Torch op of ``make_lookup`` (``padded_tokens`` = the hash rows, padded
    with -1); builds the mesh, so call it at load. ``glue_fuse``: the fourth
    operand is the rank's [1, 2] row range (``engram_host.hbm_lookup_operand``)."""
    import jax
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal.pallas import get_pallas_mesh

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    mesh = get_pallas_mesh((_AXIS,), (plan.world,))
    from sglang_tpu.models.deepseek_v41.fused_ep_mesh_check import check_pallas_mesh

    check_pallas_mesh(
        mesh, site="engram_hbm", whole_chips=False
    )  # SGLANG_TPU_DSV41_FUSED_EP_MESH_CHECK
    fn = make_lookup(
        mesh,
        plan,
        dim=dim,
        mxfp4=mxfp4,
        packed=packed,
        sparse_core=sparse_core,
        sc_min_tokens=sc_min_tokens,
        spread_pad=spread_pad,
        glue_fuse=glue_fuse,
        fp8_words=fp8_words,
        tp8_dedup=tp8_dedup,
        pallas_gather=pallas_gather,
    )
    row_words = packed_row_words(plan.num_cols, dim, 1, mxfp4=mxfp4)
    # Every argument that changes the program is in the op name.
    base = "mxfp4" if mxfp4 else "fp8w"
    fmt = (
        (f"{base}sc{sc_min_tokens}" if sparse_core else f"{base}p" if packed else base)
        + ("s" if spread_pad else "")
        + ("g" if glue_fuse else "")
        + ("d" if tp8_dedup else "")
        + ("v1" if pallas_gather else "")
        if mxfp4 or fp8_words
        else "fp8"
    )

    def _wrapped(
        h: jax.Array, table: jax.Array, scales: jax.Array, rank: jax.Array
    ) -> jax.Array:
        return fn(h, table, scales, rank)

    op = cpu_export_jax_op(
        f"sglang_tpu_pallas::dsv41_engram_hbm_l{layer}_w{plan.world}_r{plan.rows}"
        f"_{fmt}",
        _wrapped,
        mesh=mesh,
        input_partition_specs=(P(_AXIS, None),) * 4,
        output_partition_specs=(P(_AXIS),),
    )

    # Local shapes; derived from the (possibly symbolic) token dim instead of
    # cpu_export's fake, which exports the JAX function per shape.
    def _fake(h, table, scales, rank):
        return h.new_empty((h.shape[0] * row_words,), dtype=torch.int32)

    op.register_fake(_fake)
    logger.info(
        "DSV4.1 Engram HBM lookup: layer=%d world=%d rows/rank=%d format=%s",
        layer,
        plan.world,
        plan.rows,
        fmt,
    )
    return op


def hbm_hash_indices(mode: str, engram_indices: tuple[int, ...]) -> tuple[int, ...]:
    """Engram hash indices SGLANG_TPU_DSV41_ENGRAM_HBM puts in HBM, of the model's
    ``engram_indices``."""
    if mode == "off":
        return ()
    if mode == "first":
        return (0,)
    if mode == "all":
        return tuple(sorted(engram_indices))
    raise ValueError(
        f"SGLANG_TPU_DSV41_ENGRAM_HBM must be 'off', 'first' or 'all', not {mode!r}"
    )


def check_mode(
    *,
    mode: str,
    device_hash: bool,
    device_history: bool = False,
    split_cut: bool | None = None,
) -> None:
    """Refuse the "all" combinations that would still read host Engram per verify.

    "all" exists to launch a verify with no host Engram read at all, which needs
    its hash ids from the device (SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HASH): with
    host-hashed ids every verify still waits on the draft-token read and the
    host hash, and the second table's HBM would buy only the skipped pack. The
    device-owned history hashes every layer on the device, so it needs every
    layer in HBM, or (``split_cut``, SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT; None reads
    the env) "first": the split stages the one host layer (the cut layer) from its
    device-hashed ids while the program before the cut runs
    (engram_host._split_stages checks which layer that is)."""
    if split_cut is None:
        from sglang_tpu.envs import envs as tpu_envs

        split_cut = bool(tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT.get())
    split_history = device_history and split_cut and mode == "first"
    if device_history and mode != "all" and not split_history:
        raise ValueError(
            "SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY needs "
            f"SGLANG_TPU_DSV41_ENGRAM_HBM=all, not {mode!r} (or =first with "
            "SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT)"
        )
    if mode != "all" and not split_history:
        return
    if not device_hash:
        raise ValueError(
            f"SGLANG_TPU_DSV41_ENGRAM_HBM={mode} with the device history needs "
            "SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HASH=1"
            if split_history
            else "SGLANG_TPU_DSV41_ENGRAM_HBM=all needs "
            "SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HASH=1"
        )


def check_split_compile(graph=None) -> None:
    """SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT with a host layer (ENGRAM_HBM=first and
    the device history): only the direct tracer's split program
    (compile_policy._direct_compile_split) binds the cut layer's staged rows;
    any other compile path would read the device-hashed ids as packed rows.
    Refuse it at load, before the upload and any host-table release. ``graph``:
    the exec graph config (default: the runtime context's)."""
    from sglang_tpu.envs import envs as tpu_envs

    if not (
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT.get()
        and tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM.get() == "first"
        and tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.get()
    ):
        return
    if graph is None:
        from sglang.srt.runtime_context import get_exec

        graph = get_exec().graph
    tracer = getattr(graph, "tpu_compile_tracer", None)
    if not getattr(graph, "enable_torch_compile", False) or tracer != "direct":
        raise ValueError(
            "SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT with SGLANG_TPU_DSV41_ENGRAM_HBM=first "
            "and the device history stages the cut layer only in the direct "
            "tracer's split program: needs --enable-torch-compile and "
            f"--tpu-compile-tracer direct (got enable_torch_compile="
            f"{getattr(graph, 'enable_torch_compile', None)}, tracer={tracer!r})"
        )


def check_mode_from_env() -> str:
    """SGLANG_TPU_DSV41_ENGRAM_HBM, after ``check_mode`` on the current env."""
    from sglang_tpu.envs import envs as tpu_envs

    mode = tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM.get()
    check_mode(
        mode=mode,
        device_hash=tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HASH.get(),
        device_history=tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.get(),
        split_cut=tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT.get(),
    )
    return mode


def check_device_history(*, max_tokens: int, largest_bucket: int) -> None:
    """The device-owned history (SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY) has no
    host path: every token bucket must be served from HBM."""
    if max_tokens < largest_bucket:
        raise ValueError(
            "SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY hashes every forward on the "
            "device and serves its Engram rows from HBM: "
            f"SGLANG_TPU_DSV41_ENGRAM_HBM_MAX_TOKENS={max_tokens} is below the "
            f"largest token bucket {largest_bucket}; raise it to at least that"
        )


def check_parallel(
    *,
    world: int,
    attn_tp_size: int,
    attn_dp_size: int,
    moe_ep_size: int,
    pp_size: int,
    tp8_layout: bool = False,
) -> None:
    """The lookup pairs one mesh position per rank, all in lockstep: one per
    attention-DP rank, or under the TP8 layout one per rank of the single
    attention group, whose ranks all stage the same hash ids (each owner then
    serves every rank the same rows)."""
    dp_ranks = attn_tp_size == 1 and attn_dp_size == moe_ep_size == world
    tp8_group = tp8_layout and attn_tp_size == world and attn_dp_size == 1
    if pp_size != 1 or not (dp_ranks or tp8_group):
        raise ValueError(
            "SGLANG_TPU_DSV41_ENGRAM_HBM needs attention TP1 with attention DP = EP = "
            "world, or the TP8 layout (attention TP = world, attention DP 1), got "
            f"attn_tp={attn_tp_size} attn_dp={attn_dp_size} ep={moe_ep_size} "
            f"pp={pp_size} world={world} tp8_layout={tp8_layout}"
        )


def _parallel_ranks() -> tuple[int, int]:
    """(world, rank), after ``check_parallel`` on the current layout."""
    import torch.distributed as dist

    from sglang.srt.runtime_context import get_parallel
    from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled

    parallel = get_parallel()
    world = dist.get_world_size()
    check_parallel(
        world=world,
        attn_tp_size=parallel.attn_tp_size,
        attn_dp_size=parallel.attn_dp_size,
        moe_ep_size=parallel.moe_ep_size,
        pp_size=parallel.pp_size,
        tp8_layout=dsv41_tp8_layout_enabled(),
    )
    return world, dist.get_rank()


def attach_shard(
    embedding,
    *,
    hash_index: int,
    column_bounds: tuple[int, ...],
    world: int,
    rank: int,
    device: torch.device | str,
    build_op: Callable = build_lookup_op,
) -> int:
    """Upload rank's shard of ``embedding``'s shared host table as buffers
    (``upload_shard``: int32 words for MXFP4, uint8 for FP8) and set ``tpu_hbm_op``, which ``engram_host.staged_lookup`` then calls; returns
    the shard's bytes."""
    if column_bounds[-1] > np.iinfo(np.int32).max + 1:
        raise ValueError("Engram HBM lookup takes int32 hash ids")
    mxfp4 = bool(getattr(embedding, "mxfp4", False))
    if embedding.weight.shape[1] != _row_payload_bytes(embedding.dim, mxfp4):
        raise ValueError("Engram table row width does not match its format")
    plan = plan_shards(column_bounds, world)
    from sglang_tpu.envs import envs as tpu_envs

    # SGLANG_TPU_DSV41_ENGRAM_HBM_FP8_WORDS: an FP8 shard as int32 words on the
    # word path (same packed bytes as the byte path).
    fp8_words = not mxfp4 and bool(tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_FP8_WORDS.get())
    words = mxfp4 or fp8_words
    embedding.tpu_hbm_words = words
    sparse_core = bool(tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_SC_GATHER.get())
    # The SparseCore gather reads the lane-dense packed layout.
    packed = sparse_core
    if packed and not words:
        raise ValueError(
            "SGLANG_TPU_DSV41_ENGRAM_HBM_SC_GATHER needs int32-word Engram tables "
            "(MXFP4, or FP8 with SGLANG_TPU_DSV41_ENGRAM_HBM_FP8_WORDS); this table is FP8"
        )
    sc_min_tokens = tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_SC_MIN_TOKENS.get()
    spread_pad = words and bool(tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_SPREAD_PAD.get())
    if (
        sparse_core
        and tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_MAX_TOKENS.get() < sc_min_tokens
    ):
        logger.warning(
            "DSV4.1 Engram HBM: SC_GATHER is on but MAX_TOKENS (%d) < SC_MIN_TOKENS (%d): "
            "no HBM lookup is large enough to use the SparseCore",
            tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_MAX_TOKENS.get(),
            sc_min_tokens,
        )
    pallas_gather = packed and engram_hbm_gather_v1_enabled()
    table, scales = upload_shard(
        embedding.weight,
        embedding.scale,
        plan=plan,
        rank=rank,
        device=device,
        mxfp4=mxfp4,
        packed=packed,
        fp8_words=fp8_words,
        host_assemble=bool(tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_HOST_ASSEMBLE.get()),
        row_align=8 if pallas_gather else 1,
    )
    embedding.register_buffer("tpu_hbm_table", table, persistent=False)
    embedding.register_buffer("tpu_hbm_scales", scales, persistent=False)
    embedding.register_buffer(
        "tpu_hbm_rank",
        torch.tensor([[rank]], dtype=torch.int32, device=device),
        persistent=False,
    )
    # row_range (SGLANG_TPU_DSV41_ENGRAM_GLUE_FUSE): the word lookup takes the
    # rank's row range as its operand; the FP8 byte lookup keeps the rank.
    from sglang_tpu.models.deepseek_v41 import engram_glue

    glue_fuse = words and engram_glue.enabled()
    if engram_glue.enabled() and not words:
        engram_glue.log_part("row_range", False, "fp8_byte_lookup")
    tp8_dedup = _tp8_dedup(glue_fuse=glue_fuse, plan=plan, layer=hash_index)
    if glue_fuse:
        embedding.register_buffer(
            "tpu_hbm_range",
            torch.tensor([plan.row_range(rank)], dtype=torch.int32, device=device),
            persistent=False,
        )
    elif "tpu_hbm_range" in getattr(embedding, "_buffers", {}):
        del embedding._buffers["tpu_hbm_range"]
    # Positional, so one op has one cache key (build_lookup_op).
    # FP8 words add a trailing positional only when on, so the MXFP4 and FP8
    # byte ops keep their existing cache keys and call shapes.
    extra = (fp8_words, True) if tp8_dedup else (True,) if fp8_words else ()
    embedding.tpu_hbm_op = (
        build_op(
            hash_index,
            plan,
            embedding.dim,
            mxfp4,
            packed,
            sparse_core,
            sc_min_tokens if sparse_core else 0,
            spread_pad,
            glue_fuse,
            fp8_words,
            tp8_dedup,
            True,
        )
        if pallas_gather
        else build_op(
            hash_index,
            plan,
            embedding.dim,
            mxfp4,
            packed,
            sparse_core,
            sc_min_tokens if sparse_core else 0,
            spread_pad,
            True,
            *extra,
        )
        if glue_fuse
        else build_op(
            hash_index,
            plan,
            embedding.dim,
            mxfp4,
            True,
            sparse_core,
            sc_min_tokens,
            spread_pad,
            *((False, True) if fp8_words else ()),
        )
        if packed
        else build_op(
            hash_index,
            plan,
            embedding.dim,
            mxfp4,
            False,
            False,
            0,
            True,
            *((False, True) if fp8_words else ()),
        )
        if spread_pad
        else build_op(
            hash_index,
            plan,
            embedding.dim,
            mxfp4,
            *((False, False, 0, False, False, True) if fp8_words else ()),
        )
    )
    nbytes = table.nbytes + scales.nbytes
    logger.info(
        "DSV4.1 Engram HBM: layer=%d (%s) rank %d holds rows [%d, %d), %.2f GiB/rank",
        hash_index,
        (
            ("mxfp4" if mxfp4 else "fp8 words")
            + (" sc" if sparse_core else " packed" if packed else "")
        )
        if words
        else "fp8",
        rank,
        *plan.row_range(rank),
        nbytes / 2**30,
    )
    return nbytes


def _tp8_dedup(*, glue_fuse: bool, plan: EngramShardPlan, layer: int) -> bool:
    """SGLANG_TPU_DSV41_ENGRAM_HBM_TP8_DEDUP, where it applies: the TP8 layout
    (every rank stages the same ids) on the glue_fuse word lookup with whole
    columns per rank."""
    from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_TP8_DEDUP.get():
        return False
    why = (
        "not_tp8_layout"
        if not dsv41_tp8_layout_enabled()
        else "no_glue_fuse"
        if not glue_fuse
        else "uneven_columns"
        if plan.num_cols % plan.world
        else ""
    )
    logger.info(
        "[dsv41] site=engram_hbm_tp8_dedup layer=%d used=%s%s",
        layer,
        not why,
        f" why={why}" if why else "",
    )
    return not why


def sentinel_ids(plan: EngramShardPlan, tokens: int = 2) -> np.ndarray:
    """INT32 [tokens, C] hash ids: every column's first and last row, so every
    owner rank's first and last owned rows, repeated to ``tokens`` rows (with
    the SparseCore gather on, the op only takes that path from
    SGLANG_TPU_DSV41_ENGRAM_HBM_SC_MIN_TOKENS rows, so the self-test pads to it)."""
    bounds = np.asarray(plan.column_bounds, dtype=np.int64)
    pair = np.stack([bounds[:-1], bounds[1:] - 1]).astype(np.int32)
    return np.resize(pair, (max(2, tokens), pair.shape[1]))


def check_sentinel_rows(
    got: torch.Tensor,
    *,
    ids: np.ndarray,
    weight: torch.Tensor,
    scale: torch.Tensor,
    plan: EngramShardPlan,
    mxfp4: bool,
    layer: int,
) -> None:
    """Raise unless the lookup's packed words ``got`` (CPU int32, for the [T, C]
    ``ids``) equal pack_rows on the host table, naming each failing owner rank,
    column and row."""
    tokens = ids.shape[0]
    want = pack_rows(
        weight,
        scale,
        torch.from_numpy(ids),
        row_start=0,
        padded_tokens=tokens,
        mxfp4=mxfp4,
    )
    if got.shape == want.shape and torch.equal(got, want):
        return
    if got.shape != want.shape:
        raise RuntimeError(
            f"Engram HBM boot self-test, layer {layer}: the lookup returned "
            f"{tuple(got.shape)} words, pack_rows {tuple(want.shape)}"
        )
    payload = weight.view(torch.uint8).shape[1]
    blocks = scale.view(torch.uint8).shape[1]
    num_cols = plan.num_cols
    got_b = got.view(torch.uint8).view(tokens, -1)
    want_b = want.view(torch.uint8).view(tokens, -1)
    owners = np.searchsorted(np.asarray(plan.col_starts), np.arange(num_cols), "right")
    failed = []
    for t in range(tokens):
        for c in range(num_cols):
            raw = slice(c * payload, (c + 1) * payload)
            sc = slice(
                num_cols * payload + c * blocks, num_cols * payload + (c + 1) * blocks
            )
            if not (
                torch.equal(got_b[t, raw], want_b[t, raw])
                and torch.equal(got_b[t, sc], want_b[t, sc])
            ):
                failed.append(
                    f"owner {int(owners[c]) - 1} column {c} row {int(ids[t, c])}"
                )
    raise RuntimeError(
        f"Engram HBM boot self-test, layer {layer}: the lookup's rows differ from "
        f"the host table at {'; '.join(failed)}"
    )


def _self_test_lookup(embedding, *, layer: int, plan: EngramShardPlan) -> None:
    """Look up every owner's first and last rows with the real op (a collective:
    every rank runs it with the same ids) and compare with the host table."""
    from sglang_tpu.envs import envs as tpu_envs

    tokens = 2
    sc_min = tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_SC_MIN_TOKENS.get()
    if (
        getattr(embedding, "tpu_hbm_words", embedding.mxfp4)
        and tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_SC_GATHER.get()
        and tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_MAX_TOKENS.get() >= sc_min
    ):
        # Check the served SparseCore kernel, not only the small-T TensorCore
        # path (only when some served lookup is large enough to use it).
        tokens = max(tokens, sc_min)
    ids = sentinel_ids(plan, tokens)
    device = embedding.tpu_hbm_rank.device
    from sglang_tpu.models.deepseek_v41.engram_host import hbm_lookup_operand

    got = embedding.tpu_hbm_op(
        torch.from_numpy(ids).to(device),
        embedding.tpu_hbm_table,
        embedding.tpu_hbm_scales,
        hbm_lookup_operand(embedding),
    )
    check_sentinel_rows(
        got.cpu(),
        ids=ids,
        weight=embedding.weight,
        scale=embedding.scale,
        plan=plan,
        mxfp4=embedding.mxfp4,
        layer=layer,
    )


def prepare_engram_hbm(model) -> None:
    """Put the SGLANG_TPU_DSV41_ENGRAM_HBM layers' tables in HBM, at load
    (after the shared host tables are complete, before the KV pool is sized)."""
    from sglang_tpu.models.deepseek_v41.engram_host import shared_host_embeddings

    mode = check_mode_from_env()
    if mode == "off":
        return
    check_split_compile()
    world, rank = _parallel_ranks()
    embeddings = dict(shared_host_embeddings(model))
    if not embeddings:
        raise ValueError(
            "SGLANG_TPU_DSV41_ENGRAM_HBM uploads from the shared host Engram tables "
            "(SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=shared)"
        )
    released = sorted(
        index
        for index, embedding in embeddings.items()
        if getattr(embedding, "tpu_host_released", False)
    )
    if released:
        # A later (partial) weight load reruns this; the host rows are zeros now.
        # Online updates are refused earlier (_derived_weight_cache_error); this
        # catches any load path that skips that preflight.
        raise RuntimeError(
            "Engram host tables of layers "
            f"{released} were released (SGLANG_TPU_DSV41_ENGRAM_HBM_RELEASE_HOST_TABLES); "
            "reloading weights needs a restart without it"
        )
    engrams = {
        layer.engram.layer_hash_index: layer.engram
        for layer in model.model.layers
        if layer.engram is not None
    }
    layout = model.model.engram_layout
    hash_indices = hbm_hash_indices(mode, tuple(engrams))
    total = 0
    for hash_index in hash_indices:
        column_bounds = layout.column_bounds(hash_index)
        total += attach_shard(
            embeddings[hash_index],
            hash_index=hash_index,
            column_bounds=column_bounds,
            world=world,
            rank=rank,
            device=engrams[hash_index].q_weight.device,
        )
        # Covers the mesh order, the upload and the rank operand on the device.
        _self_test_lookup(
            embeddings[hash_index],
            layer=hash_index,
            plan=plan_shards(column_bounds, world),
        )
    logger.info(
        "DSV4.1 Engram HBM: mode=%s layers=%s, %.2f GiB/rank in total",
        mode,
        hash_indices,
        total / 2**30,
    )
    release_host_tables(embeddings, hash_indices)


def _rss_gib() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return float("nan")


def _punch_hole(fd: int, nbytes: int) -> None:
    """Free a shared memfd's pages for every process mapping it; the mappings stay
    valid (reads see zeros)."""
    import ctypes

    falloc_fl_keep_size, falloc_fl_punch_hole = 0x01, 0x02
    libc = ctypes.CDLL(None, use_errno=True)
    libc.fallocate.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_long, ctypes.c_long)
    rc = libc.fallocate(fd, falloc_fl_punch_hole | falloc_fl_keep_size, 0, nbytes)
    if rc != 0:
        raise OSError(
            ctypes.get_errno(), "fallocate(PUNCH_HOLE) on the Engram host table"
        )


def release_host_tables(embeddings: dict, hbm_indices) -> int:
    """SGLANG_TPU_DSV41_ENGRAM_HBM_RELEASE_HOST_TABLES: free the shared host Engram
    tables after the upload. Needs every layer in HBM and the device-owned history
    (no host row is staged then); the embeddings are marked so a host-row lookup
    raises instead of reading zeros. Returns the bytes released.

    With SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT the last Engram layer (the cut layer)
    may stay on the host: its rows are staged from its host table every step, so
    only the HBM layers' tables are released and the cut layer's stays mapped and
    unmarked (engram_split_staging refuses a released table)."""
    import mmap

    from sglang_tpu.envs import envs as tpu_envs

    global _RELEASED_REASON
    if not tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_RELEASE_HOST_TABLES.get():
        return 0
    host_only = set(embeddings) - set(hbm_indices)
    kept = sorted(host_only) if _split_keeps(host_only, embeddings) else None
    if host_only and kept is None:
        raise ValueError(
            "SGLANG_TPU_DSV41_ENGRAM_HBM_RELEASE_HOST_TABLES needs every Engram layer in "
            f"HBM (SGLANG_TPU_DSV41_ENGRAM_HBM=all, or SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT "
            f"with only the last layer on the host); HBM layers {sorted(hbm_indices)}, "
            f"host tables {sorted(embeddings)}"
        )
    if not tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.get():
        raise ValueError(
            "SGLANG_TPU_DSV41_ENGRAM_HBM_RELEASE_HOST_TABLES needs "
            "SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY=1 (no host rows are staged then)"
        )
    before = _rss_gib()
    released = 0
    for index in sorted(embeddings):
        if index in host_only:
            continue  # the split's cut layer: staged from this table every step
        embedding = embeddings[index]
        table = getattr(embedding, "host_table", None)
        if table is None:
            continue
        # Every rank of the node has uploaded and self-tested its shards.
        table.group.barrier()
        try:
            import torch

            torch.cuda.cudart().cudaHostUnregister(table.bytes.data_ptr())
        except Exception:  # noqa: BLE001 - a no-op or absent pin keeps the pages
            pass
        # Refuse writes before the first page goes (a failed punch may leave some).
        _RELEASED_REASON = _RELEASED_UPDATE_REFUSAL
        if table.fd is not None:
            _punch_hole(table.fd, table.nbytes)
        else:
            table.mm.madvise(mmap.MADV_DONTNEED)
        embedding.tpu_host_released = True
        # weight / scale still reference the punched pages (zeros); the HBM shards
        # are not persistent buffers.
        embedding._weight_export_error = (
            "Weight export is not supported with "
            "SGLANG_TPU_DSV41_ENGRAM_HBM_RELEASE_HOST_TABLES: the host Engram tables "
            "were released. Restart without it to export weights."
        )
        # Online weight updates are refused before any write (the updaters'
        # preflight): a reload would land in the released tables.
        embedding._derived_weight_cache_error = _RELEASED_UPDATE_REFUSAL
        released += table.nbytes
    logger.info(
        "DSV4.1 Engram HBM: released the host Engram tables (%.2f GiB); this rank's "
        "RSS %.2f -> %.2f GiB; released layers %s, kept on the host %s",
        released / 2**30,
        before,
        _rss_gib(),
        sorted(set(embeddings) - host_only),
        kept or [],
    )
    return released


# Set once this process released its host Engram tables: every weight write
# (target or draft selector; the DSpark draft shares target weights) is refused.
_RELEASED_REASON: str | None = None

_RELEASED_UPDATE_REFUSAL = (
    "Online weight updates are not supported with "
    "SGLANG_TPU_DSV41_ENGRAM_HBM_RELEASE_HOST_TABLES: the host Engram tables "
    "were released. Restart without it to update weights."
)


def refuse_updates_after_release(original, model=None):
    """AROUND weight_updater._unsupported_derived_weight_cache_error.

    Why: once the host Engram tables are released no weight write can be
         undone (a reload re-prepares from zeroed rows), and the preflight scans
         only the selected model: a draft selector misses the target's
         released embeddings although the draft shares target weights.
    How: AROUND the preflight every online update path and the update session
         call before writing: the release error for any model in this process.
    Upstream PR or issue: not filed (DSV4.1 TPU Engram HBM host release).
    Remove when: the preflight accepts a process-wide refusal."""
    if _RELEASED_REASON is not None:
        return _RELEASED_REASON
    return original(model)


def refuse_writes_after_release(*args, **kwargs):
    """BEFORE WeightChecker._reset_tensors and weight_updater._model_load_weights_direct.

    Why: both write parameters in place without the preflight (the checker's
         reset randomizes every tensor of the selected model, target or draft).
    How: BEFORE either raises the release error once this process released its
         tables.
    Upstream PR or issue: not filed (DSV4.1 TPU Engram HBM host release).
    Remove when: both writers check _unsupported_derived_weight_cache_error."""
    if _RELEASED_REASON is not None:
        raise RuntimeError(_RELEASED_REASON)


def release_hook_specs():
    """Registered only with SGLANG_TPU_DSV41_ENGRAM_HBM_RELEASE_HOST_TABLES on."""
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_RELEASE_HOST_TABLES.get():
        return []
    updater = "sglang.srt.model_executor.model_runner_components.weight_updater."
    return [
        (
            updater + "_unsupported_derived_weight_cache_error",
            refuse_updates_after_release,
            HookType.AROUND,
        ),
        (
            updater + "_model_load_weights_direct",
            refuse_writes_after_release,
            HookType.BEFORE,
        ),
        (
            "sglang.srt.model_executor.weight_checker.WeightChecker._reset_tensors",
            refuse_writes_after_release,
            HookType.BEFORE,
        ),
    ]


def _split_keeps(host_only: set, embeddings: dict) -> bool:
    """Whether SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT keeps ``host_only`` on the host:
    exactly the last Engram layer (the cut layer), with the device history (the
    split's only mode). Mirrors engram_host._split_stages, which refuses every
    other layout when the history attaches."""
    from sglang_tpu.envs import envs as tpu_envs

    return (
        bool(host_only)
        and tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT.get()
        and tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.get()
        and host_only == {max(embeddings)}
    )


def tpu_dsv41_prepare_engram_hbm_after_load(result, model, weights, is_nextn=False):
    """AFTER DeepseekV4ForCausalLM.load_weights, past the shared tables' barrier."""
    if not is_nextn:
        prepare_engram_hbm(model)
    return result
