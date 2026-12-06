# Adapted from vllm-project/vllm-torchtpu (Apache-2.0), commit c78529c; modified.
# Source: src/vllm_torchtpu/megakernel/kimi_k3/kernels/mla_dcp.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode context parallelism (DCP) for Kimi-K3 MLA.

Without DCP every TP32 rank holds its 3 heads' expanded K|V for every token.
Under DCP the ``G`` ranks of a group (consecutive ranks, ``member = rank %
G``) each hold the compressed latent (576 of 640 lanes) of a disjoint 1/G of
the tokens and attend *all* the group's heads over them in latent space
(``q_abs = [q_nope @ W_UK^T | q_rope | 0]``, score scale folded in):

1. **q all-gather.** Each rank writes its ``[B, heads, 640]`` absorbed
   queries into slot ``member`` of every group peer's gather buffer.
2. **Local attention.** For each row, over the rank's own pages (global page
   ``j G + member`` is local page ``j``; tokens ``< position``), ``span``
   pages per step: ``Q @ C^T`` with each member's ``slots`` head slots
   (``packet_layout``) on sublanes, online softmax in FP32,
   ``O += P @ C[:, :512]``.
3. **Combine.** Each rank normalizes its partial (``o = O / l``, ``lse = m +
   log l``) and sends member ``d`` a BF16 ``[slots B, 640]`` packet of ``d``'s
   heads: row ``slots b + h``, ``o`` in lanes 0:512, ``lse`` as a high and a
   low BF16 part in lanes 512 and 513.
4. **Merge** on the owner: the log-sum-exp merge of the G partials plus the
   new token (replicated, so in no rank's pages yet), giving the latent-space
   output ``[B, heads, 512]`` (the caller applies W_UV).

The DCP group is all ``G = 32`` ranks, three heads each. Global page ``g``
lives on member ``g % G``. Block tables are the same on every rank: entry ``j``
covers G pages (vLLM's ``cp_kv_cache_interleave_size`` of one page) and every
rank keeps its page in its block of that id; pools shrink by G, blocks are
shared per G pages.

The cache is vLLM's unified pools ``[blocks, 128, packing, 640]`` (packing 2 in
BF16, 4 in FP8); ``paged.commit_latent_rows`` commits new rows on their owners.
In-kernel pieces: :class:`DcpCache` (pool and table), :class:`DcpWorkspace`
(:func:`persistent_scratch`, which peers write into, so it must not alias other
scoped VMEM, and :func:`scoped_scratch`) and :class:`DcpAttention` (``prime``
the first page DMAs early, ``attend`` later).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu
from jax.experimental.pallas import tpu as pltpu

PAGE_TOKENS = 256
LANES = 640  # latent 512 | rope 64 | zero 64
LATENT = 512
HEADS_PER_RANK = 3
NEG = -1e30  # finite "no tokens" log-sum-exp
MAX_ROWS = 8  # batch rows of an unchunked call; a larger batch runs in chunks (see _attend_chunked)
HOST_LANES = 8  # DCP ranks per host (rank = host * 8 + lane)


def chunk_layout(batch: int, *, chunk_rows: int | None = None) -> tuple[int, int]:
    """``(chunk rows, ring slots)`` of a chunked call (``batch > MAX_ROWS``):
    8-row chunks at B16/B32/B48/B64 (amortizing exchanges), else 4; ring
    slots 4 at B32, 3 for 8-row chunks, else 2
    (``persistent_scratch`` uses 4 for FP8 query packets). ``chunk_rows``
    overrides the width and keeps at least three slots for a staged combine."""
    wide = batch <= 16 or batch in (32, 48, 64) and not (batch == 64 and False)
    rows = chunk_rows if chunk_rows is not None else 8 if wide else 4
    ring = 4 if batch == 32 else 3 if wide or chunk_rows is not None else 2
    return rows, ring


GROUP = 32
SPAN = 4  # pages per step
BUFFERS = 4  # steps in flight


def page_plan(
    batch: int,
    sequence_rows: int = 1,
    cache_dtype=jnp.bfloat16,
    *,
    force_chunks=False,
    dsa=False,
) -> dict:
    """The decoder's page buffers for ``batch`` rows of ``heads`` heads per
    rank (``sequence_rows`` per sequence): ``span`` pages per step and
    ``buffers`` steps in flight, sized to fit VMEM. Up to four rows and plain
    decode: ``SPAN`` x ``BUFFERS`` (3 buffers chunked). Verifies above four
    rows: half the span, twice the buffers (4 at B64), 3/4 chunked. ``dsa`` (Kimi-K3.1's selection): verifies keep at most four
    buffers, three from 32 rows (its own per-step buffers take the VMEM)."""
    if dsa and sequence_rows > 1:
        plan = page_plan(batch, sequence_rows, cache_dtype, force_chunks=force_chunks)
        # The 32-row verify's (and 16 rows of eight-row sequences') decode VMEM fits
        # three steps in flight beside the indexer's buffers.
        return {
            **plan,
            "buffers": min(
                plan["buffers"],
                3 if batch >= 32 or (batch >= 16 and sequence_rows >= 8) else BUFFERS,
            ),
        }
    if batch <= 4:
        return {"span": SPAN, "buffers": BUFFERS}
    span = max(1, SPAN // 2)
    buffers = 4 if batch == 64 or (batch == 32 and False) else BUFFERS * SPAN // span
    return {
        "span": span,
        "buffers": buffers if not chunked(batch) else max(2, buffers * 3 // 4),
    }


MAX_GROUPS = 2  # row groups of a call (see packet_layout)


def packet_layout(batch: int) -> tuple[int, int]:
    """``(head slots, row groups)`` of a call with ``batch`` rows of ``heads``
    heads per rank. Head slots are the packet rows per rank and batch row.
    B2 runs two groups whose exchanges overlap the other group's attention
    (used at B2 only; above it the DMA count doubles); a group's packet slice
    must be a multiple of 8 rows unless it has 4-row slots, so B2 pads its
    three heads with a zero slot. Otherwise one group of a slot per head."""
    return (4, 2) if batch == 2 else (HEADS_PER_RANK, 1)


def owner_index(table):
    """This rank's page-owner index from a static per-mesh-position table
    (``table[p]`` for mesh position ``p``, e.g. its vLLM TP rank); None: the
    mesh position. Works in a kernel or at the XLA level."""
    rank = jax.lax.axis_index("tp")
    if table is None:
        return rank


@dataclasses.dataclass(frozen=True)
class DcpCache:
    """This rank's latent pages in HBM: ``pool_ref`` the per-MLA-layer tuple
    of vLLM's unified pools (``[blocks, 128, packing, 640]``, token ``t`` of a
    block at ``[t // packing, t % packing]``), picked by the traced layer index
    ``layer``. ``table_ref`` is the flat ``[rows * pages]`` int32 block table
    in SMEM (``pages`` entries per row), its entries the rank's local pages
    (see the module docstring).

    vLLM's pages hold stale bytes past a request's tokens and in lanes
    576:640 (freed blocks, KDA state that reads as NaN in bf16); the
    attention zeroes both before they reach the MXU."""

    pool_ref: Any
    table_ref: Any
    pages: int
    layer: Any = None
    # Which pages this rank holds: global page g is on the rank whose owner
    # index is g % GROUP. Default: its member index (mesh order); a P/D
    # decoder uses its vLLM TP rank (see owner_index), the order the KV
    # transfer's destination units follow.
    owner: Any = None
    group = GROUP  # the DCP group size (a class constant, not a field)

    @property
    def dtype(self):
        return self.pool_ref[0].dtype

    @property
    def page_tokens(self):
        ref = self.pool_ref[0]
        return ref.shape[-3] * ref.shape[-2]

    def start_page_copy(self, row, local, destination, semaphore):
        """Start the DMA of ``row``'s local page ``local``."""
        block = self.table_ref[row * self.pages + local]
        for index, ref in enumerate(self.pool_ref):

            @pl.when(self.layer == index)
            def start(ref=ref):
                tpu.make_async_copy(ref.at[block], destination, semaphore).start()

    def start_native_copies(self, row, locals_, destinations, semaphore):
        """Start the DMAs of ``row``'s local pages ``locals_`` into
        ``[page_tokens, 640]`` ``destinations`` (see ``native_pages``):
        each DMA retiles a pool block into the buffer's native tile. Its
        descriptor setup is not predicated, so the layer's pool is picked by
        one binary tree of branches for all the pages, not per pool."""
        blocks = [self.table_ref[row * self.pages + local] for local in locals_]

        def pick(first, end):
            if end - first == 1:
                for block, destination in zip(blocks, destinations):
                    tpu.make_async_copy(
                        self.pool_ref[first].at[block].reshape(self.page_tokens, LANES),
                        destination,
                        semaphore,
                    ).start()
                return
            middle = (first + end) // 2
            pl.when(self.layer < middle)(lambda: pick(first, middle))
            pl.when(self.layer >= middle)(lambda: pick(middle, end))

        pick(0, len(self.pool_ref))


@dataclasses.dataclass(frozen=True)
class DcpWorkspace:
    # Persistent: peers' remote copies land here.
    gathered: Any  # BF16 queries, or FP8 query/scale packets as uint8
    send: Any  # [G, slots B, 640] bf16
    receive: Any  # [2, G, slots B, 640] bf16
    gather_semaphores: (
        Any  # DMA [2 (send, receive), 2 (parity), MAX_GROUPS (row group)]
    )
    combine_semaphores: Any  # DMA [2, 2, MAX_GROUPS]
    # Scoped to one MLA invocation.
    queries: Any  # [B, head_rows, 640], cache dtype; head slots padded to 16
    pages: Any  # [buffers, span * page_rows, packing, 640], cache dtype
    page_semaphores: Any  # DMA [buffers]
    maximum: Any  # [B, head_rows, 1] f32 (per head slot)
    denominator: Any  # [B, head_rows, 1] f32
    accumulator: Any  # [B, head_rows, 512] f32
    own_rows: Any  # [slots B, 640] f32 (chunked calls: chunk_rows_shape)
    new_rows: Any  # [slots B, 640] f32 (chunked calls: chunk_rows_shape)
    merged: (
        Any  # chunked calls: chunk_rows_shape(512) merged outputs (else a placeholder)
    )
    lookup_bounds: Any
    lookup_counts: Any
    query_scale: Any  # [held, heads, 1] FP32 dequantization scale for FP8 Q


@dataclasses.dataclass(frozen=True)
class DcpSelection:
    """Kimi-K3.1's DSA selection for one DCP attention call (see
    ``dsa_dcp.IndexSelect``): each row attends only its selected tokens. A
    local token is selected when ``dsa_dcp.selected(key, position, tau[row],
    p_tie[row])``; each step's keys are read with its pages."""

    keys: Any  # HBM [B, key rows, 128] int32: row b's local page j at rows j * T / 128
    tau: Any  # SMEM [B] int32
    p_tie: Any  # SMEM [B] int32
    own: Any  # SMEM [B] int32: 1 when the row's own new token is selected
    key_buf: Any  # VMEM [buffers, sequence rows, span * T / 128, 128] int32
    key_semaphores: Any  # DMA [buffers]
    # SMEM [B * steps] int32 or None: 1 where row b's step (a sequence's
    # first row: any of its rows) holds a selected token. Other steps read
    # no pages and attend nothing.
    active: Any = None
    steps: int = 0


def selection_scratch(
    batch,
    span=SPAN,
    buffers=BUFFERS,
    page_tokens=PAGE_TOKENS,
    *,
    sequence_rows=1,
    cache_dtype=jnp.float8_e4m3fn,
):
    """``DcpSelection``'s step key buffers and semaphores (FP8 cache): one per
    page buffer, each a step's keys of a sequence's rows. Takes
    ``scoped_scratch``'s span and buffers (e.g. ``**page_plan(...)``)."""
    if cache_dtype == jnp.float8_e4m3fn and batch in (8, 16, 32, 48, 64):
        span = min(span, SPAN * PAGE_TOKENS // page_tokens)
    else:
        span = span * PAGE_TOKENS // page_tokens
    span = max(1, span)
    return (
        tpu.VMEM((buffers, sequence_rows, span * page_tokens // 128, 128), jnp.int32),
        tpu.SemaphoreType.DMA((buffers,)),
    )


def chunked(batch) -> bool:
    """Whether a call of ``batch`` rows runs as chunks of ``MAX_ROWS``."""
    return batch > MAX_ROWS


GROUPED_SPEC_SHAPES = (
    (4, 4),
    (8, 4),
    (8, 8),
    (16, 8),
    (32, 8),
    (32, 4),
    (64, 8),
    (64, 4),
) + tuple(tuple(int(v) for v in shape.split("x")) for shape in ())


def _exclusive_prefix(flags):
    """Exclusive running count of ``flags`` (int32 0/1 ``[rows, 128]``) in
    row-major order: a strictly upper-triangular matmul within each row (exact
    in FP32), then the earlier rows' totals carried down."""
    rows, lanes = flags.shape
    source = jax.lax.broadcasted_iota(jnp.int32, (lanes, lanes), 0)
    target = jax.lax.broadcasted_iota(jnp.int32, (lanes, lanes), 1)
    within = jax.lax.dot_general(
        flags.astype(jnp.bfloat16),
        (source < target).astype(jnp.bfloat16),
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.int32)
    totals = jnp.sum(flags, axis=1, keepdims=True)  # [rows, 1]
    carried, running = [], jnp.zeros((1, 1), jnp.int32)
    for row in range(rows):
        carried.append(jnp.broadcast_to(running, (1, lanes)))
        running = running + totals[row : row + 1]
    return within + jnp.concatenate(carried, axis=0)


def _grouped_spec(batch, sequence_rows):
    """Verifier shapes (rows per call, rows per sequence) supported by grouped
    FP8 QK/PV and query transport (DCP32, three heads per rank)."""
    return (batch, sequence_rows) in GROUPED_SPEC_SHAPES


def persistent_scratch(
    batch,
    *,
    cache_dtype=jnp.bfloat16,
    sequence_rows=1,
):
    # Send the receiver's identical FP8 operand and lossless FP32 scale.
    # Speculative attention retains full-precision owner queries for its
    # causal new-token fold.
    plain = sequence_rows == 1 and (batch in (32, 48, 64))
    query_dtype = (
        jnp.uint8
        if cache_dtype == jnp.float8_e4m3fn
        and (plain or _grouped_spec(batch, sequence_rows))
        else jnp.bfloat16
    )
    if chunked(batch):
        chunk, ring = chunk_layout(batch, chunk_rows=None)
        rows = packet_layout(batch)[0] * chunk
        return (
            tpu.VMEM((ring, GROUP, rows, LANES), query_dtype),
            tpu.VMEM((GROUP, rows, LANES), jnp.bfloat16),
            tpu.VMEM((ring, GROUP, rows, LANES), jnp.bfloat16),
            tpu.SemaphoreType.DMA((2, ring)),
            tpu.SemaphoreType.DMA((2, ring)),
        )
    rows = packet_layout(batch)[0] * batch
    return (
        tpu.VMEM((2, GROUP, rows, LANES), query_dtype),
        tpu.VMEM((GROUP, rows, LANES), jnp.bfloat16),
        tpu.VMEM((2, GROUP, rows, LANES), jnp.bfloat16),
        tpu.SemaphoreType.DMA((2, 2, MAX_GROUPS)),
        tpu.SemaphoreType.DMA((2, 2, MAX_GROUPS)),
    )


PERSISTENT_NAMES = (
    "dcp gathered queries",
    "dcp send packets",
    "dcp received packets",
    "dcp gather semaphores",
    "dcp combine semaphores",
)


def native_pages(
    batch, sequence_rows=1, cache_dtype=jnp.bfloat16, *, dsa=False
) -> bool:
    """Whether a call stages pages as ``[span * page_tokens, 640]`` in the
    MXU's native tile (retiled by the DMA) rather than as the pool's
    ``[span * 128, packing, 640]`` blocks, whose loads relayout every tile:
    (``dsa``: Kimi-K3.1's selection) the FP8 verifies of 8-row sequences at
    8 and 16 rows."""
    if (
        dsa
        and cache_dtype == jnp.float8_e4m3fn
        and (batch, sequence_rows) in ((8, 8), (16, 8))
    ):
        return True
    return False


def scoped_scratch(
    batch,
    span=SPAN,
    buffers=BUFFERS,
    cache_dtype=jnp.bfloat16,
    page_tokens=PAGE_TOKENS,
    *,
    sequence_rows=1,
    force_chunks=False,
    chunk_rows=None,
    native=None,
):
    """``native``: stage native pages (see ``native_pages``; None: as that
    picks them)."""
    rows = packet_layout(batch)[0] * batch
    tile = head_rows(batch)
    packing = 4 // jnp.dtype(cache_dtype).itemsize
    if cache_dtype == jnp.float8_e4m3fn and batch in (8, 16, 32, 48, 64):
        span = min(span, SPAN * PAGE_TOKENS // page_tokens)
    else:
        span = span * PAGE_TOKENS // page_tokens
    span = max(1, span)
    pages = (
        (buffers, span * page_tokens, LANES)
        if native
        else (buffers, span * page_tokens // packing, packing, LANES)
    )
    held = (
        chunk_layout(batch, chunk_rows=chunk_rows)[0] if chunked(batch) else batch
    )  # rows whose attention state is live at once
    return (
        tpu.VMEM((held, tile, LANES), cache_dtype),
        tpu.VMEM(pages, cache_dtype),
        tpu.SemaphoreType.DMA((buffers,)),
        tpu.VMEM((held, tile, 1), jnp.float32),
        tpu.VMEM((held, tile, 1), jnp.float32),
        tpu.VMEM((held, tile, LATENT), jnp.float32),
        *(
            (
                tpu.VMEM(
                    chunk_rows_shape(batch, LANES, chunk_rows=chunk_rows),
                    jnp.float32,
                ),
                tpu.VMEM(
                    chunk_rows_shape(batch, LANES, chunk_rows=chunk_rows),
                    jnp.float32,
                ),
                tpu.VMEM(
                    chunk_rows_shape(batch, LATENT, chunk_rows=chunk_rows),
                    jnp.float32,
                ),
            )
            if chunked(batch)
            else (
                tpu.VMEM((rows, LANES), jnp.float32),
                tpu.VMEM((rows, LANES), jnp.float32),
                tpu.VMEM((8, 128), jnp.float32),
            )
        ),
        tpu.SMEM((batch if batch in (32, 48, 64) else 1,), jnp.int32),
        tpu.SMEM((batch if batch in (32, 48, 64) else 1,), jnp.int32),
        tpu.VMEM((held, tile, 1), jnp.float32),
    )


def head_rows(batch):
    """Rows of a step's score tile: the group's head slots, rounded up to 16."""
    slots = packet_layout(batch)[0] * GROUP
    return -(-slots // 16) * 16


def chunk_rows_shape(batch, lanes, *, chunk_rows=None):
    """Chunked calls: per-chunk row buffers ``[chunks, rows padded to 8,
    lanes]`` (a chunk's packet rows, ``slots x chunk``, need not be a
    multiple of the f32 tile; chunks are indexed on the leading dim)."""
    chunk = chunk_layout(batch, chunk_rows=chunk_rows)[0]
    rows = packet_layout(batch)[0] * chunk
    return (batch // chunk, -(-rows // 8) * 8, lanes)


SCOPED_NAMES = (
    "dcp query columns",
    "dcp latent pages",
    "dcp page semaphores",
    "dcp maximum",
    "dcp denominator",
    "dcp accumulator",
    "dcp own rows",
    "dcp new rows",
    "dcp merged",
    "dcp lookup bounds",
    "dcp lookup counts",
    "dcp query scales",
)


class DcpAttention:
    """One DCP attention invocation for ``batch`` rows at ``position_ref``."""

    def __init__(
        self,
        cache: DcpCache,
        workspace: DcpWorkspace,
        position_ref,
        batch,
        *,
        probability_hilo=False,
        sequence_rows=1,
        chunk_rows=None,
        cache_verify_rows=False,
        selection: DcpSelection | None = None,
    ):
        if batch > MAX_ROWS:
            chunk_layout(batch, chunk_rows=chunk_rows)  # validates
        self.cache, self.ws, self.position_ref, self.batch = (
            cache,
            workspace,
            position_ref,
            batch,
        )
        # sequence_rows > 1 (speculative verify): each group of rows is one
        # sequence's consecutive tokens. All rows attend the pool below the
        # group's first position; its new tokens fold in causally after the merge.
        self.sequence_rows = sequence_rows
        self.chunk_rows = chunk_rows
        self.cache_verify_rows = cache_verify_rows
        self.slots, self.groups = packet_layout(batch)
        self.tile = workspace.queries.shape[1]  # score-tile rows (head_rows)
        self.buffers = workspace.pages.shape[0]
        self.page_tokens = cache.page_tokens
        self.fp8 = cache.dtype == jnp.float8_e4m3fn
        self.packing = 4 // jnp.dtype(cache.dtype).itemsize
        self.page_rows = self.page_tokens // self.packing
        self.native = workspace.pages.ndim == 3  # native_pages
        self.span = workspace.pages.shape[1] // (
            self.page_tokens if self.native else self.page_rows
        )
        self.probability_hilo = probability_hilo
        rank = jax.lax.axis_index("tp")
        self.member = rank % GROUP
        self.base = rank - self.member
        self.owner = self.member if cache.owner is None else cache.owner
        # Local pages per row: global pages below ceil(limit / page_tokens)
        # congruent to ``owner``, ``span`` per step; the rows' steps form one
        # flat sequence. Shared (whole sequences per row group): a sequence's
        # first row owns its steps and each step folds into all its rows.
        self.shared = sequence_rows > 1 and all(
            first % sequence_rows == 0 and end % sequence_rows == 0
            for first, end in self.row_groups()
        )
        self.counts, starts = [], [0]
        for b in range(batch):
            limit = self._limit(b) + (sequence_rows - 1 if cache_verify_rows else 0)
            needed = (limit + self.page_tokens - 1) // self.page_tokens
            count = jnp.maximum(needed - self.owner + GROUP - 1, 0) // GROUP
            self.counts.append(
                count if not self.shared or b % sequence_rows == 0 else 0
            )
            starts.append(starts[-1] + (self.counts[-1] + self.span - 1) // self.span)
        self.starts, self.total = starts, starts[-1]
        self.selection = selection

    def _limit(self, row):
        """Pool tokens ``row`` may see: those below its position, or below
        its sequence's first position (``sequence_rows > 1``); ``row`` may be
        traced."""
        if self.sequence_rows == 1:
            return self.position_ref[row]
        return self.position_ref[row // self.sequence_rows * self.sequence_rows]

    def _locate(self, step):
        row, first, count = 0, 0, self.counts[0]
        rows = range(1, self.batch)
        if self.shared and not isinstance(step, int):
            # A shared sequence's later rows own no steps (their starts are the
            # next sequence's), so a step below the total is in the last
            # sequence whose first row starts at or before it. (Static steps,
            # the primes', keep the full search: their local steps stay traced,
            # as the copies past a row's steps are never issued.)
            rows = range(self.sequence_rows, self.batch, self.sequence_rows)
        for b in rows:
            later = step >= self.starts[b]
            row = jnp.where(later, b, row)
            first = jnp.where(later, self.starts[b], first)
            count = jnp.where(later, self.counts[b], count)
        return row, step - first, count

    def _start_step(self, step):
        """The step's ``span`` page DMAs; pages past the row's last re-read its
        last page (masked by position)."""
        row, local_step, count = self._locate(step)
        if self.selection is not None and self.selection.active is not None:
            pl.when(self._active(row, local_step))(
                lambda: self._start_copies(step, row, local_step, count)
            )
            return
        self._start_copies(step, row, local_step, count)

    def _active(self, row, local_step):
        """Whether ``row``'s step ``local_step`` holds a selected token (always without a table)."""
        sel = self.selection
        return sel.active[row * sel.steps + local_step] != 0

    def _div(self, x, d):
        """``x // d`` for a static ``d`` (a
        power of two as an arithmetic shift, floor division for every int32)."""
        if d & (d - 1) == 0 and not isinstance(x, int):
            return x >> (d.bit_length() - 1)

    def _mod(self, x, d):
        """``x % d`` for a static ``d`` (``dcp_shift_scalars``: a power of two as
        a mask, the floor remainder for every int32)."""
        if d & (d - 1) == 0 and not isinstance(x, int):
            return x & (d - 1)

    def _slot(self, step):
        """Page buffer of step ``step`` (``dcp_shift_scalars``: steps are
        nonnegative, so a remainder needs no sign fixup)."""
        if isinstance(step, int):
            return step % self.buffers
        if self.buffers & (self.buffers - 1) == 0:
            return step & (self.buffers - 1)

    def _step_token(self, local_step, offset):
        """Global positions of a step's token offsets ``offset`` (int32)."""
        page = (
            local_step * self.span + self._div(offset, self.page_tokens)
        ) * GROUP + self.owner
        return page * self.page_tokens + self._mod(offset, self.page_tokens)

    def _start_copies(self, step, row, local_step, count):
        slot = self._slot(step)
        if self.selection is not None:
            sel = self.selection
            rows = sel.key_buf.shape[1]
            tpu.make_async_copy(
                sel.keys.at[
                    pl.ds(row, rows),
                    pl.ds(local_step * sel.key_buf.shape[2], sel.key_buf.shape[2]),
                ],
                sel.key_buf.at[slot],
                sel.key_semaphores.at[slot],
            ).start()
        if self.native:
            self.cache.start_native_copies(
                row,
                [
                    jnp.minimum(local_step * self.span + index, count - 1)
                    for index in range(self.span)
                ],
                [
                    self.ws.pages.at[
                        slot, pl.ds(index * self.page_tokens, self.page_tokens)
                    ]
                    for index in range(self.span)
                ],
                self.ws.page_semaphores.at[slot],
            )
            return
        for index in range(self.span):
            local = jnp.minimum(local_step * self.span + index, count - 1)
            self.cache.start_page_copy(
                row,
                local,
                self.ws.pages.at[slot, pl.ds(index * self.page_rows, self.page_rows)],
                self.ws.page_semaphores.at[slot],
            )

    def _wait_step(self, step):
        if self.selection is not None and self.selection.active is not None:
            row, local_step, _ = self._locate(step)
            active = self._active(row, local_step)
            pl.when(active)(lambda: self._wait_copies(step))
            # A skipped step loads nothing and its P.V still reads the slot (with
            # zero weights): a slot's first use in the layer may hold another scoped
            # region's bytes, which can read as NaN. Later uses hold loaded pages.
            pl.when(jnp.logical_not(active) & (step < self.buffers))(
                lambda: self._zero_slot(self._slot(step))
            )
            return

    def _zero_slot(self, slot):
        """Page slot ``slot`` zeroed (as 32-bit rows, a tile at a time)."""
        words = (
            self.ws.pages.bitcast(jnp.uint32).at[slot]
            if self.native
            else self.ws.pages.bitcast(jnp.uint32)
            .at[slot]
            .reshape(self.span * self.page_rows, LANES)
        )

        @pl.loop(0, words.shape[0] // 8)
        def _(t):
            words[pl.ds(pl.multiple_of(t * 8, 8), 8), :] = jnp.zeros(
                (8, words.shape[1]), jnp.uint32
            )

    def _wait_copies(self, step):
        slot = self._slot(step)
        tpu.make_async_copy(
            self.ws.pages.at[slot],
            self.ws.pages.at[slot],
            self.ws.page_semaphores.at[slot],
        ).wait()
        if self.selection is not None:
            buf = self.selection.key_buf.at[slot]
            tpu.make_async_copy(buf, buf, self.selection.key_semaphores.at[slot]).wait()

    def _selected(self, slot, local_step, row, r=0):
        """The step's selection mask ``[1, span * page_tokens]`` of row
        ``row + r`` (``r``: its index in a shared sequence's key buffer)."""
        from sglang_tpu.k3_programs.kimi_k3.kernels import dsa_dcp

        sel = self.selection
        keys = jnp.concatenate(
            [sel.key_buf[slot, r, pl.ds(i, 1), :] for i in range(sel.key_buf.shape[2])],
            axis=1,
        )  # [1, span * page_tokens]: tokens on lanes
        offset = jax.lax.broadcasted_iota(jnp.int32, keys.shape, 1)
        token = self._step_token(local_step, offset)
        mask = dsa_dcp.selected(keys, token, sel.tau[row + r], sel.p_tie[row + r])
        if (
            sel.active is not None
        ):  # a skipped step's buffers hold an earlier step's bytes
            mask = mask & self._active(row, local_step)
        return mask

    def _attend_step(self, step, base=0, *, interior=False):
        """One step of the local attention: wait for its pages, prefetch
        ahead, and fold the pages' scores into its row's running softmax
        (held at row - ``base``: the chunk's first row). ``interior``
        (static, ``_trimmed_steps``): a step before its row's last, every
        token visible -- no mask, no stale-token zeroing."""
        self._wait_step(step)

        @pl.when(step + self.buffers - 1 < self.total)
        def prefetch():
            self._start_step(step + self.buffers - 1)

        row, visible, load = self._step_pages(step, interior=interior)
        if self.cache_verify_rows:
            self._attend_cached_verify(step, row, load, base)
        elif self.shared and self.fp8 and _grouped_spec(self.batch, self.sequence_rows):
            pass

        else:
            self._fold_pages(load, visible, row - base)

    def _cache_verify_row(self, slot, local_step, row):
        position = self.position_ref[row]
        page = position // self.page_tokens
        local_page = page // GROUP - local_step * self.span

        @pl.when(
            (page % GROUP == self.owner) & (local_page >= 0) & (local_page < self.span)
        )
        def write():
            if chunked(self.batch):
                chunk = chunk_layout(self.batch, chunk_rows=self.chunk_rows)[0]
                latent = self.ws.new_rows[row // chunk, self.slots * (row % chunk)]
            else:
                latent = self.ws.new_rows[self.slots * row]
            offset = local_page * self.page_tokens + position % self.page_tokens
            tile_tokens = 8 * self.packing
            first = pl.multiple_of(offset // tile_tokens * 8, 8)
            words = (
                self.ws.pages.bitcast(jnp.uint32).at[slot]
                if self.native
                else self.ws.pages.bitcast(jnp.uint32)
                .at[slot]
                .reshape(self.span * self.page_rows, LANES)
            )
            block = pltpu.bitcast(words[pl.ds(first, 8)], self.cache.dtype)
            token = jax.lax.broadcasted_iota(jnp.int32, block.shape, 0)
            block = jnp.where(
                token == offset % tile_tokens,
                latent[None, :].astype(self.cache.dtype),
                block,
            )
            words[pl.ds(first, 8)] = pltpu.bitcast(block, jnp.uint32)

    def _attend_cached_verify(self, step, row, load, base):
        # Earlier verify tokens use the cache's FP8 QK/PV, like sequential decode.
        _, local_step, row_pages = self._locate(step)
        assert self.sequence_rows - 1 <= self.page_tokens  # the rows span <= 2 pages

        first_step, last_step = self._cached_row_steps(row)
        cached = (local_step == first_step) | (local_step == last_step)

        # Only the step holding the cached verify rows' pages writes them.
        @pl.when(cached)
        def cache_rows():
            @pl.loop(0, self.sequence_rows - 1)
            def cache(r):
                self._cache_verify_row(self._slot(step), local_step, row + r)

        offset = jax.lax.broadcasted_iota(
            jnp.int32, (1, self.span * self.page_tokens), 1
        )
        token = self._step_token(local_step, offset)
        slot = self._slot(step)
        if _grouped_spec(self.batch, self.sequence_rows):

            def dense():
                if self._compact_steps():
                    self._zero_step_pad_lanes(slot)
                for first in range(0, self.sequence_rows, 4):
                    row_visible = []
                    for i in range(4):
                        visible = token < self.position_ref[row] + first + i
                        if self.selection is not None:
                            visible = visible & self._selected(
                                slot, local_step, row, first + i
                            )
                        row_visible.append(visible)
                    score = self._group_scores_rows(
                        load, row_visible, row - base + first
                    )
                    self._group_fold(score, load, row - base + first, 4)
                    continue

            compact = 128
            masks = [
                self._selected_rows(slot, local_step, row, r)
                for r in range(self.sequence_rows)
            ]
            union = masks[0]
            for mask in masks[1:]:
                union = union | mask
            union = union.astype(jnp.int32)
            count = jnp.sum(union)
            take = (count > 0) & (count <= compact)
            window = getattr(self, "_window", None)
            capacity = window[0].shape[0]
            pl.when(take & (window[2][0] + compact > capacity))(
                lambda: self._flush_window(row - base)
            )
            # Gather tiers (32 / 64 / compact slots): the flush reserve stays at
            # ``compact`` so the window schedule (and every bit) is unchanged.
            low = 0
            for tier in [t for t in (32, 64) if t < compact] + [compact]:
                pl.when((count > low) & (count <= tier))(
                    lambda tier=tier: self._window_gather(
                        load, masks, union, count, tier
                    )
                )
                low = tier
            pl.when(count > compact)(dense)
            # ``_locate``'s count is the row's local pages: its last step folds the window.
            last_step = self._div(row_pages + self.span - 1, self.span) - 1
            pl.when(local_step == last_step)(lambda: self._flush_window(row - base))
        else:

            @pl.loop(0, self.sequence_rows)
            def query(r):
                visible = token < self.position_ref[row + r]
                if self.selection is not None:
                    visible = visible & self._selected(slot, local_step, row, r)
                self._fold_pages(load, visible, row - base + r)

    def _row_steps(self, row):
        """This rank's local steps holding the pages of sequence ``row``'s first
        and last cached verify rows (-1: another rank's page; local steps are
        nonnegative). A step holds position ``p`` when ``p``'s page is this
        owner's and ``local_step * span <= page // group < (local_step + 1)
        * span``, i.e. ``local_step == page // group // span`` (``in_step``)."""

        def holder(position):
            page = self._div(position, self.page_tokens)
            return jnp.where(
                self._mod(page, GROUP) == self.owner,
                self._div(self._div(page, GROUP), self.span),
                -1,
            )

        return (
            holder(self.position_ref[row]),
            holder(self.position_ref[row + self.sequence_rows - 2]),
        )

    def _cached_row_steps(self, row):
        """``_row_steps`` of the step's sequence ``row``: from the values found
        before the step loop (``_step_loop``) if it has them."""
        hoisted = getattr(self, "_hoisted_steps", None)
        _, steps = hoisted[0]
        for first, other in hoisted[1:]:
            steps = tuple(
                jnp.where(row == first, value, kept)
                for value, kept in zip(other, steps, strict=True)
            )
        return steps

    def _selected_rows(self, slot, local_step, row, r):
        """Verify row ``row + r``'s visible selected tokens of a step,
        ``[span * page_tokens / 128, 128]`` (tokens row-major, as the step's
        key buffer)."""
        from sglang_tpu.k3_programs.kimi_k3.kernels import dsa_dcp

        sel = self.selection
        keys = sel.key_buf[slot, r]
        offset = jax.lax.broadcasted_iota(
            jnp.int32, keys.shape, 0
        ) * 128 + jax.lax.broadcasted_iota(jnp.int32, keys.shape, 1)
        token = self._step_token(local_step, offset)
        mask = dsa_dcp.selected(keys, token, sel.tau[row + r], sel.p_tie[row + r])
        mask = mask & (token < self.position_ref[row] + r)
        if (
            sel.active is not None
        ):  # a skipped step's buffers hold an earlier step's bytes
            mask = mask & self._active(row, local_step)
        return mask

    def _gather_selected(self, load, masks, union, compact):
        """The step's selected tokens (``union``) gathered into ``compact``
        slots in token order: ``(tokens [compact, 640] cache dtype, one-hot
        [compact, W] BF16, the rows' masks [rows, W] BF16)``; slots past the
        count hold zeros."""
        key_rows = union.shape[0]

        def flat(x):  # [key rows, 128] -> [1, key rows * 128] (tokens on lanes)
            return jnp.concatenate([x[k : k + 1] for k in range(key_rows)], axis=1)

        number = flat(_exclusive_prefix(union))
        chosen = flat(union) != 0
        slot_id = jax.lax.broadcasted_iota(jnp.int32, (compact, 1), 0)
        one_hot = jnp.where((slot_id == number) & chosen, 1.0, 0.0)  # [compact, W]
        gathered = jax.lax.dot_general(
            one_hot.astype(self.cache.dtype),
            load(pl.ds(0, LANES)),
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )  # [compact, 640]
        tail = gathered[:, LATENT:]
        tail_lane = jax.lax.broadcasted_iota(jnp.int32, tail.shape, 1)
        gathered = jnp.concatenate(
            [gathered[:, :LATENT], jnp.where(tail_lane < 64, tail, 0.0)], axis=1
        ).astype(self.cache.dtype)
        row_masks = jnp.concatenate(
            [flat(mask.astype(jnp.int32)) for mask in masks], axis=0
        ).astype(jnp.bfloat16)  # [rows, W]
        return gathered, one_hot.astype(jnp.bfloat16), row_masks

    def _fold_slots(self, slot_load, slot_visible, held):
        """Grouped QK / fold of gathered slots (``slot_load(lanes)``) with the
        rows' slot masks ``slot_visible`` [rows, slots] (1.0 visible)."""
        for first in range(0, self.sequence_rows, 4):
            score = self._group_scores_rows(
                slot_load,
                [slot_visible[first + i : first + i + 1] > 0.5 for i in range(4)],
                held + first,
            )
            self._group_fold(score, slot_load, held + first, 4)
        return

    def _window_gather(self, load, masks, union, count, compact):
        """Append a compact step's gathered tokens to the window at its fill
        (32-slot aligned) and their rows' masks; the fill advances by the
        count rounded up to 32."""
        tokens, visible, fill = self._window
        gathered, one_hot, row_masks = self._gather_selected(
            load, masks, union, compact
        )
        at = pl.multiple_of(fill[0], 32)
        tokens[pl.ds(at, compact), :] = gathered
        visible[pl.ds(at, compact), :] = jax.lax.dot_general(
            one_hot,
            row_masks,
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )  # [compact, rows]
        fill[0] = fill[0] + self._div(count + 31, 32) * 32

    def _flush_window(self, held):
        """Fold the window's slots into row ``held``'s state and empty it."""
        tokens, visible, fill = self._window

        @pl.when(fill[0] > 0)
        def fold():
            def window_load(lanes, tokens_=None):
                assert tokens_ is None
                return tokens[:, lanes]

            self._fold_slots(window_load, jnp.transpose(visible[...]), held)
            visible[...] = jnp.zeros(visible.shape, visible.dtype)
            fill[0] = jnp.int32(0)

    def _step_loop(self, first, end, base=0):
        """The attention's step loop; compact grouped verifies run it inside a
        scoped window of gathered tokens (zeroed: an unused slot must hold a
        finite value for P V)."""
        window = 512
        if self.batch >= 16:  # VMEM: the 16-row verifies sit within ~1 MiB of the limit
            window //= 2
        if window:
            window = max(window, 128)  # a step's slots always fit
        if self.cache_verify_rows:
            # The steps holding each sequence's cached verify rows, once a call
            # (or chunk) rather than from the positions every step.
            rows = (
                chunk_layout(self.batch, chunk_rows=self.chunk_rows)[0]
                if chunked(self.batch)
                else self.batch
            )
            self._hoisted_steps = [
                (base + j, self._row_steps(base + j))
                for j in range(0, rows, self.sequence_rows)
            ]
        if not (
            window
            and self.cache_verify_rows
            and _grouped_spec(self.batch, self.sequence_rows)
        ):
            pl.loop(first, end)(lambda step: self._attend_step(step, base=base))
            self._hoisted_steps = None
            return

        def run(tokens, visible, fill):
            tokens[...] = jnp.zeros(tokens.shape, tokens.dtype)
            visible[...] = jnp.zeros(visible.shape, visible.dtype)
            fill[0] = jnp.int32(0)
            self._window = (tokens, visible, fill)
            pl.loop(first, end)(lambda step: self._attend_step(step, base=base))
            self._window = None

        pl.run_scoped(
            run,
            tpu.VMEM((window, LANES), self.cache.dtype),
            tpu.VMEM((window, self.sequence_rows), jnp.float32),
            tpu.SMEM((1,), jnp.int32),
        )
        self._hoisted_steps = None

    def _step_pages(self, step, *, interior=False):
        """Step ``step``'s row, the mask of its visible tokens and a reader of
        its pages (their stale bytes zeroed first). ``interior`` (static): a
        step whose tokens are all visible -- only lanes 576:640 are zeroed,
        and the mask is None."""
        row, local_step, _ = self._locate(step)
        offset = jax.lax.broadcasted_iota(
            jnp.int32, (1, self.span * self.page_tokens), 1
        )  # tokens on lanes
        token = self._step_token(local_step, offset)
        visible = token < self._limit(row)
        slot = self._slot(step)
        if self.selection is not None and not self.shared:
            visible = visible & self._selected(slot, local_step, row)
        self._clean_step(slot, row, local_step, pad=not self._compact_steps())
        return row, visible, self._pages(slot)

    def _compact_steps(self):
        return bool(
            self.cache_verify_rows
            and 128
            and _grouped_spec(self.batch, self.sequence_rows)
        )

    def _pages(self, slot):
        """``load(lanes, tokens=None)``: buffer ``slot``'s pages in the cache
        dtype (``tokens``, a range of them: native buffers only)."""
        if self.native:

            def native(lanes, tokens=None):
                return self.ws.pages[
                    slot, slice(None) if tokens is None else tokens, lanes
                ]

            return native
        words = (
            self.ws.pages.bitcast(jnp.uint32)
            .at[slot]
            .reshape(self.span * self.page_rows, LANES)
        )

        def packed(lanes, tokens=None):
            assert tokens is None, "token ranges need native pages"
            return pltpu.bitcast(words[:, lanes], self.cache.dtype)

        return packed

    def _attend_range(self, first, end, base):
        # FP8-query plain decode at B32/B64: rows with a partial last step fold
        # its 1 .. span - 1 pages with static tail shapes.
        if (
            self.sequence_rows != 1
            or self.batch not in (32, 48, 64)
            or self.ws.gathered.dtype != jnp.uint8
            or self.span != 2
        ):
            return self._attend_pipeline(first, end, base)

        # Branch once per chunk so QK/PV shapes in the page loop stay static.

    def _attend_pipeline(self, first, end, base, *, peel=False):
        """Steps ``first .. end - 1`` of a chunk whose state rows start at row
        ``base``. Plain decode pipelines them: step s + 1's scores are issued
        before step s's softmax and P V, so the next QK overlaps them, and a
        step's buffer is refilled only after its P V. Normally the last step
        recomputes its own scores (unused), avoiding a branch before QK.
        ``peel`` is static: the split-tail path finishes PV outside the loop
        instead, before issuing the separate half-width QK/PV."""
        if self.sequence_rows > 1:
            self._step_loop(first, end, base)
            return

    def _store_query(self, held, query):
        """Quantize once per query, outside the streamed page loop.

        Scale each absorbed head independently; its latent/RoPE columns share
        one scale, so the QK dot needs only one FP32 multiply per score row.
        Padding heads are zero and get scale one. KV uses scale one.
        """
        maximum = jnp.max(jnp.abs(query), axis=1, keepdims=True)
        scale = jnp.where(maximum > 0, maximum / 448.0, 1.0)
        self.ws.queries[held] = (query / scale).astype(jnp.float8_e4m3fn)
        self.ws.query_scale[held] = scale

    def _group_scores_rows(self, load, row_visible, held):
        """``_group_scores`` of ``len(row_visible)`` queries whose masks are
        rows (``[1, tokens]`` each): query ``i``'s mask applies to its own
        ``tile``-row block of the grouped scores (the same masked scores as a
        ``[count tile, tokens]`` mask)."""
        count, tile = len(row_visible), self.tile
        query = jnp.concatenate(
            [self.ws.queries[held + i] for i in range(count)], axis=0
        )
        scales = jnp.concatenate(
            [self.ws.query_scale[held + i] for i in range(count)], axis=0
        )
        latent = load(pl.ds(0, LANES))
        score = (
            jax.lax.dot_general(
                query,
                latent,
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            * scales
        )
        return jnp.concatenate(
            [
                jnp.where(row_visible[i], score[i * tile : (i + 1) * tile], -jnp.inf)
                for i in range(count)
            ],
            axis=0,
        )

    def _group_fold(self, score, load, held, count):
        """Fold grouped PV back into each query's own online state (under
        ``_trimmed_steps`` the accumulator keeps 256 times the products)."""
        ws = self.ws
        previous = jnp.concatenate([ws.maximum[held + i] for i in range(count)], axis=0)
        new_maximum = jnp.maximum(previous, jnp.max(score, axis=1, keepdims=True))
        base = self._safe_maximum(new_maximum)
        scale = jnp.exp(previous - base)
        probabilities = jnp.exp(score - base)
        totals = jnp.sum(probabilities, axis=1, keepdims=True)
        high = (probabilities * 256).astype(jnp.float8_e4m3fn)
        values = load(pl.ds(0, LATENT))
        weighted = jax.lax.dot_general(
            high, values, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        weighted = weighted * (1.0 / 256)
        for i in range(count):
            rows = slice(i * self.tile, (i + 1) * self.tile)
            ws.denominator[held + i] = (
                ws.denominator[held + i] * scale[rows] + totals[rows]
            )
            ws.maximum[held + i] = new_maximum[rows]
            ws.accumulator[held + i] = (
                ws.accumulator[held + i] * scale[rows] + weighted[rows]
            )

    def _safe_maximum(self, maximum):
        """The softmax shift: with a selection a row may have seen no token
        yet (maximum -inf), whose exponentials must be 0, not NaN."""
        return jnp.where(maximum == -jnp.inf, 0.0, maximum)

    def _own_column(self, first, rows_per_batch_row, count):
        """``[slots count, 1]`` 1.0 where batch row ``first + j``'s own new
        token is selected (packet rows ``slots j ..``); ``first`` may be traced."""
        rows = rows_per_batch_row * count
        index = jax.lax.broadcasted_iota(jnp.int32, (rows, 1), 0) // rows_per_batch_row
        column = jnp.zeros((rows, 1), jnp.float32)
        for j in range(count):
            column = jnp.where(
                index == j, self.selection.own[first + j].astype(jnp.float32), column
            )
        return column

    def _fold_pages(self, load, visible, held):
        """Fold a step's pages (``load(lanes)`` reads them) into the running
        softmax of state row ``held``."""
        self._fold_scores(self._scores(load, visible, held), load, held)

    def _scores(self, load, visible, held, *, tail_tokens=0):
        """State row ``held``'s masked scores of a step's pages."""
        # Heads-major (flash-attention layout): scores [head_rows head slots,
        # span * page_tokens tokens] = Q C^T, so the probabilities feed P V as is.
        latent = load(pl.ds(0, LANES))
        score = jax.lax.dot_general(
            self.ws.queries[held],
            latent,
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        if self.fp8:
            score = score * self.ws.query_scale[held]
        return jnp.where(visible, score, -jnp.inf)

    def _fold_scores(self, score, load, held, *, tail_tokens=0):
        """Fold a step's ``score`` into the running softmax of state row
        ``held``; the values are loaded after the softmax (a load, not a
        live 320-vreg value across it)."""
        self._fold_part(score, lambda: load(pl.ds(0, LATENT)), held, tail_tokens)

    def _fold_part(self, score, values, held, tail_tokens=0):
        """``_fold_scores`` of one fold; ``values()`` loads its values."""
        ws = self.ws
        previous = ws.maximum[held]  # [head_rows, 1]
        new_maximum = jnp.maximum(previous, jnp.max(score, axis=1, keepdims=True))
        base = self._safe_maximum(new_maximum)
        scale = jnp.exp(previous - base)
        probabilities = jnp.exp(score - base)  # [head_rows, span * page_tokens]
        ws.denominator[held] = ws.denominator[held] * scale + jnp.sum(
            probabilities, axis=1, keepdims=True
        )
        ws.maximum[held] = new_maximum
        # Keep FP32 probabilities for the denominator; use scaled E4M3 for PV.
        high = (
            (probabilities * 256).astype(jnp.float8_e4m3fn)
            if self.fp8
            else probabilities.astype(jnp.bfloat16)
        )
        values = values()
        weighted = jax.lax.dot_general(
            high, values, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        if self.fp8:
            weighted = weighted * (1.0 / 256)
        ws.accumulator[held] = ws.accumulator[held] * scale + weighted

    def _clean_step(self, slot, row, local_step, tokens=None, end=None, pad=True):
        """A step's pages as 32-bit rows ``[span * page_rows, 640]`` (a word
        packs ``packing`` tokens), with vLLM's stale bytes zeroed in place:
        lanes 576:640 of every token and every token at or past the row's
        limit (a step's visible offsets are a prefix). Stores into the buffer,
        not a masked copy of the whole tile as a value (which spills).
        ``tokens`` (static) and ``end`` (traced, at most ``tokens``) bound the
        zeroing to the tokens a tail reads."""
        ws, rows = self.ws, tokens or self.span * self.page_tokens
        words = (
            ws.pages.bitcast(jnp.uint32).at[slot]
            if self.native
            else ws.pages.bitcast(jnp.uint32)
            .at[slot]
            .reshape(self.span * self.page_rows, LANES)
        )
        if pad:
            self._zero_pad_lanes(words, rows, tokens)
        return self._zero_invisible(words, rows, row, local_step, end)

    def _zero_step_pad_lanes(self, slot):
        """A dense step among compact ones zeroes its pages' lanes 576:640
        itself (compact steps skip it: their gathered tiles are zeroed), as
        does an interior step of ``_trimmed_steps`` (its only stale bytes)."""
        self._zero_pad_lanes(self._slot_words(slot), self.span * self.page_tokens)

    def _slot_words(self, slot):
        ws = self.ws
        return (
            ws.pages.bitcast(jnp.uint32).at[slot]
            if self.native
            else ws.pages.bitcast(jnp.uint32)
            .at[slot]
            .reshape(self.span * self.page_rows, LANES)
        )

    def _zero_pad_lanes(self, words, rows, tokens=None):
        if self.batch in (16, 32, 48, 64) or (self.batch, self.sequence_rows) == (8, 1):
            pad_shape = (rows // self.packing, LANES - LATENT)
            pad_lane = jax.lax.broadcasted_iota(jnp.int32, pad_shape, 1)
            tpu.store(
                words.at[:, pl.ds(LATENT, LANES - LATENT)]
                if tokens is None
                else words.at[
                    pl.ds(0, rows // self.packing), pl.ds(LATENT, LANES - LATENT)
                ],
                jnp.zeros(pad_shape, jnp.uint32),
                mask=pad_lane >= 64,
            )
        else:
            pad = words[
                :, pl.ds(LATENT, LANES - LATENT)
            ]  # a word's two tokens share its lane
            pad_lane = jax.lax.broadcasted_iota(jnp.int32, pad.shape, 1)
            words[:, pl.ds(LATENT, LANES - LATENT)] = jnp.where(
                pad_lane < 64, pad, jnp.zeros((), pad.dtype)
            )

    def _zero_invisible(self, words, rows, row, local_step, end):
        limit = self._limit(row)
        cut = 0  # visible offsets
        for k in range(rows // self.page_tokens):
            first_token = (
                (local_step * self.span + k) * GROUP + self.owner
            ) * self.page_tokens
            cut = cut + jnp.clip(limit - first_token, 0, self.page_tokens)
        tile_tokens = 8 * self.packing
        tile = cut // tile_tokens  # one native eight-word-row tile

        @pl.when(tile < rows // tile_tokens)
        def boundary():  # the tile holding the cut
            at = pl.ds(pl.multiple_of(tile * 8, 8), 8)
            block = pltpu.bitcast(words[at, :], self.cache.dtype)
            offset = tile * tile_tokens + jax.lax.broadcasted_iota(
                jnp.int32, block.shape, 0
            )
            words[at, :] = pltpu.bitcast(
                jnp.where(offset < cut, block, jnp.zeros((), block.dtype)), jnp.uint32
            )

        @pl.loop(tile + 1, (rows if end is None else end) // tile_tokens)
        def invisible(t):
            words[pl.ds(pl.multiple_of(t * 8, 8), 8), :] = jnp.zeros(
                (8, LANES), jnp.uint32
            )

        return words

    def _pack_partials(self, first, end, base=0):
        """Rows ``first..end``: normalized outputs and log-sum-exps into each
        peer's send packet (BF16; the lse as a high and a low part); state
        and packet rows are relative to ``base``."""
        ws, group = self.ws, GROUP
        lses = {}
        for b in range(first, end):
            held = b - base
            total_weight = ws.denominator[held]  # [head_rows, 1]
            row_maximum = ws.maximum[held]
            has = total_weight > 0
            accumulator = ws.accumulator[held]
            normalized = jnp.where(
                has, accumulator / jnp.where(has, total_weight, 1.0), 0.0
            )
            lse = jnp.where(
                has, row_maximum + jnp.log(jnp.where(has, total_weight, 1.0)), NEG
            )
            target = pl.ds(self.slots * held, self.slots)
            lse_high = lse.astype(jnp.bfloat16).astype(jnp.float32)
            lane = jax.lax.broadcasted_iota(
                jnp.int32, (lse.shape[0], LANES - LATENT), 1
            )
            lse_lanes = jnp.where(
                lane == 0, lse_high, jnp.where(lane == 1, lse - lse_high, 0.0)
            )
            lses[held] = (lse_high, lse - lse_high)
            for peer in range(group):
                heads_of_peer = slice(self.slots * peer, self.slots * (peer + 1))
                ws.send[peer, target, :] = jnp.concatenate(
                    (normalized[heads_of_peer], lse_lanes[heads_of_peer]), axis=1
                ).astype(jnp.bfloat16)

    def _combine_lanes(self):
        return pl.ds(0, LANES)

    def prime(self):
        """Issue the first page DMAs (call as early as the positions allow)."""
        if self.native and self.cache_verify_rows:
            # Native verify pages: a step's
            # copies pick the layer's pool by a tree of branches, so the
            # primed steps share one copy of it (a loop) rather than one each.
            pl.loop(0, jnp.minimum(self.buffers - 1, self.total))(self._start_step)
            return
        for step in range(self.buffers - 1):

            @pl.when(step < self.total)
            def prime(step=step):
                self._start_step(step)

    def prime_keys(self):
        """The selection's key copies of the first steps, whose pages an
        earlier selection-free attention of the same rows primed (every step
        active: the DSA's dense regime)."""
        sel = self.selection
        for step in range(self.buffers - 1):

            @pl.when(step < self.total)
            def prime(step=step):
                row, local_step, _ = self._locate(step)
                slot = step % self.buffers
                tpu.make_async_copy(
                    sel.keys.at[
                        pl.ds(row, sel.key_buf.shape[1]),
                        pl.ds(local_step * sel.key_buf.shape[2], sel.key_buf.shape[2]),
                    ],
                    sel.key_buf.at[slot],
                    sel.key_semaphores.at[slot],
                ).start()

    def row_groups(self):
        """``[(first row, end row)]``: the batch in ``packet_layout``'s groups."""
        groups = self.groups
        bounds = [self.batch * g // groups for g in range(groups + 1)]
        return [(bounds[g], bounds[g + 1]) for g in range(groups)]

    def send_queries(self, queries, new_latents, parity):
        """PROTOTYPE: ``attend``'s step 1 on its own -- stage the rows' own
        queries and new latents, pack this rank's query slot and start the
        remote copies to every peer -- so it can run early (e.g. right after
        the indexer's own query gather, under its scoring); ``attend`` then
        runs with ``queries_sent=True`` on the same workspace."""
        self.pack_queries(queries, new_latents, parity)
        self.start_query_sends(parity)

    def pack_queries(self, queries, new_latents, parity):
        """``send_queries`` without its remote copies: the rows' own queries
        and new latents staged and this rank's query slot packed;
        ``start_query_sends`` sends the slot later."""
        ws, member, batch = self.ws, self.member, self.batch
        ws.own_rows[...] = jnp.zeros(ws.own_rows.shape, jnp.float32)
        ws.new_rows[...] = jnp.zeros(ws.new_rows.shape, jnp.float32)
        for b in range(batch):
            ws.own_rows[pl.ds(self.slots * b, HEADS_PER_RANK), :] = queries[b]
            ws.new_rows[pl.ds(self.slots * b, HEADS_PER_RANK), :] = jnp.broadcast_to(
                new_latents[b][None, :], (HEADS_PER_RANK, LANES)
            )
        ws.gathered[parity, member] = (
            _pack_fp8_query(ws.own_rows[...])
            if ws.gathered.dtype == jnp.uint8
            else ws.own_rows[...].astype(jnp.bfloat16)
        )

    def query_relay(self):
        """The query gather in two stages
        (one row group, the 32-rank group of four hosts): ``start_query_sends``
        sends this rank's slot to its lane on the three other hosts, then
        ``relay_queries`` forwards the lane's four slots to the host's seven
        other lanes. Every slot crosses to each other host once instead of
        to each of its eight ranks (``query_relay_applies``)."""
        return query_relay_applies(self.batch)

    def _relay_copy(self, parity, slot, peer, receive):
        ws = self.ws
        rows = pl.ds(0, self.slots * self.batch)
        return tpu.make_async_remote_copy(
            ws.gathered.at[parity, slot, rows],
            ws.gathered.at[parity, slot, rows],
            ws.gather_semaphores.at[0, parity, 0],
            # Stage one lands on row group 1's receive semaphore (free with
            # one row group): stage two's bytes must not count toward it.
            ws.gather_semaphores.at[1, parity, receive],
            device_id=(self.base + peer,),
            device_id_type=pl.DeviceIdType.MESH,
        )

    def relay_queries(self, parity):
        """``query_relay``'s second stage: once the three slots of this lane
        from the other hosts have landed, the lane's four slots go to the
        host's seven other lanes (28 copies, all within the host)."""
        ws, member = self.ws, self.member
        lane, host = member % HOST_LANES, member // HOST_LANES
        landed = ws.gathered.at[parity, pl.ds(0, 3), pl.ds(0, self.slots * self.batch)]
        tpu.make_async_copy(
            landed, landed, ws.gather_semaphores.at[1, parity, 1]
        ).wait()
        for offset in range(1, HOST_LANES):
            peer = host * HOST_LANES + (lane ^ offset)
            for source in range(4):
                self._relay_copy(parity, source * HOST_LANES + lane, peer, 0).start()

    def start_query_sends(self, parity):
        """``send_queries``' remote copies of the slot ``pack_queries`` packed."""
        ws, group, member, base = self.ws, GROUP, self.member, self.base
        if self.query_relay():  # stage one: this lane on the other hosts
            lane, host = member % HOST_LANES, member // HOST_LANES
            for offset in range(1, 4):
                self._relay_copy(
                    parity, member, (host ^ offset) * HOST_LANES + lane, 1
                ).start()
            return
        groups = self.row_groups()

        def rows_of(g):
            first, end = groups[g]
            return pl.ds(self.slots * first, self.slots * (end - first))

        for g in range(len(groups)):
            for peer in range(group):

                @pl.when(peer != member)
                def send_query(peer=peer, g=g):
                    tpu.make_async_remote_copy(
                        ws.gathered.at[parity, member, rows_of(g)],
                        ws.gathered.at[parity, member, rows_of(g)],
                        ws.gather_semaphores.at[0, parity, g],
                        ws.gather_semaphores.at[1, parity, g],
                        device_id=(base + peer,),
                        device_id_type=pl.DeviceIdType.MESH,
                    ).start()

    # Pair combine: members 2k and 2k + 1 are
    # the two cores of a chip. Stage one: each core sends its mate the packets
    # of the owners of the mate's parity (owner 2j + p into the mate's receive
    # slot G/2 + j) and merges the two partials of each owner of its own
    # parity. Stage two: owner 2j + p gets that merged partial in slot k, the
    # sending chip, and merges G/2. Stage one waits on row group 1's combine
    # semaphores (free with one row group): stage two's bytes must not count
    # toward it. Stage two's packets carry their log-sum-exps in two
    # lane-major rows (_merge_pair_lse_rows) and move without the zero lanes
    # (_stage_two_parts).

    def _pair_combine(self, keys):
        """Whether ``attend`` combines in two stages: one row group of three
        heads a rank, packets with their log-sum-exps in lanes 512:514."""
        return self.groups == 1 and keys is None

    def _stage_two_parts(self, rows):
        """``(rows, lanes)`` of the parts of a stage-two packet (``rows`` of
        the call's one row group) that cross chips: its latent lanes and its
        two lse rows, each part a copy on the same semaphores."""
        return (
            (rows, pl.ds(0, LATENT)),
            (pl.ds(rows.start, 2), pl.ds(LATENT, LANES - LATENT)),
        )

    def _pair_swap(self, parity, rows):
        """Stage one's sends: the mate's owners' packets, on-chip."""
        ws, half, lanes = self.ws, GROUP // 2, self._combine_lanes()
        mate = self.member ^ 1
        for j in range(half):
            tpu.make_async_remote_copy(
                ws.send.at[2 * j + mate % 2, rows, lanes],
                ws.receive.at[parity, half + j, rows, lanes],
                ws.combine_semaphores.at[0, parity, 1],
                ws.combine_semaphores.at[1, parity, 1],
                device_id=(self.base + mate,),
                device_id_type=pl.DeviceIdType.MESH,
            ).start()

    def _pair_send(self, parity, rows):
        """Stage one's merges, each owner's merged partial sent as soon as it
        is ready (a rolled loop: the merges run under stage two's flight).
        Chip k starts at owner k + 1, so an owner takes one chip's packet at a
        time; its own partial is merged last, into its slot."""
        ws, half, lanes = self.ws, GROUP // 2, self._combine_lanes()
        own_parity, chip = self.member % 2, self.member // 2
        mates = ws.receive.at[parity, pl.ds(half, half), rows, lanes]
        tpu.make_async_copy(mates, mates, ws.combine_semaphores.at[1, parity, 1]).wait()

        def merge(j):
            index = 2 * j + own_parity  # the owner
            first = ws.send[index, rows, :]
            second = ws.receive[parity, half + j, rows, :]
            outputs, lse_rows = _merge_pair_lse_rows(first, second)
            ws.send[index, rows, :LATENT] = outputs
            ws.send[index, pl.ds(rows.start, 2), LATENT:] = lse_rows
            return index

        @pl.loop(1, half)
        def merge_and_send(i):
            index = merge((chip + i) % half)
            for part_rows, part_lanes in self._stage_two_parts(rows):
                tpu.make_async_remote_copy(
                    ws.send.at[index, part_rows, part_lanes],
                    ws.receive.at[parity, chip, part_rows, part_lanes],
                    ws.combine_semaphores.at[0, parity, 0],
                    ws.combine_semaphores.at[1, parity, 0],
                    device_id=(self.base + index,),
                    device_id_type=pl.DeviceIdType.MESH,
                ).start()

        merge(chip)
        ws.receive[parity, chip, rows] = ws.send[self.member, rows]

    def _pair_wait(self, parity, rows):
        """Both stages' sends have left; the other chips' G/2 - 1 merged
        partials have arrived."""
        ws, half, lanes = self.ws, GROUP // 2, self._combine_lanes()
        swapped = ws.receive.at[parity, pl.ds(half, half), rows, lanes]
        tpu.make_async_copy(
            swapped, swapped, ws.combine_semaphores.at[0, parity, 1]
        ).wait()
        chips = pl.ds(0, half - 1)  # G/2 - 1 slots: the waits count bytes
        for semaphore in (
            ws.combine_semaphores.at[0, parity, 0],
            ws.combine_semaphores.at[1, parity, 0],
        ):
            for part_rows, part_lanes in self._stage_two_parts(rows):
                others = ws.receive.at[parity, chips, part_rows, part_lanes]
                tpu.make_async_copy(others, others, semaphore).wait()

    def _reset_state(self):
        """The rows' online softmax state before the local attention."""
        ws = self.ws
        ws.maximum[...] = jnp.full(ws.maximum.shape, -jnp.inf, jnp.float32)
        ws.denominator[...] = jnp.zeros(ws.denominator.shape, jnp.float32)
        ws.accumulator[...] = jnp.zeros(ws.accumulator.shape, jnp.float32)

    def _wait_gather(self, parity, g):
        """Row group ``g``'s query gather: this rank's sends left, the peers'
        queries arrived."""
        ws, group = self.ws, GROUP
        first, end = self.row_groups()[g]
        rows = pl.ds(self.slots * first, self.slots * (end - first))
        others = ws.gathered.at[parity, pl.ds(0, group - 1), rows]
        # query_relay: the 31 sends of both stages, the second stage's 28
        # receives (relay_queries waited for the first stage's three).
        received = (
            ws.gathered.at[parity, pl.ds(0, group - 4), rows]
            if self.query_relay()
            else others
        )
        tpu.make_async_copy(
            others, others, ws.gather_semaphores.at[0, parity, g]
        ).wait()
        tpu.make_async_copy(
            received, received, ws.gather_semaphores.at[1, parity, g]
        ).wait()

    def _unpack_queries(self, parity, first, end):
        """Rows ``first .. end``'s gathered queries into the score tiles."""
        ws, heads = self.ws, GROUP * self.slots
        for b in range(first, end):
            # [G, slots, 640] -> [slots G, 640] (slot `slots` d + h is member
            # d's head h), padded to the tile's rows.
            gathered = ws.gathered[
                parity, :, pl.ds(self.slots * b, self.slots), :
            ].reshape(heads, LANES)
            padding = ((0, self.tile - heads), (0, 0))
            if ws.gathered.dtype == jnp.uint8:
                query, scale = _unpack_fp8_query(gathered)
                ws.queries[b] = jnp.pad(query, padding)
                ws.query_scale[b] = jnp.pad(scale, padding, constant_values=1)
            else:
                self._store_query(b, jnp.pad(gathered.astype(jnp.float32), padding))

    def stage_queries(self, parity):
        """``attend``'s prologue ahead of it, once ``send_queries`` has sent
        this rank's queries (inside
        the selection's exchange wait): the state reset, every row group's
        gather wait and query unpack. ``attend`` then runs with
        ``queries_sent=True, queries_staged=True`` on the same workspace;
        nothing else writes these buffers in between."""
        if chunked(self.batch):
            pass
        self._reset_state()
        for g, (first, end) in enumerate(self.row_groups()):
            self._wait_gather(parity, g)
            self._unpack_queries(parity, first, end)

    def attend(
        self,
        queries,
        new_latents,
        parity,
        between: Callable[[], None] | None = None,
        *,
        keys=None,
        key_valid=None,
        queries_sent=False,
        queries_staged=False,
        while_combining: Callable[[], None] | None = None,
        before_merge: Callable[[], None] | None = None,
    ):
        """``queries`` [B, heads, 640] FP32 absorbed (scale folded in),
        ``new_latents`` [B, 640] FP32, ``parity`` alternating per invocation
        (MLA layer). ``between`` runs while the query gather is in flight,
        ``before_merge`` once this rank's partials have left, before the
        combine is awaited (e.g. writing ``keys``; calls that merge only
        after their last chunk).
        Returns the merged latent-space output [B, heads, 512] FP32.

        ``keys`` / ``key_valid`` (``sequence_rows > 1`` only) replace the
        sequences' causal new tokens: sequence ``s``'s rows all attend its
        ``K`` new keys ``keys[s]`` ([sequences, K, 640] FP32 values, every
        rank holding all of them) where ``key_valid[s]`` ([sequences, 1, K]
        int32) is nonzero (``new_latents`` is then unused). A row sees at
        least one valid key.

        ``queries_staged`` (with ``queries_sent``): ``stage_queries`` already
        waited for the gather, unpacked the queries and reset the state.

        The rows run in groups (``row_groups``): every group's queries go out
        first; then per group, in order, its gather is awaited, its pages
        attended and its partials sent -- so a group's local attention runs
        while the next group's queries and the previous group's partials are
        in flight -- and the merge follows the last combine."""
        if chunked(self.batch):
            return self._attend_chunked(
                queries,
                new_latents,
                between,
                keys=keys,
                key_valid=key_valid,
                before_merge=before_merge,
            )
        ws, group, member, base, batch = (
            self.ws,
            GROUP,
            self.member,
            self.base,
            self.batch,
        )
        groups = self.row_groups()
        pair = self._pair_combine(keys)

        def rows_of(g):
            first, end = groups[g]
            return pl.ds(self.slots * first, self.slots * (end - first))

        # 1. q all-gather into slot `member` of every peer, group by group
        # (PROTOTYPE: already issued by send_queries, e.g. during the indexer).

        for g, (first, end) in enumerate(groups):
            # 2. Local attention over this rank's pages (the group's steps).
            self._step_loop(
                self.starts[first],
                self.starts[end],
            )

            # 3. Normalize and send each owner its heads' rows.
            self._pack_partials(first, end)
            if pair:
                self._pair_swap(parity, rows_of(g))
                self._pair_send(parity, rows_of(g))
                continue
            for peer in range(group):

                @pl.when(peer != member)
                def send_partial(peer=peer, g=g):
                    tpu.make_async_remote_copy(
                        ws.send.at[peer, rows_of(g), self._combine_lanes()],
                        ws.receive.at[
                            parity, member, rows_of(g), self._combine_lanes()
                        ],
                        ws.combine_semaphores.at[0, parity, g],
                        ws.combine_semaphores.at[1, parity, g],
                        device_id=(base + peer,),
                        device_id_type=pl.DeviceIdType.MESH,
                    ).start()

            ws.receive[parity, member, rows_of(g)] = ws.send[member, rows_of(g)]
        if while_combining is not None:  # PROTOTYPE: independent work under the combine
            while_combining()
        for g in range(len(groups)):
            if pair:
                self._pair_wait(parity, rows_of(g))
                continue
            others = ws.receive.at[
                parity, pl.ds(0, group - 1), rows_of(g), self._combine_lanes()
            ]
            tpu.make_async_copy(
                others, others, ws.combine_semaphores.at[0, parity, g]
            ).wait()
            tpu.make_async_copy(
                others, others, ws.combine_semaphores.at[1, parity, g]
            ).wait()

        # 4. Log-sum-exp merge of the G partials (pair combine: one per chip,
        # in slot ``member // 2`` of its sender) and the new token.
        if pair:
            # Lanes 512:640 hold the lse rows (rows 0 and 1 of the one row
            # group) and stale bytes; only those rows are read.
            partials = ws.receive[parity, : group // 2, :, :LATENT].astype(
                jnp.float32
            )  # [G/2, rows, 512]
            lse = _lse_of_rows(
                ws.receive[parity, : group // 2, pl.ds(0, 2), LATENT:],
                partials.shape[1],
            )
        else:
            partials = (
                ws.receive[parity, : group // 2] if pair else ws.receive[parity]
            ).astype(jnp.float32)  # [G (G/2), rows, 640]
            lse = (
                partials[:, :, LATENT : LATENT + 1]
                + partials[:, :, LATENT + 1 : LATENT + 2]
            )
        new_score = jnp.sum(
            ws.own_rows[...] * ws.new_rows[...], axis=1, keepdims=True
        )  # [rows, 1]
        if self.selection is not None:
            new_score = jnp.where(
                self._own_column(0, self.slots, batch) > 0, new_score, -jnp.inf
            )
        top = jnp.maximum(jnp.max(lse, axis=0), new_score)
        weights = jnp.exp(lse - top[None])
        new_weight = jnp.exp(new_score - top)
        merged = (
            jnp.sum(weights * partials[:, :, :LATENT], axis=0)
            + new_weight * ws.new_rows[:, :LATENT]
        ) / (jnp.sum(weights, axis=0) + new_weight)
        result = jnp.stack(
            [
                merged[self.slots * b : self.slots * b + HEADS_PER_RANK]
                for b in range(batch)
            ]
        )
        return result


def _merged_pair(first, second):
    """``_merge_pair``'s log-sum-exp merge of two packets: the normalized
    outputs ``[rows, 512]``, the lse and its BF16 high part (``[rows, 1]``),
    FP32."""
    a, b = first.astype(jnp.float32), second.astype(jnp.float32)
    lse_a = a[:, LATENT : LATENT + 1] + a[:, LATENT + 1 : LATENT + 2]
    lse_b = b[:, LATENT : LATENT + 1] + b[:, LATENT + 1 : LATENT + 2]
    top = jnp.maximum(lse_a, lse_b)
    weight_a, weight_b = jnp.exp(lse_a - top), jnp.exp(lse_b - top)
    total = weight_a + weight_b
    normalized = (weight_a / total) * a[:, :LATENT] + (weight_b / total) * b[:, :LATENT]
    lse = top + jnp.log(total)
    high = lse.astype(jnp.bfloat16).astype(jnp.float32)
    return normalized, lse, high


def _merge_pair_lse_rows(first, second):
    """``_merge_pair`` for stage two: the merged partial's latent lanes ``[rows, 512]`` and its two lse rows
    ``[2, 128]`` (row 0 lane ``r`` packet row ``r``'s high part, row 1 its
    low part, zeros past the rows), the same BF16 values as ``_merge_pair``'s
    lanes 0:512, 512 and 513 (read back by ``_lse_of_rows``)."""
    normalized, lse, high = _merged_pair(first, second)
    rows = lse.shape[0]
    row = jax.lax.broadcasted_iota(jnp.int32, (rows, LANES - LATENT), 0)
    lane = jax.lax.broadcasted_iota(jnp.int32, (rows, LANES - LATENT), 1)
    own = lane == row

    def lanes(column):
        """``[rows, 1]`` -> ``[1, 128]``, row ``r`` in lane ``r`` (zeros past
        the rows): a masked sum over the rows, the value plus zeros."""
        return jnp.sum(jnp.where(own, column, 0.0), axis=0, keepdims=True)

    high_row, low_row = lanes(high), lanes(lse - high)
    return (
        normalized.astype(jnp.bfloat16),
        jnp.concatenate((high_row, low_row), axis=0).astype(jnp.bfloat16),
    )


def _lse_of_rows(lse_rows, rows):
    """Packets' log-sum-exps ``[G, rows, 1]`` FP32 from their two lse rows
    ``[G, 2, 128]`` BF16 (``_merge_pair_lse_rows``): the high and low parts
    added in FP32 as lanes 512 and 513 are, then lane ``r`` moved to packet
    row ``r`` by a masked lane sum, the value plus zeros.

    The moves (here and in ``_merge_pair_lse_rows``) give every value
    itself, NaNs included, except that a -0.0 becomes +0.0, which the merge
    cannot see: if a zero lse is the largest, ``top`` is a zero of some sign
    and every weight ``exp(lse - top)`` is the same either way (``x - 0`` is
    ``x``, ``exp(-0)`` is ``exp(0)``); otherwise nothing changes. So the
    merged outputs are bit for bit those of the 640-lane packets. (A zero
    high part comes with a zero low part, so their sum is a zero too.)"""
    parts = lse_rows.astype(jnp.float32)
    vector = parts[:, 0:1, :] + parts[:, 1:2, :]  # [G, 1, 128]
    shape = (parts.shape[0], rows, parts.shape[2])
    row = jax.lax.broadcasted_iota(jnp.int32, shape, 1)
    lane = jax.lax.broadcasted_iota(jnp.int32, shape, 2)
    return jnp.sum(jnp.where(lane == row, vector, 0.0), axis=2, keepdims=True)


def _merge_received(received, own_rows, new_rows, group, *, own=None):
    """Log-sum-exp merge of the ``group`` peers' partials in ``received``
    [G, rows, 640] (a ref: normalized outputs, lse hi/lo in lanes 512:514)
    with the new token (``own_rows`` the rows' queries, ``new_rows`` its
    latent per head slot): [rows, 512]. Online over the peers in a loop
    (``unroll`` peers a step), so few peers' [rows, 640] are live at a time
    (bounds register pressure)."""
    top = jnp.sum(
        own_rows * new_rows, axis=1, keepdims=True
    )  # [rows, 1]: the new token's score
    accumulator = new_rows[:, :LATENT]
    denominator = jnp.ones_like(top)
    if own is not None:  # DSA: the new token only where selected ([rows, 1] 0/1)
        top = jnp.where(own > 0, top, -jnp.inf)
        accumulator = accumulator * own
        denominator = own

    def fold(peer, carry):
        top, accumulator, denominator = carry
        partial = received[peer].astype(jnp.float32)  # [rows, 640]
        lse = partial[:, LATENT : LATENT + 1] + partial[:, LATENT + 1 : LATENT + 2]
        new_top = jnp.maximum(top, lse)
        keep, weight = jnp.exp(top - new_top), jnp.exp(lse - new_top)
        return (
            new_top,
            accumulator * keep + weight * partial[:, :LATENT],
            denominator * keep + weight,
        )

    _, accumulator, denominator = jax.lax.fori_loop(
        0, group, fold, (top, accumulator, denominator), unroll=1
    )
    return accumulator / denominator


def query_relay_applies(batch) -> bool:
    """Whether a call's query gather runs in two stages
    (``DcpAttention.query_relay``), from its static shape."""
    return packet_layout(batch)[1] == 1 and not chunked(batch)


def _pack_fp8_query(query):
    """FP8 query bytes plus a lossless FP32 scale in padding lanes 576:580.

    Round to BF16 first, matching the BF16 query path. Integer transport
    preserves every scale bit, including bytes that would encode NaNs if
    treated as FP8 values. The owner's FP32 query stays live separately for
    the new-token score.
    """
    query = query.astype(jnp.bfloat16).astype(jnp.float32)
    maximum = jnp.max(jnp.abs(query), axis=1, keepdims=True)
    scale = jnp.where(maximum > 0, maximum / 448.0, 1.0)
    # Perform masks/broadcasts in 32-bit lanes; packed-byte sublane broadcasts
    # are unsupported by Mosaic. Only the stored wire stays byte packed.
    payload = jax.lax.bitcast_convert_type(
        (query / scale).astype(jnp.float8_e4m3fn), jnp.uint8
    ).astype(jnp.uint32)
    bits = jax.lax.bitcast_convert_type(scale, jnp.uint32)
    lanes = jax.lax.broadcasted_iota(jnp.int32, query.shape, 1)
    scale_bytes = (bits >> (((lanes - 576) % 4) * 8)) & 255
    return jnp.where(lanes < 576, payload, scale_bytes).astype(jnp.uint8)


def _unpack_fp8_query(packet):
    """Recover the exact query/scale and clear metadata before the QK dot
    (lanes 0:512 pass through as bytes and only the last lane tile is
    widened)."""
    head = jax.lax.bitcast_convert_type(packet[:, :LATENT], jnp.float8_e4m3fn)
    tail, scale = _unpack_fp8_lanes(packet[:, LATENT:], LATENT)
    return jnp.concatenate([head, tail], axis=1), scale


def _unpack_fp8_lanes(packet, first_lane=0):
    """``_unpack_fp8_query`` of a packet's lanes ``first_lane ..``: the query
    bytes below 576, the scale from the bytes in 576:580, zeros from 576."""
    packet = packet.astype(jnp.uint32)
    lanes = jax.lax.broadcasted_iota(jnp.int32, packet.shape, 1)
    if first_lane:
        lanes = lanes + first_lane
    # Reassemble the scale with a lane reduction; narrow byte slices lose bits on TPU.
    words = packet << (((lanes - 576) % 4) * 8)
    bits = jnp.sum(
        jnp.where((lanes >= 576) & (lanes < 580), words, jnp.uint32(0)),
        axis=1,
        keepdims=True,
    )
    scale = jax.lax.bitcast_convert_type(bits, jnp.float32)
    payload = jnp.where(lanes < 576, packet, jnp.uint32(0)).astype(jnp.uint8)
    return jax.lax.bitcast_convert_type(payload, jnp.float8_e4m3fn), scale


def _attend_chunked(
    self, queries, new_latents, between, *, keys=None, key_valid=None, before_merge=None
):
    """``attend`` for a batch of ``C`` chunks (``chunk_layout``), pipelined:
    queries run two chunks ahead with four ring slots, else one; earlier
    chunks' combines overlap the current chunk's page attention. Packets
    rotate through ``R`` slots across layers (chunk c of MLA layer L: slot
    ``(L C + c) % R``). A query for chunk q leaves only after chunk q - R has
    merged: every peer has then sent that chunk's partials, so it has read the
    slot's queries. The chunk loop is rolled, so code and spills stay O(1) in
    the batch."""
    ws, group, member, base, batch = (
        self.ws,
        GROUP,
        self.member,
        self.base,
        self.batch,
    )
    chunk, slots = (
        chunk_layout(batch, chunk_rows=self.chunk_rows)[0],
        self.slots,
    )
    ring_slots = ws.gathered.shape[0]
    count = batch // chunk
    # The pair stage runs on the call's last chunk, whose stage one nothing
    # hides (an earlier chunk's is in flight under the next one's pages).
    # The two-stage combine sends a chunk's merged partials a chunk later:
    # queries one chunk ahead leave its final merge three chunks behind.
    lookahead = 2 if ring_slots == 4 else 1
    rows = slots * chunk  # packet rows per chunk
    heads = group * slots
    layer = self.cache.layer if self.cache.layer is not None else 0
    ws.own_rows[...] = jnp.zeros(ws.own_rows.shape, jnp.float32)
    ws.new_rows[...] = jnp.zeros(ws.new_rows.shape, jnp.float32)
    for b in range(batch):
        c, j = divmod(b, chunk)
        ws.own_rows[c, pl.ds(slots * j, HEADS_PER_RANK), :] = queries[b]
        ws.new_rows[c, pl.ds(slots * j, HEADS_PER_RANK), :] = jnp.broadcast_to(
            new_latents[b][None, :], (HEADS_PER_RANK, LANES)
        )
    # Page steps before each row (scalars), for a chunk's step range.
    steps = [(self.counts[b] + self.span - 1) // self.span for b in range(batch)]

    def first_step(first):
        total = jnp.int32(0)
        for b in range(batch):
            total = total + jnp.where(b < first, steps[b], 0)
        return total

    def ring(c):
        return (layer * count + c) % ring_slots

    def send_queries(c):
        slot = ring(c)
        own = ws.own_rows[c, :rows, :]
        ws.gathered[slot, member] = (
            _pack_fp8_query(own)
            if ws.gathered.dtype == jnp.uint8
            else own.astype(jnp.bfloat16)
        )
        for peer in range(group):

            @pl.when(peer != member)
            def send(peer=peer):
                tpu.make_async_remote_copy(
                    ws.gathered.at[slot, member],
                    ws.gathered.at[slot, member],
                    ws.gather_semaphores.at[0, slot],
                    ws.gather_semaphores.at[1, slot],
                    device_id=(base + peer,),
                    device_id_type=pl.DeviceIdType.MESH,
                ).start()

    def wait_gather(c):
        slot = ring(c)
        others = ws.gathered.at[slot, pl.ds(0, group - 1)]
        tpu.make_async_copy(others, others, ws.gather_semaphores.at[0, slot]).wait()
        tpu.make_async_copy(others, others, ws.gather_semaphores.at[1, slot]).wait()

    def send_partials(c):
        slot = ring(c)
        for peer in range(group):

            @pl.when(peer != member)
            def send(peer=peer):
                tpu.make_async_remote_copy(
                    ws.send.at[peer, :, self._combine_lanes()],
                    ws.receive.at[slot, member, :, self._combine_lanes()],
                    ws.combine_semaphores.at[0, slot],
                    ws.combine_semaphores.at[1, slot],
                    device_id=(base + peer,),
                    device_id_type=pl.DeviceIdType.MESH,
                ).start()

        ws.receive[slot, member] = ws.send[member]

    peers_bytes = group - 1

    def wait_sent(c, paired=False):
        # This rank's partials of chunk c have left the send buffer.
        sent = peers_bytes
        others = ws.receive.at[ring(c), pl.ds(0, sent), :, self._combine_lanes()]
        tpu.make_async_copy(others, others, ws.combine_semaphores.at[0, ring(c)]).wait()

    def wait_received(c, paired=False):
        received = peers_bytes
        others = ws.receive.at[ring(c), pl.ds(0, received), :, self._combine_lanes()]
        tpu.make_async_copy(others, others, ws.combine_semaphores.at[1, ring(c)]).wait()

    def merge(c):
        if self.sequence_rows == 1 or self.cache_verify_rows:
            ws.merged[c, :rows, :] = _merge_received(
                ws.receive.at[ring(c)],
                ws.own_rows[c, :rows, :],
                ws.new_rows[c, :rows, :],
                group,
                own=None
                if self.selection is None
                else self._own_column(c * chunk, slots, chunk),
            )
            return
        # Whole sequences per chunk: fold each row's earlier in-step tokens too.

    for initial in range(min(lookahead, count)):
        send_queries(initial)
    if between is not None:
        between()

    @pl.loop(0, count)
    def chunk_step(c):
        done = (
            c + lookahead - ring_slots
        )  # merge before issuing the query that reuses this slot

        @pl.when(done >= 0)
        def merge_done():
            wait_received(done)
            merge(done)

        @pl.when(c + lookahead < count)
        def send_next():
            send_queries(c + lookahead)

        wait_gather(c)
        for j in range(chunk):
            # [G, slots, 640] -> [slots G, 640] (slot `slots` d + h is member d's head h),
            # padded to the tile's rows.
            gathered = ws.gathered[ring(c), :, pl.ds(slots * j, slots), :].reshape(
                heads, LANES
            )
            padding = ((0, self.tile - heads), (0, 0))
            self._store_query(j, jnp.pad(gathered.astype(jnp.float32), padding))
        ws.maximum[...] = jnp.full(ws.maximum.shape, -jnp.inf, jnp.float32)
        ws.denominator[...] = jnp.zeros(ws.denominator.shape, jnp.float32)
        ws.accumulator[...] = jnp.zeros(ws.accumulator.shape, jnp.float32)
        first = chunk * c

        self._attend_range(
            first_step(first),
            first_step(first + chunk),
            first,
        )

        @pl.when(c >= 1)
        def free_send_buffer():
            wait_sent(c - 1)

        self._pack_partials(0, chunk)  # the chunk's rows: state rows 0..chunk
        send_partials(c)

    if batch != 32:
        wait_sent(count - 1)
    for c in range(max(count - ring_slots + lookahead, 0), count):
        wait_received(c)
        merge(c)
    return jnp.stack(
        [
            ws.merged[b // chunk, pl.ds(slots * (b % chunk), HEADS_PER_RANK), :]
            for b in range(batch)
        ]
    )


DcpAttention._attend_chunked = _attend_chunked
