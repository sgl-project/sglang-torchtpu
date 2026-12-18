# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MiniMax H3's DiT block stack, every layer in one Pallas kernel.

``stack`` runs ``reference.reference_layer``'s blocks in one ``pallas_call``:
the weights stay in HBM and stream through VMEM tile by tile, and the
activations, norms, RoPE, softmax, residuals and the sequence-parallel
exchange stay in the kernel between layers. Each layer runs three phases:

- A: per row tile, norm and modulate, then streamed QKV tiles of two heads
  each with q/k norm and RoPE in their epilogue; each head's q, k, v goes
  by DMA to the device that owns the head (Ulysses) while later tiles
  compute.
- B: flash attention over every row for this device's heads; each output
  tile goes by DMA to the device that owns its rows. A layer whose q and k
  norm weights bound its scores runs the softmax at a fixed max, the rest
  with a running one.
- C: per row tile, the output projection and gated residual, then norm,
  modulate, and the MLP as streamed (gate|up, down) tile pairs.

Under a ``shard_map`` over ``axis`` each device holds ``T / P`` rows and
every weight. The exchanges land in HBM buffers double-buffered by layer
parity: a device writes a peer's parity-``p`` buffer two layers later only
after that peer sent it data that needed the buffer finished.

With more than one head a device (the bulk exchange) phase A sends each
owner only the head its phase B starts with and parks the rest in local
HBM; phase B streams those on while it attends, each head's rows ahead of
the owner's first item of it.
A device is in phase B only once every peer sent it phase A's head, after
that peer finished the layer two back: the parity rule above still holds.
"""

from __future__ import annotations

import contextlib
import functools
import math
import numbers
from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.multimodal_gen.minimax_h3.megakernel import bounds, layout
from sglang_tpu.multimodal_gen.minimax_h3.megakernel import reference as ref
from sglang_tpu.multimodal_gen.minimax_h3.megakernel import tiling as tl

_F32 = jnp.float32
_BF16 = jnp.bfloat16
TABLE_LANES = ref.TABLE_LANES
# Barrier namespace, distinct from every other sglang_tpu Pallas collective's
# (diffusion_ring_attention takes 8).
_COLLECTIVE_ID = 13
_MASK_VALUE = -0.7 * float(np.finfo(np.dtype("float32")).max)
# A layer whose q and k norms bound every score, in log2 units, by at most
# ``_FIXED_BOUND`` takes ``exp2(s - _FIXED_M)`` without a running max: every
# weight stays in [2^-126, 2^92] and a sum of 2^15 rows times values under
# 2^20 below 2^127.
_FIXED_BOUND, _FIXED_M = bounds.FIXED_BOUND, 17.0
# Rounding slack on the bound: q and k each round to bf16 (unit roundoff
# 2^-8) three times, the normed product, RoPE's bf16 tables and the output,
# which grows |q| |k| by at most (1 + 2^-8)^6 < 1.024.
_BOUND_SLACK = bounds.BOUND_SLACK
# sum_bounds: a fixed-max softmax is the softmax up to rounding when each
# row's sum of weights exp2(s - _FIXED_M) lies in [2^_SUM_LO, 2^_SUM_HI]. No
# weight then exceeds 2^_SUM_HI (each is at most its row's sum), so with
# values under 2^20 (as the norm-proven layers assume) neither the sum nor any
# partial P V sum passes 2^124; and the weights under 2^-126 that may flush to
# zero, at most 2^15.2 of them, move a row's sum and output by under
# 2^-110.8 / 2^_SUM_LO = 2^-50.8 of the row's sum, far below f32 rounding.
_SUM_LO, _SUM_HI = -60.0, 104.0
# step_tables: a step's scalars and a head's owner and local index share an
# int32 SMEM word, 8 bits each (``with_step_tables``).
_STEP_FIELD = 256
# The six AdaLN tables of a block, in the checkpoint's chunk order.
_SHIFT_MSA, _SCALE_MSA, _GATE_MSA, _SHIFT_MLP, _SCALE_MLP, _GATE_MLP = range(6)
_CONTRACT_LAST = (((1,), (1,)), ((), ()))  # a @ b.T
_CONTRACT_FIRST = (((0,), (0,)), ((), ()))  # a.T @ b
# ``ref.pack_weights``'s arrays, in the kernel's operand order.
_WEIGHT_ORDER = layout.WEIGHT_ORDER


# ------------------------------------------------------------------- kernel


def _matmul(lhs: Any, rhs: Any, acc: Any, rows: int, sub: int, cols: int):
    """``acc[:rows] = lhs[:rows] @ rhs``, a ``[sub, K] x [K, cols]`` call a piece.

    The MXU accumulates every K step of a piece itself. A bf16 ``acc`` gets
    the f32 dot rounded once (``round_bf16``'s rounding).
    """
    width = rhs.shape[1]
    cols = tl.divisor(width, cols, 128)
    columns = width // cols

    def body(index: jax.Array, carry: None) -> None:
        rs = pl.ds(pl.multiple_of(index // columns * sub, sub), sub)
        cs = pl.ds(pl.multiple_of(index % columns * cols, cols), cols)
        acc[rs, cs] = jnp.dot(
            lhs[rs, :], rhs[:, cs], preferred_element_type=_F32
        ).astype(acc.dtype)
        return carry

    if rows // sub * columns == 1:
        body(0, None)
        return
    lax.fori_loop(0, rows // sub * columns, body, None)


def _for_chunks(rows: int, chunk: int, fn: Any) -> None:
    """Calls ``fn(row_slice)`` for every ``chunk`` rows of ``rows``."""

    def body(index: jax.Array, carry: None) -> None:
        fn(pl.ds(pl.multiple_of(index * chunk, chunk), chunk))
        return carry

    lax.fori_loop(0, rows // chunk, body, None)


def _stream_pipelined(
    tiles: int,
    fetch: Any,
    compute: Any,
    finish: Any,
    prologue: Any = None,
    lead: Any = contextlib.nullcontext,
) -> None:
    """A stream of weight tiles through a two-slot ring, each tile's VPU
    epilogue under the next tile's MXU work.

    ``fetch(i, slot)`` lists the copies that bring tile ``i`` into ``slot``;
    ``prologue`` runs while the first tile streams. ``compute(i, slot)`` runs
    tile ``i``'s matmul; ``finish(i)`` (unrolled, no loops or branches)
    consumes its result, emitted in the same basic block as ``compute(i + 1)``
    and before it, so one result buffer serves both (``finish`` reads it
    before the matmul's result pops overwrite it) and the matmul's pushes run
    under the epilogue. ``lead``: a context (a trace region) around the first
    tile's load and matmul.
    """
    with lead():
        for copy in fetch(0, 0):
            copy.start()
        if prologue is not None:
            prologue()
        for copy in fetch(0, 0):
            copy.wait()
        if tiles > 1:
            for copy in fetch(1, 1):
                copy.start()
        compute(0, 0)

    def step(index: jax.Array, carry: None) -> None:
        slot = index % 2
        for copy in fetch(index, slot):
            copy.wait()

        @pl.when(index + 1 < tiles)
        def _next():
            for copy in fetch(index + 1, 1 - slot):
                copy.start()

        finish(index - 1)
        compute(index, slot)
        return carry

    lax.fori_loop(1, tiles, step, None)
    finish(tiles - 1)


def _stream_ahead(
    tiles: int,
    fetch: Any,
    compute: Any,
    gates: Any,
    finish: Any,
    prologue: Any = None,
    gate_slots: int = 2,
    lead: Any = contextlib.nullcontext,
    first: tuple[Any, Any] | None = None,
) -> None:
    """``_stream_pipelined`` for a gated epilogue, its gates a step ahead.

    Step ``i`` runs one of two copies of its block, one per ``p = i % 2``,
    so the buffers each copy touches are static: ``compute(i, slot, p)``
    runs tile ``i``'s matmul (weights in ring slot ``slot``) into result
    buffer ``p``; ``gates(i, g)`` looks tile ``i``'s gates up (one-hot
    matmuls, after the main one as ``finish``'s lookups follow it in
    ``_stream_pipelined``'s block, so the MXUs split the main one alike) into
    gate buffer ``g``; ``finish(i - 1, 1 - p, g)`` is then VPU work on
    buffers the block's matmul does not write, so none of it waits for that
    matmul's results. Tile 0's gates run under its weight tile's load.
    ``gate_slots``: 2 runs a block as ``compute(i)``, ``gates(i)`` into
    buffer ``p``, ``finish(i - 1)`` with buffer ``1 - p``, the ring's wait
    and next start ahead of the two copies; 1 runs ``compute(i)``,
    ``finish(i - 1)``, then ``gates(i)`` into the buffer ``finish`` just
    read, each copy with its own wait and start (static ring slots).
    ``lead``: as ``_stream_pipelined``'s. ``first``: ``(copies, compute0)``,
    tile 0's weights loaded elsewhere ahead of the stream (``copies``, waited
    here in place of ``fetch(0, 0)``) and its matmul from there.
    """
    with lead():
        if first is None:
            for copy in fetch(0, 0):
                copy.start()
        gates(0, 0)
        if prologue is not None:
            prologue()
        for copy in fetch(0, 0) if first is None else first[0]:
            copy.wait()
        if tiles > 1:
            for copy in fetch(1, 1):
                copy.start()
        if first is None:
            compute(0, 0, 0)
        else:
            first[1]()

    def block(index: jax.Array, p: int) -> None:
        """``gate_slots`` 1: step ``index`` of parity ``p``."""
        for copy in fetch(index, p):
            copy.wait()

        @pl.when(index + 1 < tiles)
        def _next():
            for copy in fetch(index + 1, 1 - p):
                copy.start()

        compute(index, p, p)
        finish(index - 1, 1 - p, 0)
        gates(index, 0)

    def pair(index: jax.Array, slot: jax.Array, p: int) -> None:
        """``gate_slots`` 2: step ``index``'s block of parity ``p``."""
        compute(index, slot, p)
        gates(index, p)
        finish(index - 1, 1 - p, 1 - p)

    def step(index: jax.Array, carry: None) -> None:
        if gate_slots == 1:
            odd = index % 2 == 1
            pl.when(odd)(lambda: block(index, 1))
            pl.when(jnp.logical_not(odd))(lambda: block(index, 0))
            return carry
        slot = index % 2
        for copy in fetch(index, slot):
            copy.wait()

        @pl.when(index + 1 < tiles)
        def _next():
            for copy in fetch(index + 1, 1 - slot):
                copy.start()

        for p in (0, 1):
            pl.when(slot == p)(functools.partial(pair, index, slot, p))
        return carry

    lax.fori_loop(1, tiles, step, None)
    last = (tiles - 1) % 2
    finish(tiles - 1, last, last if gate_slots == 2 else 0)


def _unrolled_chunks(rows: int, chunk: int, fn: Any) -> None:
    """``_for_chunks`` unrolled: every chunk in the caller's basic block."""
    for index in range(rows // chunk):
        fn(pl.ds(index * chunk, chunk))


# pylint: disable-next=too-many-statements
def _kernel(
    meta_ref: Any,  # SMEM int32: rows before the padding; per layer bit 5 =
    # the norm weights bound it (fixed max, no peaks); per
    # layer two words of fixed-max head bits (bit d heads/P + j: device d's
    # local head j); per phase A row tile its row_tile_modes; uniform_adaln:
    # then per phase C row tile 1 if its rows read one AdaLN row
    # (uniform_row_tiles)
    x_in: Any,  # aliased to x_ref
    onehot_ref: Any,  # [T_l, 128] bf16
    cos_ref: Any,  # [T_l, D] bf16
    sin_ref: Any,  # [T_l, D] bf16
    tables_ref: Any,  # [L, 6, R, H] bf16
    norm1_ref: Any,  # [L, 1, H] bf16
    norm2_ref: Any,  # [L, 1, H] bf16
    qn_ref: Any,  # [L, 1, D] bf16
    kn_ref: Any,  # [L, 1, D] bf16
    wqkv_ref: Any,  # [L, heads/g, H, g 3D] bf16: g heads' q | k | v a tile
    wo_ref: Any,  # [L, H/out_cols, W, out_cols] bf16
    w13_ref: Any,  # [L, F/ffn_cols, H, 2 ffn_cols] bf16: gate | up
    w2_ref: Any,  # [L, H/down_cols, F, down_cols] bf16
    x_ref: Any,  # [T_l, H] bf16, updated in place layer by layer
    kv_ref: Any,  # [2, heads/P, 3, T, D] bf16: q, k, v of my heads
    attn_ref: Any,  # [2, T_l, W] bf16: every head's output, my rows
    peaks_ref: Any,  # [L, 2, 8, 128] f32: each head's (lane's) largest
    # squared q (row 0 of [0]) and k ([1]) norm over my rows, as phase B
    # reads them; bounds the scores of a fixed-max softmax (sum_bounds: the
    # softmax sums, ``sum_safe_heads``)
    norms: Any,  # VMEM [2, 2, 1, H] bf16: norm1, norm2 by layer parity
    qk_norms: Any,  # VMEM [2, 2, 1, D] bf16: q_norm, k_norm by layer parity
    norm_sems: Any,  # DMA [4]
    kv_send: Any,  # DMA [stage_slots g] per staging slot and head
    kv_recv: Any,  # DMA [2] per layer parity (bulk_exchange: [2, heads/P]
    # per layer parity and local head)
    attn_send: Any,  # DMA [2] per staging slot
    attn_recv: Any,  # DMA [2] per layer parity
    peaks: Any,  # VMEM [2, 8, 128] f32: this layer's peaks so far
    peaks_sem: Any,  # DMA [1]
    head_order: Any,  # SMEM [heads/P + 1] int32: this layer's local heads,
    # those at a fixed max first
    *,
    config: ref.Config,
    tiling: tl.Tiling,
    axis: str | None,
    devices: int,
    tail_rows: int = 0,
    trace: int = 0,
    cut_subs: tuple[int, int] = (0, 0),
    cut_full: tuple[int, int] = (0, 0),
    cut_keys: int = 0,
    split_items: bool = False,
    epilogue_chunk: int = 0,
    modulate_pieces: int = 0,
    uniform_adaln: bool = False,
    zero_ahead: bool = False,
    mask_scores: bool = False,
    sum_bounds: bool = False,
    cast_first: bool = False,
    step_tables: bool = False,
    slab_modulate: bool = False,
    kv_group: tuple[int, int] = (1, 1),
    static_used: int = 0,
    clear_tail: bool = False,
    prefetch_down: bool = False,
    bulk_exchange: bool = False,
    kv_mine_ref: Any = None,  # bulk_exchange: [P, heads/P, 3, T_l, D] bf16,
    # my q, k, v rows of each owner's heads that wait for phase B
    bulk_send: Any = None,  # bulk_exchange: DMA [1], phase B's sends
    orders: Any = None,  # bulk_exchange: SMEM [P, heads/P + 1] int32, every
    # device's head_order this layer
) -> None:
    """All layers for this device's rows; see the module docstring."""
    del x_in
    hidden, ffn = config.hidden, config.ffn
    dim, heads = config.head_dim, config.heads
    # Tile widths the weights were packed with (``ref.pack_weights``).
    group = wqkv_ref.shape[-1] // (3 * dim)
    out_cols, down_cols = wo_ref.shape[-1], w2_ref.shape[-1]
    ffn_cols = w13_ref.shape[-1] // 2
    local_heads = heads // devices
    rows = x_ref.shape[0]
    table_rows = tables_ref.shape[2]
    chunk = tiling.chunk_rows
    # A traced ``used`` is not checked: past the rows it reads as all rows.
    used = jnp.clip(meta_ref[0], 0, rows * devices)
    layers = norm1_ref.shape[0]
    chunk_ids_at = (
        1
        + 3 * layers
        + rows // tiling.qkv_rows
        + (rows // tiling.mlp_rows if uniform_adaln else 0)
    )
    me = lax.axis_index(axis) if devices > 1 else 0
    scale = math.log2(math.e) / math.sqrt(dim)
    copy = pltpu.make_async_copy

    def computed_head(local):
        """The head my local head ``local`` computes: its columns of the
        attention rows."""
        return me * local_heads + local

    def scope(name, level=1):
        """An xprof trace region (``trace >= level``), else nothing."""
        return jax.named_scope(name) if trace >= level else contextlib.nullcontext()

    matmul = functools.partial(_matmul, cols=tiling.n_chunk)

    def device(index: jax.Array) -> dict[str, jax.Array]:
        # The other mesh axes keep this device's coordinates.
        return {axis: index}

    def transfer(src, dst, local_sem, send_sem, recv_sem, owner):
        """``(start, wait)`` of ``src`` -> ``dst`` on ``owner``, local if me.

        ``wait`` returns once ``src`` may be reused.
        """
        local = copy(src, dst, local_sem)
        if devices == 1:
            return local.start, local.wait
        remote = pltpu.make_async_remote_copy(
            src, dst, send_sem, recv_sem, device_id=device(owner)
        )

        def start():
            pl.when(owner == me)(local.start)
            pl.when(owner != me)(remote.start)

        def wait():
            pl.when(owner == me)(local.wait)
            pl.when(owner != me)(remote.wait_send)

        return start, wait

    def owner_local(spot):
        """``(spot // local_heads, spot % local_heads)``: the device that computes
        head spot ``spot`` and its local head there (step_tables: a table load)."""
        if step_tables and "heads" in tables_at:
            word = tables_at["heads"][spot]
            return word & 0xFF, (word >> 8) & 0xFF
        return spot // local_heads, spot % local_heads

    def bulk_transfer(src, parity, spot, row, count, local_sem, send_sem):
        """bulk_exchange's ``transfer`` of my rows ``[row, row + count)`` of a
        head's q, k, v (``src``): ``(start, wait)``. ``spot``: the head, whose
        owner and local index there come from ``owner_local``.

        Into its owner's ``kv_ref`` if the owner is me (a local copy) or the
        head comes first in the owner's order this layer (a remote one, onto
        the owner's receive semaphore of that head); else into ``kv_mine``
        (local), which phase B sends on.
        """
        owner, local = owner_local(spot)
        rs = pl.ds(me * rows + row, count)
        mine = copy(src, kv_ref.at[parity, local, :, rs], local_sem)
        later = copy(src, kv_mine_ref.at[owner, local, :, pl.ds(row, count)], local_sem)
        remote = pltpu.make_async_remote_copy(
            src,
            kv_ref.at[parity, local, :, rs],
            send_sem,
            kv_recv.at[parity, local],
            device_id=device(owner),
        )
        first = orders[owner, 0] == local
        # On 8-TensorCore TPU7x (2 cores/chip), stream all heads for the
        # intra-chip D2D sibling (me ^ 1) directly from VMEM during phase A,
        # bypassing the kv_mine HBM bounce without using off-chip ICI links.
        direct = first | (owner == (me ^ 1)) if devices == 8 else first
        sent, kept = (owner != me) & direct, (owner != me) & ~direct

        def begin():
            pl.when(owner == me)(mine.start)
            pl.when(sent)(remote.start)
            pl.when(kept)(later.start)

        def end():
            pl.when(owner == me)(mine.wait)
            pl.when(sent)(remote.wait_send)
            pl.when(kept)(later.wait)

        return begin, end

    def await_all(view, send_sem, recv_sem):
        """Waits for every incoming copy into ``view`` in one wait on ``view``'s
        bytes (DMA semaphores count bytes)."""
        if devices == 1:
            return
        pltpu.make_async_remote_copy(
            view, view, send_sem, recv_sem, device_id=device(me)
        ).wait_recv()

    def load_tables(layer, picks, buffer, sems):
        """Starts copying tables ``picks`` of ``layer`` into ``buffer``.

        The one-hot's lanes past the real rows are zero, but zero times stale
        VMEM can be NaN, so the rows past the tables are zeroed.
        """
        copies = [
            copy(
                tables_ref.at[layer, pick],
                buffer.at[slot, pl.ds(0, table_rows)],
                sems.at[slot],
            )
            for slot, pick in enumerate(picks)
        ]
        for one in copies:
            one.start()
        buf_rows = buffer.shape[1]
        if table_rows < buf_rows:
            for slot in range(len(picks)):
                buffer[slot, pl.ds(table_rows, buf_rows - table_rows), :] = jnp.zeros(
                    (buf_rows - table_rows, hidden), _BF16
                )
        return copies

    def lookup(onehot, buffer, slot, rs, cols=slice(None)):
        """``[chunk, cols]`` f32 AdaLN parameters of rows ``rs``."""
        table = buffer.at[slot][:, cols]
        if table.shape[0] < TABLE_LANES:
            pad = jnp.zeros((TABLE_LANES - table.shape[0], table.shape[1]), _BF16)
            table = jnp.concatenate([table, pad], axis=0)
        return jnp.dot(onehot[rs, :], table, preferred_element_type=_F32)

    def shared_rows(onehot, buffer, rows):
        """``rows [2, 1, H]`` f32 = the shift and scale (``buffer`` slots 0, 1)
        of a row tile whose one-hots are all its first row's: one lookup of a
        bf16 sublane tile of its rows. A row of a product depends on that row
        alone, so this is bit for bit every chunk's lookup."""
        for k in (0, 1):
            rows[k] = lookup(onehot, buffer, k, pl.ds(0, 16))[0:1]

    def fill(firsts, onehot, buffer, slots):
        """uniform_adaln, a uniform tile: ``firsts[i]`` (``[1, H]`` f32 VMEM) =
        table ``slots[i]``'s row every row of the tile reads (``shared_rows``'
        one lookup)."""
        for i, slot in enumerate(slots):
            firsts[i] = lookup(onehot, buffer, slot, pl.ds(0, 16))[0:1]

    def modulate(src, dst, onehot, buffer, weight, count, rows=None, base=0):
        """``dst = bf16(rms(src) * weight * (1 + scale) + shift)``, in chunks.

        ``rows``: the ``[1, H]`` f32 refs of a shift and scale every row shares
        (``shared_rows``, ``fill``), in place of each chunk's lookups.
        ``base``: optional (possibly traced) row offset into ``src`` and ``dst``
        (a multiple of ``chunk``); ``onehot`` is indexed from row 0.
        """

        cap = 768 if (rows is not None and chunk <= 32) else 256
        width = tl.divisor(hidden, cap, 128)

        def one(index: jax.Array, carry: None) -> None:
            rs = pl.ds(pl.multiple_of(index * chunk, chunk), chunk)
            rs_io = (
                rs
                if isinstance(base, numbers.Integral) and base == 0
                else pl.ds(pl.multiple_of(base + index * chunk, chunk), chunk)
            )
            # Compute the RMS factor without retaining the full (chunk, hidden)
            # F32 tile, then stream the affine pass in lane slabs so the loop
            # stays inside the vector register file without spilling.
            x = src[rs_io, :].astype(_F32)
            inv = lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + config.eps)
            for lane in range(0, hidden, width):
                ls = pl.ds(lane, width)
                normed = src[rs_io, ls].astype(_F32) * inv
                normed *= weight[:, ls].astype(_F32)
                if rows is None:
                    shift = lookup(onehot, buffer, 0, rs, ls)
                    scale_ = lookup(onehot, buffer, 1, rs, ls)
                else:
                    shift = rows[0][:, ls]
                    scale_ = rows[1][:, ls]
                dst[rs_io, ls] = (normed * (1.0 + scale_) + shift).astype(dst.dtype)
            return carry

        lax.fori_loop(0, count // chunk, one, None)

    def fill_row(dst, buffer, slot, row_id, *, round_bf16: bool = False):
        """Writes row ``row_id`` of ``buffer[slot]`` into ``[1, H]`` f32 ``dst``."""
        w = tl.divisor(hidden, 256, 128)
        iota = lax.broadcasted_iota(jnp.int32, (table_rows, 1), 0)
        mask = iota == row_id
        for lane in range(0, hidden, w):
            ls = pl.ds(lane, w)
            tbl = buffer.at[slot][pl.ds(0, table_rows), ls].astype(_F32)
            val = jnp.sum(jnp.where(mask, tbl, 0.0), axis=0, keepdims=True)
            if round_bf16:
                val = ref.round_bf16(val)
            dst[:, ls] = val

    def modulate_mixed(
        src, dst, onehot, buffer, weight, count, cache, chunk_base, base=0
    ):
        """``modulate`` with per-chunk uniform fast path using ``meta_ref``.

        ``cache`` is a ``[2, 1, H]`` f32 VMEM scratch holding the last uniform
        chunk's shift and scale rows; mixed chunks fall back to ``lookup``.
        """
        w_u = tl.divisor(hidden, 768 if chunk <= 32 else 256, 128)
        w_m = tl.divisor(hidden, 256, 128)

        def one(index: jax.Array, prev_cid: jax.Array) -> jax.Array:
            rs = pl.ds(pl.multiple_of(index * chunk, chunk), chunk)
            rs_io = (
                rs
                if isinstance(base, numbers.Integral) and base == 0
                else pl.ds(pl.multiple_of(base + index * chunk, chunk), chunk)
            )
            cid = meta_ref[chunk_ids_at + chunk_base + index]
            is_u = cid >= 0

            @pl.when(is_u & (cid != prev_cid))
            def _reload():
                fill_row(cache.at[0], buffer, 0, cid)
                fill_row(cache.at[1], buffer, 1, cid)

            @pl.when(is_u)
            def _uni():
                x = src[rs_io, :].astype(_F32)
                inv = lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + config.eps)
                for lane in range(0, hidden, w_u):
                    ls = pl.ds(lane, w_u)
                    normed = src[rs_io, ls].astype(_F32) * inv
                    normed *= weight[:, ls].astype(_F32)
                    shift = cache.at[0][:, ls]
                    scale_ = cache.at[1][:, ls]
                    dst[rs_io, ls] = (normed * (1.0 + scale_) + shift).astype(dst.dtype)

            @pl.when(~is_u)
            def _mix():
                x = src[rs_io, :].astype(_F32)
                inv = lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + config.eps)
                for lane in range(0, hidden, w_m):
                    ls = pl.ds(lane, w_m)
                    normed = src[rs_io, ls].astype(_F32) * inv
                    normed *= weight[:, ls].astype(_F32)
                    shift = lookup(onehot, buffer, 0, rs, ls)
                    scale_ = lookup(onehot, buffer, 1, rs, ls)
                    dst[rs_io, ls] = (normed * (1.0 + scale_) + shift).astype(dst.dtype)

            return jnp.where(is_u, cid, prev_cid)

        lax.fori_loop(0, count // chunk, one, jnp.int32(-1))

    def modulate_slabs(src, dst, weight, rows, factors, count, base=0):
        """``modulate`` of rows ``[base, base + count)`` that share one shift
        and scale (``rows``), every chunk unrolled into the caller's basic
        block, the same values in an order that block can overlap with a
        matmul: per chunk, ``ref.rms``'s factor of each row into ``factors``
        (``[T, 1]`` f32 VMEM; the same sum of squares, lowered alike), then the
        elementwise pass in lane slabs, each slab's weight, shift and scale
        loaded beside it. Unlike ``modulate`` (which wraps chunks in a
        ``fori_loop``), unrolling lets the scheduler interleave it with the
        caller's matmul. ``base`` may be traced (a multiple of the chunk).
        """
        width = tl.divisor(hidden, 256, 128)
        shift, scale_ = rows

        def one(rs):
            x = src[rs, :].astype(_F32)
            # ref.rms(x) = x * this factor.
            factors[rs, :] = lax.rsqrt(
                jnp.mean(x * x, axis=-1, keepdims=True) + config.eps
            )
            for lane in range(0, hidden, width):
                ls = pl.ds(lane, width)
                normed = src[rs, ls].astype(_F32) * factors[rs, :]
                normed *= weight[:, ls].astype(_F32)
                dst[rs, ls] = (normed * (1.0 + scale_[:, ls]) + shift[:, ls]).astype(
                    dst.dtype
                )

        for index in range(count // chunk):
            start = base + index * chunk
            if not isinstance(start, int):
                start = pl.multiple_of(start, chunk)
            one(pl.ds(start, chunk))

    def sub_rows(tile):
        return tl.divisor(tile, tiling.sub_rows, 16)

    def rope(value, cos, sin):
        lane = lax.broadcasted_iota(jnp.int32, value.shape, 1)
        half = config.rope_dims // 2
        # Rolling by -half brings x2 under x1's lanes; by +half, x1 under x2's.
        ahead = pltpu.roll(value, dim - half, 1)
        behind = pltpu.roll(value, half, 1)
        rotated = jnp.where(
            lane < half, -ahead, jnp.where(lane < config.rope_dims, behind, 0.0)
        )
        return value * cos + rotated * sin

    def layer_norms(parity):
        """This layer's ``(norms, qk_norms)`` VMEM: ``[2, 1, H]`` norm1, norm2
        and ``[2, 1, D]`` q_norm, k_norm (the slot of the layer's parity)."""
        return norms.at[parity], qk_norms.at[parity]

    # step_tables: SMEM tables of phase A's step scalars, filled once a call
    # (``with_step_tables``): per step its row tile, its (rotated and raw) head
    # group and its staging slot; per head its owner and local index there.
    tables_at: dict[str, Any] = {}

    def _rslice(base, off, length, align=16):
        """``pl.ds(base + off, length)`` with ``multiple_of`` when traced."""
        start = base + off
        if not isinstance(start, numbers.Integral):
            start = pl.multiple_of(start, align)
        return pl.ds(start, length)

    def phase_a_offset(groups: int):
        """Starting head group for this device in phase A.

        On an 8-core (4-chip, 2x2 open-mesh) slice with 28 head groups, stagger
        the two cores sharing a chip (``me`` and ``me ^ 1``) by one group and
        place each chip's own heads last, avoiding link contention on the
        initial remote head sends and draining them well before phase B.
        """
        if devices == 8 and groups == 28:
            return ((me >> 1) * 7 + 7 - (me & 1)) % groups
        return me * groups // devices

    def await_kv(parity: jax.Array) -> None:
        """Waits for peers' phase A Q/K/V writes (under ``bulk_exchange``, only
        the first head of this device's order; the rest arrive in phase B)."""
        with scope("A.await"):
            peers = rows * (devices - 1)
            if bulk_exchange:
                await_all(
                    kv_ref.at[parity, 0, :, pl.ds(0, peers)],
                    kv_send.at[0],
                    kv_recv.at[parity, orders[me, 0]],
                )
            else:
                await_all(
                    kv_ref.at[parity, :, :, pl.ds(0, peers)],
                    kv_send.at[0],
                    kv_recv.at[parity],
                )

    def await_attn(parity: jax.Array) -> None:
        """Waits for every peer's phase B attention output tiles."""
        with scope("B.await"):
            await_all(
                attn_ref.at[parity, :, pl.ds(0, local_heads * (devices - 1) * dim)],
                attn_send.at[0],
                attn_recv.at[parity],
            )

    def with_step_tables(body):
        """``body()`` with phase A's step tables in SMEM (step_tables), else
        ``body()``."""
        if not step_tables:
            body()
            return
        tile, slots = tiling.qkv_rows, tiling.stage_slots
        groups = heads // group
        steps = rows // tile * groups
        offset = phase_a_offset(groups)

        def scoped(step_ref, head_ref):
            def fill(step, carry):
                raw = step % groups
                step_ref[step] = (
                    step // groups
                    | ((raw + offset) % groups) << 8
                    | raw << 16
                    | (step % slots) << 24
                )
                return carry

            lax.fori_loop(0, steps, fill, None)
            for head in range(heads):
                head_ref[head] = head // local_heads | (head % local_heads) << 8
            tables_at["steps"], tables_at["heads"], tables_at["n"] = (
                step_ref,
                head_ref,
                steps,
            )
            body()

        pl.run_scoped(
            scoped, pltpu.SMEM((steps,), jnp.int32), pltpu.SMEM((heads,), jnp.int32)
        )

    def step_word(step):
        """step_tables: the word of ``step`` (clamped into the table: a guarded
        step outside it reads its neighbour, never used)."""
        return tables_at["steps"][jnp.clip(step, 0, tables_at["n"] - 1)]

    # ------------------------------------------------------------ phase A
    def phase_a(layer: jax.Array, parity: jax.Array, with_peaks: bool) -> None:
        # Continuous double-buffered-h Phase A at 2x qkv_rows (1216 at 8x4864):
        # halves wqkv HBM reads (8x -> 4x), keeps one unbroken step loop across
        # all row tiles with fine-grained ahead modulation (no tile-boundary
        # epilogue bubble and no exposed modulation on tiles 1..T-1), packs step
        # scalars in SMEM to avoid integer divisions in the hot loop, splits
        # tile 0's x load and mixed-tile modulation per qkv_rows half,
        # pairs two qkv_rows matmuls in one basic block, and uses
        # double-buffered BF16 accumulators with a
        # 2-bit Gray-code ring order across the 2x2 mesh.
        _q_tile = tiling.qkv_rows
        _q_tiles = rows // _q_tile
        _groups = heads // group
        _n_ch_half = _q_tile // chunk if _q_tile % chunk == 0 else 0
        _a_parts = 1
        for _cand in range(1, min(19, max(_groups - 2, 1)) + 1):
            if _n_ch_half and _n_ch_half % _cand == 0:
                _a_parts = _cand
        _a_part_rows = 2 * (_q_tile // _a_parts)
        use_a_db = (
            _q_tiles >= 4
            and _q_tiles % 2 == 0
            and (_q_tiles // 2) < _STEP_FIELD
            and _q_tile <= 608
            and rows % _q_tile == 0
            and rows <= 19456
            and _q_tile % 16 == 0
            and _q_tile % chunk == 0
            and _a_part_rows <= 192
            and hidden <= 5376
            and group == 2
            and dim == 128
            and _groups >= 4
            and _groups < _STEP_FIELD
            and tiling.stage_slots >= 3
            and table_rows % 16 == 0
            and table_rows <= 16
            and wqkv_ref.dtype == _BF16
        )
        if use_a_db:
            q_tile = _q_tile
            w_tile = 2 * q_tile
            w_tiles = rows // w_tile
            w_groups = _groups
            w_steps = w_tiles * w_groups
            g_cols = group * 3 * dim
            w_slots = min(6, tiling.stage_slots)
            a_parts = _a_parts
            a_half_part = q_tile // a_parts
            a_part_rows = _a_part_rows
            a_ahead_at = min(w_groups // 2, w_groups - a_parts)
            a_offset = me * w_groups // devices
            a_norm_ref, a_qk_norm_ref = layer_norms(parity)
            a_modes_at = 1 + 3 * layers
            a_epi = 64
            a_loop_epi = tl.divisor(w_tile, 64, 16)

            def _hg_of(raw_g):
                if devices == 8 and w_groups == 28:
                    c, r = me >> 1, me & 1
                    rp = c ^ (c >> 1)
                    dp = (rp + 1 + 2 * r + (raw_g // 7)) % 4
                    dc = dp ^ (dp >> 1)
                    return dc * 7 + ((raw_g % 7) + 3 * (1 - r)) % 7
                return (raw_g + a_offset) % w_groups

            def _db_scoped(
                h,
                w,
                acc,
                stage,
                cos,
                sin,
                onehot,
                tables,
                shared,
                factors,
                a_st,
                sems,
                w_sems,
            ):
                def _word(step):
                    return a_st[jnp.clip(step, 0, w_steps - 1)]

                def place(step):
                    if isinstance(step, numbers.Integral):
                        return step // w_groups, _hg_of(step % w_groups)
                    wd = _word(step)
                    return wd & 0xFF, (wd >> 8) & 0xFF

                def s_slot_of(step):
                    if isinstance(step, numbers.Integral):
                        return step % w_slots
                    return (_word(step) >> 24) & 0xFF

                def x0_half(hb):
                    rs = _rslice(hb * q_tile, 0, q_tile)
                    return copy(x_ref.at[rs], h.at[0, rs], sems.at[hb])

                def x_copy(idx):
                    return copy(
                        x_ref.at[_rslice(idx * w_tile, 0, w_tile)],
                        h.at[idx % 2],
                        sems.at[idx % 2],
                    )

                def cos_copy(idx):
                    return copy(
                        cos_ref.at[_rslice(idx * w_tile, 0, w_tile)],
                        cos.at[idx % 2],
                        sems.at[2],
                    )

                def sin_copy(idx):
                    return copy(
                        sin_ref.at[_rslice(idx * w_tile, 0, w_tile)],
                        sin.at[idx % 2],
                        sems.at[3],
                    )

                def oh_copy(idx):
                    return copy(
                        onehot_ref.at[_rslice(idx * w_tile, 0, w_tile)],
                        onehot,
                        sems.at[4],
                    )

                def fetch_g(hg, wslot):
                    return copy(wqkv_ref.at[layer, hg], w.at[wslot], w_sems.at[wslot])

                def kv_transfer(step, j):
                    s_idx, s_hg = place(step)
                    head = s_hg * group + j
                    s_slot = s_slot_of(step)
                    if bulk_exchange:
                        return bulk_transfer(
                            stage.at[s_slot, j],
                            parity,
                            head,
                            s_idx * w_tile,
                            w_tile,
                            sems.at[7 + s_slot * group + j],
                            kv_send.at[s_slot * group + j],
                        )
                    rs = _rslice(me * rows + s_idx * w_tile, 0, w_tile)
                    owner, local = owner_local(head)
                    return transfer(
                        stage.at[s_slot, j],
                        kv_ref.at[parity, local, :, rs],
                        sems.at[7 + s_slot * group + j],
                        kv_send.at[s_slot * group + j],
                        kv_recv.at[parity],
                        owner,
                    )

                def free_stage(step):
                    @pl.when(step >= w_slots)
                    def _free():
                        prev = jnp.maximum(step - w_slots, 0)
                        for j in range(group):
                            kv_transfer(prev, j)[1]()

                def send_step(step):
                    for j in range(group):
                        kv_transfer(step, j)[0]()

                ch_per_half = q_tile // chunk
                ch_per_wtile = w_tile // chunk
                ch_per_part = a_part_rows // chunk

                def _load_shared(oh_h, cid0):
                    def _vpu():
                        fill_row(shared.at[0], tables, 0, cid0)
                        fill_row(shared.at[1], tables, 1, cid0)

                    pl.when(cid0 >= 0)(_vpu)
                    pl.when(cid0 < 0)(lambda: shared_rows(oh_h, tables, shared))

                def mod_half(view, idx, hb):
                    mh = meta_ref[a_modes_at + 2 * idx + hb]
                    mp = meta_ref[a_modes_at + 2 * idx]
                    oh_h = onehot.at[_rslice(hb * q_tile, 0, q_tile)]
                    c_base = (2 * idx + hb) * ch_per_half
                    cid0 = meta_ref[chunk_ids_at + c_base]
                    need_sr = (mh != 0) & ~((hb == 1) & (mh == 2) & (mp != 0))
                    pl.when(need_sr)(lambda: _load_shared(oh_h, cid0))
                    pl.when(mh != 0)(
                        lambda: modulate(
                            view,
                            view,
                            oh_h,
                            tables,
                            a_norm_ref.at[0],
                            q_tile,
                            (shared.at[0], shared.at[1]),
                            base=hb * q_tile,
                        )
                    )
                    pl.when(mh == 0)(
                        lambda: modulate_mixed(
                            view,
                            view,
                            oh_h,
                            tables,
                            a_norm_ref.at[0],
                            q_tile,
                            shared,
                            c_base,
                            base=hb * q_tile,
                        )
                    )

                def _epi_chunk(a_ref, c_ref, sn_ref, s_slot, s_hg, rs, nw, lane):
                    cos_f = c_ref[rs, :].astype(_F32)
                    sin_f = sn_ref[rs, :].astype(_F32)
                    for j in range(group):
                        base = j * 3 * dim
                        for part in (0, 1):
                            raw = a_ref[rs, pl.ds(base + part * dim, dim)]
                            val = ref.rms(raw.astype(_F32), config.qk_eps)
                            val = rope(
                                ref.round_bf16(val * nw[part]), cos_f, sin_f
                            ).astype(_BF16)
                            stage[s_slot, j, part, rs, :] = val
                            if not with_peaks:
                                continue
                            vf = val.astype(_F32)
                            peak = jnp.sum(vf * vf, axis=1, keepdims=True).max(
                                axis=0, keepdims=True
                            )
                            hit = lane == s_hg * group + j
                            peaks[part, 0:1, :] = jnp.maximum(
                                peaks[part, 0:1, :], jnp.where(hit, peak, 0.0)
                            )
                        stage[s_slot, j, 2, rs, :] = a_ref[
                            rs, pl.ds(base + 2 * dim, dim)
                        ]

                def epi_span(step, r0, rlen):
                    s_idx, s_hg = place(step)
                    s_slot = s_slot_of(step)
                    a_ref = acc.at[step % 2]
                    c_ref = cos.at[s_idx % 2]
                    sn_ref = sin.at[s_idx % 2]
                    nw = (
                        a_qk_norm_ref[0].astype(_F32) * scale,
                        a_qk_norm_ref[1].astype(_F32),
                    )
                    lane = (
                        lax.broadcasted_iota(jnp.int32, (1, TABLE_LANES), 1)
                        if with_peaks
                        else None
                    )
                    for off in range(0, rlen, a_epi):
                        ln = min(a_epi, rlen - off)
                        rs = _rslice(r0, off, ln)
                        _epi_chunk(a_ref, c_ref, sn_ref, s_slot, s_hg, rs, nw, lane)

                def epi_tail(step):
                    s_idx, s_hg = place(step)
                    s_slot = s_slot_of(step)
                    a_ref = acc.at[step % 2]
                    c_ref = cos.at[s_idx % 2]
                    sn_ref = sin.at[s_idx % 2]
                    nw = (
                        a_qk_norm_ref[0].astype(_F32) * scale,
                        a_qk_norm_ref[1].astype(_F32),
                    )
                    lane = (
                        lax.broadcasted_iota(jnp.int32, (1, TABLE_LANES), 1)
                        if with_peaks
                        else None
                    )

                    def _one(ci, _):
                        rs = _rslice(ci * a_loop_epi, 0, a_loop_epi, a_loop_epi)
                        _epi_chunk(a_ref, c_ref, sn_ref, s_slot, s_hg, rs, nw, lane)
                        return None

                    lax.fori_loop(0, w_tile // a_loop_epi, _one, None)

                def mm_half(h_slot, w_slot, a_slot, hb):
                    rs = _rslice(hb * q_tile, 0, q_tile)
                    acc[a_slot, rs, :] = jnp.dot(
                        h[h_slot, rs, :],
                        w.at[w_slot][:, :],
                        preferred_element_type=_F32,
                    ).astype(_BF16)

                with scope("A.stream", 2):
                    # Start tables, x[0] half 0, and onehot[0] first so half 0
                    # modulates while x[0] half 1 and wqkv[0] finish streaming.
                    tbl_copies = load_tables(
                        layer, (_SHIFT_MSA, _SCALE_MSA), tables, sems.at[pl.ds(5, 2)]
                    )
                    x0_half(0).start()
                    oh_copy(0).start()
                    x0_half(1).start()
                    hg0 = _hg_of(0)
                    hg1 = _hg_of(1)
                    fetch_g(hg0, 0).start()
                    cos_copy(0).start()
                    sin_copy(0).start()
                    prepare_layer_state(layer)

                    def _fill_st(st, _):
                        rg = st % w_groups
                        a_st[st] = (
                            (st // w_groups)
                            | (_hg_of(rg) << 8)
                            | (rg << 16)
                            | ((st % w_slots) << 24)
                        )
                        return None

                    lax.fori_loop(0, w_steps, _fill_st, None)
                    for one in tbl_copies:
                        one.wait()
                    oh_copy(0).wait()

                    def _mod_t0(hb, _):
                        x0_half(hb).wait()
                        mod_half(h.at[0], 0, hb)
                        return None

                    lax.fori_loop(0, 2, _mod_t0, None)
                    fetch_g(hg0, 0).wait()
                    fetch_g(hg1, 1).start()
                    # Defer tile-1 prefetch past wqkv[0] wait and wqkv[1] start
                    # so it does not contend for HBM bandwidth on the critical path.
                    x_copy(1).start()
                    oh_copy(1).start()
                    mm_half(0, 0, 0, 0)
                    mm_half(0, 0, 0, 1)

                    cos_copy(0).wait()
                    sin_copy(0).wait()
                    cos_copy(1).start()
                    sin_copy(1).start()

                    def step_body(step: jax.Array, last_pid: jax.Array) -> jax.Array:
                        slot = step % 2
                        wd = _word(step)
                        idx = wd & 0xFF
                        cur_hg = (wd >> 8) & 0xFF
                        raw_g = (wd >> 16) & 0xFF
                        fetch_g(cur_hg, slot).wait()

                        @pl.when(step + 1 < w_steps)
                        def _nw():
                            _, nhg = place(jnp.minimum(step + 1, w_steps - 1))
                            fetch_g(nhg, 1 - slot).start()

                        free_stage(step - 1)

                        @pl.when(raw_g == 0)
                        def _next_tile():
                            cos_copy(idx).wait()
                            sin_copy(idx).wait()
                            nxt_i = jnp.minimum(idx + 1, w_tiles - 1)

                            @pl.when(idx + 1 < w_tiles)
                            def _pf():
                                x_copy(nxt_i).start()
                                oh_copy(nxt_i).start()

                        nxt = idx + 1
                        part = raw_g - a_ahead_at
                        now = (part >= 0) & (part < a_parts) & (nxt < w_tiles)
                        first = (part == 0) & (nxt < w_tiles)
                        nxt_c = jnp.minimum(nxt, w_tiles - 1)
                        part_c = jnp.clip(part, 0, a_parts - 1)
                        c0 = nxt_c * ch_per_wtile + part_c * ch_per_part
                        # Check uniformity at a_part_rows granularity so mixed
                        # wide tiles still overlap every uniform part with MXU.
                        pid = meta_ref[chunk_ids_at + c0]
                        for _cj in range(1, ch_per_part):
                            pid = jnp.where(
                                meta_ref[chunk_ids_at + c0 + _cj] == pid,
                                pid,
                                jnp.int32(-1),
                            )
                        view = h.at[nxt % 2]
                        shared_now = now & (pid >= 0)
                        mixed_now = now & (pid < 0)

                        @pl.when(first)
                        def _land():
                            x_copy(nxt_c).wait()
                            oh_copy(nxt_c).wait()

                        @pl.when(shared_now & (pid != last_pid))
                        def _fill_sh():
                            fill_row(shared.at[0], tables, 0, pid)
                            fill_row(shared.at[1], tables, 1, pid)

                        def _main():
                            # Epilogue first so the scheduler fills matmul around it.
                            epi_span(step - 1, 0, w_tile)
                            mm_half(idx % 2, slot, slot, 0)
                            mm_half(idx % 2, slot, slot, 1)

                        def _main_mod():
                            _main()
                            modulate_slabs(
                                view,
                                view,
                                a_norm_ref.at[0],
                                (shared.at[0], shared.at[1]),
                                factors,
                                a_part_rows,
                                part * a_part_rows,
                            )

                        pl.when(shared_now)(_main_mod)
                        pl.when(~shared_now)(_main)

                        @pl.when(mixed_now)
                        def _mod_mix():
                            p_off = part_c * a_part_rows
                            modulate_mixed(
                                view,
                                view,
                                onehot.at[_rslice(p_off, 0, a_part_rows)],
                                tables,
                                a_norm_ref.at[0],
                                a_part_rows,
                                shared,
                                c0,
                                base=p_off,
                            )

                        send_step(step - 1)

                        @pl.when((raw_g == 0) & (idx + 1 < w_tiles))
                        def _pf_cs():
                            nxt_i = jnp.minimum(idx + 1, w_tiles - 1)
                            cos_copy(nxt_i).start()
                            sin_copy(nxt_i).start()

                        return jnp.where(
                            shared_now,
                            pid,
                            jnp.where(mixed_now, jnp.int32(-1), last_pid),
                        )

                    lax.fori_loop(1, w_steps, step_body, jnp.int32(-1))
                    free_stage(w_steps - 1)
                    epi_tail(w_steps - 1)
                    send_step(w_steps - 1)

                with scope("A.drain"):
                    for st in range(max(w_steps - w_slots, 0), w_steps):
                        for j in range(group):
                            kv_transfer(st, j)[1]()

                # Incoming peer Q/K/V writes are awaited in phase B (await_kv).

            pl.run_scoped(
                _db_scoped,
                pltpu.VMEM((2, w_tile, hidden), _BF16),
                pltpu.VMEM((2, hidden, g_cols), wqkv_ref.dtype),
                pltpu.VMEM((2, w_tile, g_cols), _BF16),
                pltpu.VMEM((w_slots, group, 3, w_tile, dim), _BF16),
                pltpu.VMEM((2, w_tile, dim), _BF16),
                pltpu.VMEM((2, w_tile, dim), _BF16),
                pltpu.VMEM((w_tile, TABLE_LANES), _BF16),
                pltpu.VMEM((2, table_rows, hidden), _BF16),
                pltpu.VMEM((2, 1, hidden), _F32),
                pltpu.VMEM((w_tile, 1), _F32),
                pltpu.SMEM((w_steps,), jnp.int32),
                pltpu.SemaphoreType.DMA((7 + w_slots * group,)),
                pltpu.SemaphoreType.DMA((2,)),
            )
            return

        tile, slots = tiling.qkv_rows, tiling.stage_slots
        groups = heads // group
        tiles, steps = rows // tile, rows // tile * groups
        # Each device walks the head groups from its own offset, so at any step
        # the devices send to different owners instead of all into one.
        offset = phase_a_offset(groups)

        # Each step's epilogue runs under the next step's matmul (double
        # buffered acc, cos, sin); each row tile's cos, sin and one-hot load a
        # row tile ahead, cos and sin into the other of two buffers.
        norm_ref, qk_norm_ref = layer_norms(parity)
        # meta's row_tile_modes, after the head words.
        modes_at = 1 + 3 * layers
        # Row tile i + 1 modulates in ``parts`` pieces of whole chunks, from
        # step ``ahead_at`` of row tile i's head groups on (``with_ahead``):
        # halfway, by when its x and one-hot (started at row tile i's first
        # step) have landed, and before row tile i ends (modulate_pieces: that
        # many pieces).
        parts = modulate_pieces or (2 if groups > 1 and tile // chunk % 2 == 0 else 1)
        ahead_at = min(groups // 2, groups - parts)

        def scoped(
            h, w, acc, stage, cos, sin, onehot, tables, sems, w_sems, shared, factors
        ):
            # shared: the shift and scale rows a row tile shares ([2, 1, H] f32,
            # shared_rows); factors: a row tile's rms factors ([tile, 1] f32,
            # modulate_slabs).

            def start_next(index, copy_of):
                """Starts ``copy_of()``, a copy of row tile ``index + 1``, if that
                tile exists: a static ``index`` decides here, so a device of one row
                tile builds no copy past its rows."""
                if isinstance(index, numbers.Integral):
                    if index + 1 < tiles:
                        copy_of().start()
                    return
                pl.when(index + 1 < tiles)(copy_of().start)

            def place(step):
                """Step's row tile and head group (a static step: static)."""
                if step_tables and not isinstance(step, numbers.Integral):
                    word = step_word(step)
                    return word & 0xFF, (word >> 8) & 0xFF
                return step // groups, (step % groups + offset) % groups

            def raw_group(step):
                """``step % groups`` (its unrotated head group)."""
                if step_tables and not isinstance(step, numbers.Integral):
                    return (step_word(step) >> 16) & 0xFF
                return step % groups

            def stage_slot(step):
                """``step % slots``."""
                if step_tables and not isinstance(step, numbers.Integral):
                    return (step_word(step) >> 24) & 0xFF
                return step % slots

            def x_copy(index):
                rs = pl.ds(index * tile, tile)
                return copy(x_ref.at[rs], h.at[index % 2], sems.at[index % 2])

            def kv_transfer(step, j):
                """Head j of step's group: q, k, v -> its owner (``owner_local``),
                at my rows."""
                index, first_head = place(step)
                head, slot = first_head * group + j, stage_slot(step)
                if bulk_exchange:
                    return bulk_transfer(
                        stage.at[slot, j],
                        parity,
                        head,
                        index * tile,
                        tile,
                        sems.at[5 + slot * group + j],
                        kv_send.at[slot * group + j],
                    )
                rs = pl.ds(me * rows + index * tile, tile)
                owner, local = owner_local(head)
                return transfer(
                    stage.at[slot, j],
                    kv_ref.at[parity, local, :, rs],
                    sems.at[5 + slot * group + j],
                    kv_send.at[slot * group + j],
                    kv_recv.at[parity],
                    owner,
                )

            def side_copies(index, side):
                """Row tile ``index``'s cos, sin and one-hot, into ``side``."""
                rs = pl.ds(index * tile, tile)
                return [
                    copy(cos_ref.at[rs], cos.at[side], sems.at[2]),
                    copy(sin_ref.at[rs], sin.at[side], sems.at[3]),
                    copy(onehot_ref.at[rs], onehot, sems.at[4]),
                ]

            def start_prologue():
                picks = (_SHIFT_MSA, _SCALE_MSA)
                table_sems = sems.at[pl.ds(5 + slots * group, 2)]
                table_copies = load_tables(layer, picks, tables, table_sems)
                # Row tile 0 (x, cos, sin, one-hot) streams in with the tables;
                # next_rows waits for it.
                x_copy(0).start()
                for one in side_copies(0, 0):
                    one.start()
                return table_copies

            def prefetch_rows(step):
                """At a row tile's first step, after the epilogue of the step
                before it (the last to read the buffers), the next row
                tile's cos and sin start in (its one-hot in ``next_rows``)."""
                index, _ = place(step)

                @pl.when((raw_group(step) == 0) & (index + 1 < tiles))
                def _prefetch():
                    for one in side_copies(index + 1, (index + 1) % 2)[:2]:
                        one.start()

            def epilogue(acc_v, cos_v, sin_v, slot, first_head, rs):
                """Rounds q, k, v; norms and rotates q and k, as the reference (the
                RoPE tables and norm weights cast once a call instead of once a
                head, v cast to bf16 once: the same values).
                """
                qkv = acc_v[rs, :]  # q and k round below, v on its way to bf16
                # q carries the softmax scale, so scores come out in log2 units.
                norm_weights = (
                    qk_norm_ref[0].astype(_F32) * scale,
                    qk_norm_ref[1].astype(_F32),
                )
                rope_tables = (cos_v[rs, :].astype(_F32), sin_v[rs, :].astype(_F32))
                lane = lax.broadcasted_iota(jnp.int32, (1, TABLE_LANES), 1)
                for j in range(group):
                    base = j * 3 * dim
                    for part in (0, 1):
                        value = qkv[:, base + part * dim : base + (part + 1) * dim]
                        value = ref.rms(ref.round_bf16(value), config.qk_eps)
                        value = rope(
                            ref.round_bf16(value * norm_weights[part]), *rope_tables
                        )
                        value = value.astype(_BF16)
                        stage[slot, j, part, rs, :] = value
                        if not with_peaks:  # the norm weights already bound this layer
                            continue
                        # The largest squared norm over these rows, at head's lane.
                        value = value.astype(_F32)
                        peak = jnp.sum(value * value, axis=1, keepdims=True).max(
                            axis=0, keepdims=True
                        )
                        hit = lane == first_head * group + j
                        peaks[part, 0:1, :] = jnp.maximum(
                            peaks[part, 0:1, :], jnp.where(hit, peak, 0.0)
                        )
                    v_part = qkv[:, base + 2 * dim : base + 3 * dim]
                    stage[slot, j, 2, rs, :] = v_part.astype(_BF16)

            def next_rows(step, modulated=False):
                """Step's row tile: its x, cos, sin and one-hot in; modulate.

                The cos, sin and one-hot copies started a row tile back
                (``prefetch_rows``, the one-hot here once modulated: its one
                buffer is then free); a tile whose rows share one AdaLN row
                modulates with one lookup of it (``row_tile_modes``).
                ``modulated``: the row tiles after the first, whose x
                and one-hot ``with_ahead`` waited for and modulated a row tile back:
                here only their cos and sin land and the next row tile's x and
                one-hot start (the one-hot buffer is free since that modulate).
                """
                index, _ = place(step)
                side = index % 2
                if not modulated:
                    x_copy(index).wait()
                start_next(index, lambda: x_copy(index + 1))
                # All started ahead (the prologue, prefetch_rows, below).
                loads = side_copies(index, side)

                def next_onehot():
                    return side_copies(index + 1, (index + 1) % 2)[2]

                for one in loads[:2] if modulated else loads:
                    one.wait()
                if modulated:
                    start_next(index, next_onehot)
                    return
                view = h.at[index % 2]

                def modulate_tile(rows_=None):
                    modulate(view, view, onehot, tables, norm_ref.at[0], tile, rows_)

                mode = meta_ref[modes_at + index]
                pl.when(mode == 1)(lambda: shared_rows(onehot, tables, shared))
                pl.when(mode == 0)(modulate_tile)
                pl.when(mode != 0)(lambda: modulate_tile((shared.at[0], shared.at[1])))
                start_next(index, next_onehot)

            def rows_when(step, modulated=False):
                @pl.when(raw_group(step) == 0)
                def _next_rows():
                    with scope("A.rows", 2):
                        next_rows(step, modulated)

            def with_ahead(step, main):
                """``main()`` (the step's matmul block); at steps ``ahead_at`` to
                ``ahead_at + parts - 1`` of row tile i, also a piece of row tile
                i + 1's modulate each.

                At the first, its x and one-hot have landed (started at row tile
                i's first step, the one-hot once row tile i's modulate freed its
                buffer) and a tile in mode 1 looks its shared row up. A tile whose
                rows share one row (modes 1, 2) modulates in ``main``'s basic block,
                unrolled after the matmul (``modulate_slabs``), so part of the VPU
                work runs under the MXU's; the second copy of the block without it
                serves every other step. A tile of per-row lookups (mode 0)
                modulates whole after the first block, its one-hot matmuls after
                the QKV matmul as before (the MXUs split that one alike).
                """
                index = place(step)[0]
                nxt = index + 1
                part = raw_group(step) - ahead_at
                now = (part >= 0) & (part < parts) & (nxt < tiles)
                if isinstance(now, bool) and not now:  # a static step elsewhere
                    main()
                    return
                first = (part == 0) & (nxt < tiles)
                mode = meta_ref[modes_at + jnp.minimum(nxt, tiles - 1)]
                view = h.at[nxt % 2]

                @pl.when(first)
                def _land():
                    x_copy(nxt).wait()
                    side_copies(nxt, nxt % 2)[2].wait()
                    pl.when(mode == 1)(lambda: shared_rows(onehot, tables, shared))

                def main_modulated():
                    main()
                    modulate_slabs(
                        view,
                        view,
                        norm_ref.at[0],
                        (shared.at[0], shared.at[1]),
                        factors,
                        tile // parts,
                        part * (tile // parts),
                    )

                shared_now = now & (mode != 0)
                pl.when(shared_now)(main_modulated)
                pl.when(jnp.logical_not(shared_now))(main)
                pl.when(first & (mode == 0))(
                    lambda: modulate(view, view, onehot, tables, norm_ref.at[0], tile)
                )

            def free_stage(step):
                """The staging slot of ``step`` is free once the sends ``slots``
                steps back have left; the ICI drains them while later steps
                compute."""

                @pl.when(step >= slots)
                def _free_stage():
                    for j in range(group):
                        kv_transfer(step - slots, j)[1]()

            def epilogue_step(step):
                """Step's epilogue, unrolled into the caller's block (it overlaps
                the next step's matmul). epilogue_chunk: in chunks of that
                many rows and a shorter last one."""
                index, first_head = place(step)
                epi = epilogue_chunk or tiling.epilogue_rows
                for at in range(0, tile, epi):
                    epilogue(
                        acc.at[step % 2],
                        cos.at[index % 2],
                        sin.at[index % 2],
                        stage_slot(step),
                        first_head,
                        pl.ds(at, min(epi, tile - at)),
                    )

            def send_step(step):
                for j in range(group):
                    kv_transfer(step, j)[0]()

            def finish_step(step):
                epilogue_step(step)
                send_step(step)

            def fetch(step, slot):
                return [
                    copy(
                        wqkv_ref.at[layer, place(step)[1]], w.at[slot], w_sems.at[slot]
                    )
                ]

            def pipelined_stream():
                """The weight-tile ring, each step's matmul with the previous step's
                epilogue in its basic block."""
                # Launch tables, row tile 0, and wqkv[0] before resetting peaks
                # and filling bulk_exchange's head-order table, then modulate
                # row tile 0 while wqkv[0] finishes arriving.
                table_copies = start_prologue()
                for one in fetch(0, 0):
                    one.start()
                prepare_layer_state(layer)
                for one in table_copies:
                    one.wait()
                rows_when(0)
                for one in fetch(0, 0):
                    one.wait()
                if steps > 1:
                    for one in fetch(1, 1):
                        one.start()
                with_ahead(
                    0, lambda: matmul(h.at[0], w.at[0], acc.at[0], tile, sub_rows(tile))
                )
                prefetch_rows(0)

                def step_body(step, carry):
                    slot = step % 2
                    for one in fetch(step, slot):
                        one.wait()

                    @pl.when(step + 1 < steps)
                    def _next():
                        for one in fetch(step + 1, 1 - slot):
                            one.start()

                    free_stage(step - 1)
                    rows_when(step, modulated=True)
                    index, _ = place(step)

                    def main():
                        # The epilogue first: the scheduler fills the matmul around it.
                        epilogue_step(step - 1)
                        matmul(
                            h.at[index % 2],
                            w.at[slot],
                            acc.at[step % 2],
                            tile,
                            sub_rows(tile),
                        )

                    with_ahead(step, main)
                    send_step(step - 1)
                    prefetch_rows(step)
                    return carry

                lax.fori_loop(1, steps, step_body, None)
                free_stage(steps - 1)
                finish_step(steps - 1)

            with scope("A.stream", 2):
                pipelined_stream()
            with scope("A.drain"):
                for step in range(max(steps - slots, 0), steps):
                    for j in range(group):
                        kv_transfer(step, j)[1]()
            # Incoming peer Q/K/V writes are awaited in phase B (``await_kv``)
            # after head_order compaction so that setup overlaps the wait.

        pl.run_scoped(
            scoped,
            pltpu.VMEM((2, tile, hidden), _BF16),
            pltpu.VMEM((2, hidden, group * 3 * dim), wqkv_ref.dtype),
            pltpu.VMEM((2, tile, group * 3 * dim), _F32),
            pltpu.VMEM((slots, group, 3, tile, dim), _BF16),
            pltpu.VMEM((2, tile, dim), _BF16),
            pltpu.VMEM((2, tile, dim), _BF16),
            pltpu.VMEM((tile, TABLE_LANES), _BF16),
            pltpu.VMEM((2, TABLE_LANES, hidden), _BF16),
            # x slots, cos, sin, one-hot, staging (slot, head), two tables.
            pltpu.SemaphoreType.DMA((7 + slots * group,)),
            pltpu.SemaphoreType.DMA((2,)),
            pltpu.VMEM((2, 1, hidden), _F32),
            pltpu.VMEM((tile, 1), _F32),
        )

    # ------------------------------------------------------------ phase B
    def out_pieces(block_q: int) -> int:
        """Pieces of a phase B output tile, each to the device that owns its
        rows: one if the tile divides a device's rows; one a device if it holds
        several devices' whole rows (span_q_tiles); else two halves (the tile
        crosses one device boundary, at its middle: tl.Tiling.fit)."""
        if rows % block_q == 0:
            return 1
        if block_q % rows == 0:
            return block_q // rows
        return 2

    # pylint: disable-next=too-many-statements
    # pylint: disable-next=too-many-arguments
    def phase_b(
        layer: jax.Array,
        parity: jax.Array,
        fixed: bool,
        item_lo: jax.Array,
        item_hi: jax.Array,
        *,
        b_stage=None,
        b_stage_sems=None,
        on_last_item=None,
    ) -> None:
        """Items ``[item_lo, item_hi)`` (in ``head_order``) at one softmax.

        The call starting at ``item_lo == 0`` awaits phase A's incoming Q/K/V
        writes before priming item 0; peer output tiles are awaited in phase C
        after launching independent prologue loads.
        """
        # sum_bounds: the norm weights bound this layer (no sums recorded).
        proven = (meta_ref[1 + layer] & 32) != 0
        # kv_group (the dense walk only; fixed-max, online): each DMA and key
        # step moves that many of the tiling's key tiles, run as the same
        # sub-blocks.
        block_q = tiling.block_q
        block_kv = tiling.block_kv * kv_group[0 if fixed else 1]
        sub_kv = tl.divisor(
            tiling.block_kv,
            tiling.block_kv_compute if fixed else tiling.block_kv_compute_online,
            16,
        )
        q_tiles = rows * devices // block_q
        total_items = local_heads * q_tiles
        pieces = out_pieces(block_q)
        unit = block_q // pieces
        kv_tiles = -(-rows * devices // block_kv)
        real_tiles = (used + block_kv - 1) // block_kv
        # Each head walks the query tiles from just past my own rows, so its
        # last outputs (and the layer's, waited on last) stay on this device.
        if pieces == 1:
            shift = (me + 1) * (rows // block_q) % q_tiles
        else:  # the tile after the one that holds my last row
            shift = (((me + 1) * rows - 1) // block_q + 1) % q_tiles

        def q_tile_of(item):
            return (item % q_tiles + shift) % q_tiles

        if bulk_exchange:
            # While item k q_tiles + t runs, chunk t of my rows of the next head
            # (k + 1) in each peer's order goes to that peer: the chunks span the
            # first half of head k's items, so a peer half a head behind still
            # lands them before head k + 1 starts.
            bulk_rows = min(
                rows_
                for rows_ in range(16, rows + 1, 16)
                if rows % rows_ == 0 and rows // rows_ <= max(1, q_tiles // 2)
            )
            chunks = rows // bulk_rows

        # split_items: the dense walk's items in two loops of one query width
        # each, every head's full-width items in head_order, then each head's
        # tail item. Walk position ``at`` runs item ``item_of(at)``: the query,
        # stage and output slots, the waits and the primes go by position, the
        # head and the query tile by item.
        split = bool(split_items and static_used and tail_rows and q_tiles > 1)
        if split:
            full = q_tiles - 1  # full-width items a head
            middle = item_lo + (item_hi - item_lo) // q_tiles * full
            # The tail query tile's place in a head's walk (``shift``).
            tail_at = ((static_used - 1) // block_q + q_tiles - shift) % q_tiles

        def split_place(at):
            """split_items: walk position ``at``'s item, its head's place in
            head_order, the item's rank among that head's full-width items, and
            whether ``at`` is in the full-width loop."""
            j = at - item_lo
            in_full = at < middle
            rank = j % full
            head = jnp.where(
                in_full,
                item_lo // q_tiles + j // full,
                item_lo // q_tiles + (at - middle),
            )
            tile_at = jnp.where(
                in_full, rank + (rank >= tail_at).astype(jnp.int32), tail_at
            )
            return head * q_tiles + tile_at, head, rank, in_full

        def item_of(at):
            """The item walk position ``at`` runs: ``at`` itself, or under
            split_items its place in the two loops."""
            return split_place(at)[0] if split else at

        # Fixed-max fused PV: compute QK/exp2 sub-blocks into BF16 probability
        # buffers (disjoint VMEM refs for tuned block_kv values in
        # {2048, 3072, 4096, 4608} so the compiler
        # sees no aliasing across chunks and reduces Q weight pushes),
        # accumulate the 1-row softmax denominator once per key tile (only row 0
        # of l_run is read in fixed-max mode), and run one k-outer PV pass
        # ending in a narrow tail group so partial sums stay MRB-resident with
        # minimal post-matmul drain.
        fuse_pv = (
            fixed
            and kv_group[0] == 1
            and block_kv >= 1024
            and block_kv % 512 == 0
            and block_q % 128 == 0
            and block_q <= 5120
            and block_kv * block_q * 2 <= 45 * 2**20
        )
        p_splits = (
            {
                2048: (768, 768, 512),
                3072: (768, 768, 768, 768),
                4096: (1024, 1024, 1024, 1024),
                4608: (2048, 2048, 512),
            }.get(block_kv, ())
            if fuse_pv
            else ()
        )
        # Online rolled sub-blocks: stage one sub-block of bf16 probabilities in
        # VMEM and step unmasked full tiles (and unmasked cut-tile prefixes)
        # with a fori_loop to shrink online-softmax code size and spills.
        use_p_onl = bool(
            (not fixed)
            and sub_kv >= 512
            and sub_kv % 256 == 0
            and block_kv >= 2 * sub_kv
            and block_q <= 5120
            and sub_kv * block_q * 2 <= 6 * 2**20
        )

        # Pre-transpose the next item's query tile into a single [dim, block_q]
        # VMEM slot during the current item's fused cut-tile PV so fixed-max QK
        # avoids per-tile RHS transpose pushes into the MXU.
        _qt_cut = bool(static_used and static_used % block_kv != 0)
        _qt_subs = cut_subs[0 if fixed else 1] or block_kv // sub_kv
        _qt_full_s = block_kv // sub_kv
        _qt_nsubs = _qt_subs if (_qt_cut and _qt_subs < _qt_full_s) else _qt_full_s
        _qt_ff_tot = (_qt_nsubs - 1) * sub_kv + (cut_keys or sub_kv)
        _qt_full = (q_tiles - 1) if split else q_tiles
        qt_ov = bool(
            fuse_pv
            and _qt_cut
            and zero_ahead
            and not clear_tail
            and (split or not tail_rows)
            and 512 <= _qt_ff_tot <= block_kv
            and _qt_ff_tot % 128 == 0
            and (not bulk_exchange or chunks < _qt_full)
        )

        def _pv_groups2(width: int):
            if width <= 2560:
                return ((0, width),)
            half_w = min(2560, ((width + 1) // 2 + 511) // 512 * 512)
            return ((0, half_w), (half_w, width - half_w))

        def _pv_groups(width: int):
            # Place any odd 256-column tile in the first PV group and end with
            # a narrow tail group (512 cols when 256-aligned, else 384) so both
            # MXUs finish together with a small final accumulator drain.
            if width <= 2560:
                return ((0, width),)
            half_w = min(2560, ((width + 1) // 2 + 511) // 512 * 512)
            rem = width - half_w
            if rem > 1024 and rem % 128 == 0:
                if rem % 256 == 0 and (rem // 256) % 2 == 1 and half_w >= 512:
                    half_w -= 256
                    rem += 256
                tail = 512 if rem % 256 == 0 else 384
                return ((0, half_w), (half_w, rem - tail), (width - tail, tail))
            return ((0, half_w), (half_w, rem))

        # pylint: disable-next=too-many-statements
        def scoped(q, k, m_run, l_run, o_run, sems, *extra):
            extra_i = 0
            if b_stage is None:
                stage = extra[extra_i]
                extra_i += 1
            else:
                stage = b_stage
            # sum_bounds: a copy of an item's final sum and max rows.
            if sum_bounds:
                sums_copy = extra[extra_i]
                extra_i += 1
            if p_splits:
                p_refs = tuple(extra[extra_i : extra_i + len(p_splits)])
                extra_i += len(p_splits)
                p_buf = None
            elif fuse_pv:
                p_buf = extra[extra_i]
                extra_i += 1
                p_refs = ()
            else:
                p_buf = None
                p_refs = ()
            p_onl = extra[extra_i] if use_p_onl else None
            if use_p_onl:
                extra_i += 1
            q_t = extra[extra_i] if qt_ov else None

            def kv_copy(head, index, slot):
                """The K and V rows of key tile ``index`` in one strided copy."""
                rs = pl.ds(index * block_kv, block_kv)
                return copy(
                    kv_ref.at[parity, head, pl.ds(1, 2), rs], k.at[slot], sems.at[slot]
                )

            def keys_of(slot, keys):
                return k[slot, 0, keys, :]

            def values_of(slot, keys):
                return k[slot, 1, keys, :]

            def q_copy(item, at=None):
                """Item's query tile into the query slot of walk position ``at``
                (None: ``item``)."""
                at = item if at is None else at
                head, q_start = head_order[item // q_tiles], q_tile_of(item) * block_q
                window = kv_ref.at[parity, head, 0, pl.ds(q_start, block_q)]
                return copy(window, q.at[at % 2], sems.at[6 + at % 2])

            def span(item):
                """An item's head, query tile, whether it is real, its first key
                tile and its count of key tiles.

                A query tile with any real row sees the real keys, ``[0, used)``,
                so its padding rows (never read) get finite garbage; a tile of
                padding rows sees the padding keys.
                """
                q_tile = q_tile_of(item)
                head, q_start = head_order[item // q_tiles], q_tile * block_q
                real = q_start < used
                lo = jnp.where(real, 0, used // block_kv)
                hi = jnp.where(real, real_tiles, kv_tiles)
                return head, q_tile, real, lo, hi - lo

            def out_transfer(item, at=None):
                """Item's output tile -> the device(s) that own its rows, at its
                head's columns (``computed_head``): one piece, or two halves when
                the tile crosses a device boundary there. From the stage slot of
                walk position ``at`` (None: ``item``)."""
                head, start = head_order[item // q_tiles], q_tile_of(item) * block_q
                slot = (item if at is None else at) % 2
                parts = []
                for piece in range(pieces):
                    first = start + piece * unit
                    owner = first // rows
                    window = attn_ref.at[
                        parity,
                        pl.ds(first - owner * rows, unit),
                        pl.ds(computed_head(head) * dim, dim),
                    ]
                    parts.append(
                        transfer(
                            stage.at[slot, pl.ds(piece * unit, unit)],
                            window,
                            (
                                sems.at[4 + slot]
                                if b_stage_sems is None
                                else b_stage_sems.at[slot]
                            ),
                            attn_send.at[slot],
                            attn_recv.at[parity],
                            owner,
                        )
                    )

                def start_all():
                    for begin, _ in parts:
                        begin()

                def wait_all():
                    for _, end in parts:
                        end()

                return start_all, wait_all

            def prime(item, slot, at=None):
                """Starts an item's query tile (into walk position ``at``'s slot) and
                its first key tile into ``slot``."""
                head, _, _, lo, _ = span(item)
                q_copy(item, at).start()
                # ``lo + 0``: the walk's first key tile, as later steps index it
                # (``lo + index``), which keeps the lowered program unchanged.
                kv_copy(head, lo + 0, slot).start()

            def bulk_copy(owner, head, chunk):
                """bulk_exchange: chunk ``chunk`` of my rows of ``owner``'s local
                ``head``, kv_mine -> the owner's kv_ref."""
                rs = pl.ds(chunk * bulk_rows, bulk_rows)
                return pltpu.make_async_remote_copy(
                    kv_mine_ref.at[owner, head, :, rs],
                    kv_ref.at[
                        parity, head, :, pl.ds(me * rows + chunk * bulk_rows, bulk_rows)
                    ],
                    bulk_send.at[0],
                    kv_recv.at[parity, head],
                    device_id=device(owner),
                )

            def bulk_sends(item, also=None):
                """bulk_exchange: ``(start, wait)`` of item ``k q_tiles + t``'s
                sends, chunk ``t`` of head ``k + 1`` of every peer's order (only
                where ``also`` holds, if given)."""
                k, t = item // q_tiles, item % q_tiles
                live = (k + 1 < local_heads) & (t < chunks)
                if also is not None:
                    live = live & also

                def start():
                    if devices == 8:
                        # Skip me ^ 1 (already sent directly over D2D in phase A).
                        for mask in range(2, devices):
                            owner = me ^ mask
                            bulk_copy(owner, orders[owner, k + 1], t).start()
                    else:
                        for offset in range(1, devices):
                            owner = (me + offset) % devices
                            bulk_copy(owner, orders[owner, k + 1], t).start()

                def wait():
                    # Every send is one chunk: any descriptor of one waits for it.
                    n_send = devices - 2 if devices == 8 else devices - 1
                    for _ in range(n_send):
                        bulk_copy(me, 0, 0).wait_send()

                return (lambda: pl.when(live)(start)), (lambda: pl.when(live)(wait))

            def await_head(item, first=None):
                """bulk_exchange, before ``item``'s prime: the first item of a later
                head in my order waits for every peer's rows of that head.
                ``first``: whether ``item`` is its head's first (None: its first
                query tile)."""
                first = item % q_tiles == 0 if first is None else first

                @pl.when(first & (item >= q_tiles))
                def _await():
                    head = head_order[item // q_tiles]
                    with scope("B.head"):
                        await_all(
                            kv_ref.at[parity, head, :, pl.ds(0, rows * (devices - 1))],
                            bulk_send.at[0],
                            kv_recv.at[parity, head],
                        )

            def sends(at):
                """bulk_exchange: the sends of walk position ``at``: item ``at``'s,
                or under split_items chunk ``r`` of head ``k + 1`` at head k's r-th
                full-width item (chunks <= full: every chunk before head k + 1's
                first item), none at a tail item."""
                if not split:
                    return bulk_sends(at)
                _, head, rank, in_full = split_place(at)
                return bulk_sends(head * q_tiles + rank, in_full)

            def await_at(at):
                """bulk_exchange: ``await_head`` before priming walk position
                ``at``; under split_items its head's first item is its first
                full-width one."""
                if not split:
                    await_head(at)
                    return
                item, _, rank, in_full = split_place(at)
                await_head(item, in_full & (rank == 0))

            # The cut key tile's sub-blocks that hold real keys (static used);
            # the rest of that tile is padding no real row sees.
            subs_cut = cut_subs[0 if fixed else 1] or block_kv // sub_kv
            # Of those, the leading ones that hold real keys only: a real item
            # runs them unmasked.
            full_cut = cut_full[0 if fixed else 1]

            # pylint: disable-next=too-many-arguments
            def update(
                at,
                slot,
                k_start,
                real,
                masked,
                width=block_q,
                subs=None,
                first=False,
                clear=0,
                last_keys=0,
                finalize=False,
            ):
                """One key tile, as ``block_kv / sub_kv`` sub-blocks (the first
                ``subs``), for the first ``width`` query rows of the query slot of
                walk position ``at``; ``masked`` masks every sub-block but the first
                ``clear``. ``last_keys``
                (cut_keys): the last sub-block runs only its first that many keys.

                The item's ``first`` tile, its state unset, writes the running
                state from its first sub-block instead of adding to a zero
                fill, and online the running max and sum stay in registers through
                the sub-blocks, loaded and stored once a tile. The same bits: ``0 +
                x`` is ``x`` (no sum of probabilities is -0), and online the first
                sub-block's max starts from the mask value as on the zero fill, its
                alpha scaling only zeros.
                """
                cols = slice(0, width)
                shape = (l_run.shape[0], width)
                carry = not fixed
                n_subs = subs or block_kv // sub_kv
                roll_onl = bool(
                    use_p_onl
                    and not masked
                    and not first
                    and subs is None
                    and not last_keys
                )
                roll_onl_cut = bool(
                    use_p_onl
                    and masked
                    and not first
                    and clear >= 2
                    and (not last_keys or clear < n_subs)
                )
                m = l = None
                if carry and not first and not roll_onl and not roll_onl_cut:
                    m, l = m_run[:, cols], l_run[:, cols]

                def size(start):
                    """Keys of the sub-block at ``start`` (a static start)."""
                    if last_keys and start == (n_subs - 1) * sub_kv:
                        return last_keys
                    return sub_kv

                def qk(start):
                    # Scores transposed, [sub_kv, block_q], in log2 units: the softmax
                    # reductions run down sublanes; the running max and sum are lane
                    # rows.
                    return lax.dot_general(
                        keys_of(slot, pl.ds(start, size(start))),
                        q[at % 2, cols, :],
                        _CONTRACT_LAST,
                        preferred_element_type=_F32,
                    )

                def one(start, scores, masked, fresh, m, l):
                    """Sub-block ``start``'s update from its ``scores``: the new
                    carried (m, l) of the online softmax, else (None, None)."""
                    keys = pl.ds(start, size(start))
                    if masked:
                        # Real tiles see keys below ``used``, padding tiles the rest.
                        key = lax.broadcasted_iota(jnp.int32, (size(start), 1), 0)
                        visible = (key + k_start + start < used) == real
                    if fixed:
                        bias = _FIXED_M
                        if masked and mask_scores:
                            # A masked key subtracts +inf instead (a per-key column):
                            # exp2(-inf) is the select's +0, every visible score the same
                            # difference, so the same probabilities with no select.
                            probs = jnp.exp2(scores - jnp.where(visible, bias, jnp.inf))
                        else:
                            probs = jnp.exp2(scores - bias)
                            if masked:
                                probs = jnp.where(visible, probs, 0.0)
                        weights_bf16 = probs.astype(_BF16)
                        if fresh:
                            # The first sub-block writes, the rest add in VMEM as below:
                            # here a sum carried in registers schedules worse.
                            l_run[:, cols] = jnp.broadcast_to(
                                probs.sum(axis=0, keepdims=True), shape
                            )
                            o_run[:, cols] = lax.dot_general(
                                values_of(slot, keys),
                                weights_bf16,
                                _CONTRACT_FIRST,
                                preferred_element_type=_F32,
                            )
                            return m, l
                        l_run[:, cols] += probs.sum(axis=0, keepdims=True)
                        # Every sub-block start is a static int (the sub-blocks are
                        # unrolled), so this rounding guard sees every key tile.
                        if start and start % tiling.block_kv == 0:
                            # kv_group: a later key tile of a group adds its P V to the
                            # output as its own key step would, not summed with the tile
                            # before it in the MXU first (the compiler folds o + a + b into
                            # o + (a + b)): an identity select it cannot see through.
                            product = lax.dot_general(
                                values_of(slot, keys),
                                weights_bf16,
                                _CONTRACT_FIRST,
                                preferred_element_type=_F32,
                            )
                            o_run[:, cols] = (
                                jnp.where(used > 0, o_run[:, cols], 0.0) + product
                            )
                            return m, l
                        o_run[:, cols] += lax.dot_general(
                            values_of(slot, keys),
                            weights_bf16,
                            _CONTRACT_FIRST,
                            preferred_element_type=_F32,
                        )
                        return m, l
                    # Masked keys never enter the max: a fused multiply-add would turn
                    # ``huge - huge`` into its residual.
                    if masked and mask_scores:
                        # s - 0 is s, s - inf is -inf (scores are finite): the select's
                        # values from a per-key column; exp2(top - m) is then the
                        # probabilities' select too (m is finite: at least the mask
                        # value), so a masked sub-block has no select left.
                        top = scores - jnp.where(visible, 0.0, jnp.inf)
                    else:
                        top = jnp.where(visible, scores, -jnp.inf) if masked else scores
                    live = top if masked and mask_scores else scores
                    if carry:
                        m_prev = jnp.full(shape, _MASK_VALUE, _F32) if fresh else m
                        m = jnp.maximum(m_prev, top.max(axis=0, keepdims=True))
                        probs = jnp.exp2(live - m[0:1])
                        if masked and not mask_scores:
                            probs = jnp.where(visible, probs, 0.0)
                        total = probs.sum(axis=0, keepdims=True)
                        k_len = size(start)
                        if (
                            k_len >= 512
                            and k_len % 256 == 0
                            and width % 128 == 0
                            and width <= 5120
                        ):
                            p_bf16 = probs.astype(_BF16)
                            if fresh:
                                l = jnp.broadcast_to(total, shape)
                                alpha = None
                            else:
                                alpha = jnp.exp2(m_prev - m)
                                l = alpha * l + total
                            for c0, cw in _pv_groups2(width):
                                cs = pl.ds(c0, cw)
                                pv_acc = lax.dot_general(
                                    values_of(slot, pl.ds(start, 256)),
                                    p_bf16[0:256, c0 : c0 + cw],
                                    _CONTRACT_FIRST,
                                    preferred_element_type=_F32,
                                )
                                for k0 in range(256, k_len, 256):
                                    pv_step = lax.dot_general(
                                        values_of(slot, pl.ds(start + k0, 256)),
                                        p_bf16[k0 : k0 + 256, c0 : c0 + cw],
                                        _CONTRACT_FIRST,
                                        preferred_element_type=_F32,
                                    )
                                    pv_acc = pv_step + pv_acc
                                if fresh:
                                    o_run[:, cs] = pv_acc
                                else:
                                    o_run[:, cs] = (
                                        alpha[0:1, c0 : c0 + cw] * o_run[:, cs] + pv_acc
                                    )
                            return m, l
                        product = lax.dot_general(
                            values_of(slot, keys),
                            probs.astype(_BF16),
                            _CONTRACT_FIRST,
                            preferred_element_type=_F32,
                        )
                        if fresh:
                            l = jnp.broadcast_to(total, shape)
                            o_run[:, cols] = product
                        else:
                            alpha = jnp.exp2(m_prev - m)
                            l = alpha * l + total
                            o_run[:, cols] = alpha[0:1] * o_run[:, cols] + product
                        return m, l
                    m_prev = m_run[:, cols]
                    m_next = jnp.maximum(m_prev, top.max(axis=0, keepdims=True))
                    probs = jnp.exp2(live - m_next[0:1])
                    if masked and not mask_scores:
                        probs = jnp.where(visible, probs, 0.0)
                    alpha = jnp.exp2(m_prev - m_next)
                    l_run[:, cols] = alpha * l_run[:, cols] + probs.sum(
                        axis=0, keepdims=True
                    )
                    # V^T P: [D, block_q], the output transposed like the scores.
                    o_run[:, cols] = alpha[0:1] * o_run[:, cols] + lax.dot_general(
                        values_of(slot, keys),
                        probs.astype(_BF16),
                        _CONTRACT_FIRST,
                        preferred_element_type=_F32,
                    )
                    m_run[:, cols] = m_next
                    return m, l

                def _p_slice(k0, klen, cs):
                    if not p_refs:
                        return p_buf[pl.ds(k0, klen), cs]
                    off = 0
                    for sz, pref in zip(p_splits, p_refs):
                        if k0 < off + sz:
                            return pref[pl.ds(k0 - off, klen), cs]
                        off += sz
                    raise ValueError(f"k0={k0} out of range for {p_splits}")

                def _run_pv(total_k, fin=False, v_off=0):
                    for c0, cw in _pv_groups(width):
                        cs = pl.ds(c0, cw)
                        k0_len = min(256, total_k)
                        pv_acc = lax.dot_general(
                            values_of(slot, pl.ds(v_off, k0_len)),
                            _p_slice(0, k0_len, cs),
                            _CONTRACT_FIRST,
                            preferred_element_type=_F32,
                        )
                        for k0 in range(256, total_k, 256):
                            klen = min(256, total_k - k0)
                            pv_step = lax.dot_general(
                                values_of(slot, pl.ds(v_off + k0, klen)),
                                _p_slice(k0, klen, cs),
                                _CONTRACT_FIRST,
                                preferred_element_type=_F32,
                            )
                            # Keep pv_step on the LHS so pv_acc folds into the
                            # matmul accumulator in forward k order.
                            pv_acc = pv_step + pv_acc
                        if fin:
                            # Overlap each group's normalize, cast, transpose,
                            # and next-item zeroing under the next group's PV.
                            tot_cs = pv_acc if first else o_run[:, cs] + pv_acc
                            norm_cs = tot_cs / l_run[0:1, cs]
                            if cast_first:
                                stage[at % 2, cs, :] = norm_cs.astype(_BF16).T
                            else:
                                stage[at % 2, cs, :] = norm_cs.T.astype(_BF16)
                            o_run[:, cs] = jnp.zeros((dim, cw), _F32)
                        elif first:
                            o_run[:, cs] = pv_acc
                        else:
                            # Keep o_run on the LHS so the VMEM load is not
                            # hoisted ahead of k=0.
                            o_run[:, cs] = o_run[:, cs] + pv_acc

                if fuse_pv and not masked and subs is None and not last_keys:
                    total_keys = n_subs * sub_kv

                    def qk_f(start, length):
                        if qt_ov:
                            return lax.dot_general(
                                keys_of(slot, pl.ds(start, length)),
                                q_t[:, cols],
                                (((1,), (0,)), ((), ())),
                                preferred_element_type=_F32,
                            )
                        return lax.dot_general(
                            keys_of(slot, pl.ds(start, length)),
                            q[at % 2, cols, :],
                            _CONTRACT_LAST,
                            preferred_element_type=_F32,
                        )

                    # Fixed-max has no row-max barrier, so compute exp2 right
                    # after each QK sub-block to avoid buffering a second F32
                    # score tile in VMEM.
                    # Roll the narrow tail-width tile into two halves for
                    # >=4608-key 3-ref tiles so the full-width and tail-width
                    # loops fit together in instruction memory without an
                    # overlay swap stall, while keeping 4-ref 4096-key layouts
                    # free of register-spill pressure.
                    if (
                        p_refs
                        and first is False
                        and width < block_q
                        and total_keys >= 4608
                        and total_keys % 512 == 0
                    ):
                        half_k = total_keys // 2

                        def _tail_half(hi, _):
                            kb = pl.multiple_of(hi * half_k, 256)
                            lt = None
                            f_off = 0
                            for f_len, p_ref in zip(p_splits, p_refs):
                                if f_off < half_k:
                                    take = min(f_len, half_k - f_off)
                                    probs = jnp.exp2(qk_f(kb + f_off, take) - _FIXED_M)
                                    p_ref[pl.ds(0, take), cols] = probs.astype(_BF16)
                                    s_row = probs.sum(axis=0, keepdims=True)
                                    lt = s_row if lt is None else lt + s_row
                                f_off += f_len
                            l_run[0:1, cols] = l_run[0:1, cols] + lt
                            _run_pv(half_k, v_off=kb)
                            return None

                        lax.fori_loop(0, 2, _tail_half, None)
                        return

                    l_tile = None
                    if p_refs:
                        f_off = 0
                        for f_len, p_ref in zip(p_splits, p_refs):
                            probs = jnp.exp2(qk_f(f_off, f_len) - _FIXED_M)
                            p_ref[:, cols] = probs.astype(_BF16)
                            s_row = probs.sum(axis=0, keepdims=True)
                            l_tile = s_row if l_tile is None else l_tile + s_row
                            f_off += f_len
                    else:
                        for f_start in range(0, total_keys, 512):
                            probs = jnp.exp2(qk_f(f_start, 512) - _FIXED_M)
                            p_buf[pl.ds(f_start, 512), cols] = probs.astype(_BF16)
                            s_row = probs.sum(axis=0, keepdims=True)
                            l_tile = s_row if l_tile is None else l_tile + s_row
                    l_run[0:1, cols] = l_tile if first else l_run[0:1, cols] + l_tile
                    _run_pv(total_keys)
                    return

                if (
                    fuse_pv
                    and masked
                    and real is True
                    and static_used
                    and isinstance(k_start, numbers.Integral)
                ):
                    cut_total = (n_subs - 1) * sub_kv + (last_keys or sub_kv)
                    if 512 <= cut_total <= block_kv and cut_total % 128 == 0:
                        in_cut_floor = ((static_used - 1) // 128) * 128 - int(k_start)
                        c_chunks = []
                        if p_refs:
                            c_off = 0
                            for rl_c, p_ref in zip(p_splits, p_refs):
                                if c_off < cut_total:
                                    c_chunks.append(
                                        (
                                            c_off,
                                            min(rl_c, cut_total - c_off),
                                            p_ref,
                                        )
                                    )
                                c_off += rl_c
                        else:
                            pos = 0
                            while pos + 512 <= cut_total:
                                c_chunks.append((pos, 512, p_buf))
                                pos += 512
                            rem = cut_total - pos
                            if rem > 0:
                                if c_chunks and rem <= 256:
                                    ps, pln, pr = c_chunks[-1]
                                    c_chunks[-1] = (ps, pln + rem, pr)
                                else:
                                    c_chunks.append((pos, rem, p_buf))

                        def qk_c(start, length):
                            if qt_ov:
                                return lax.dot_general(
                                    keys_of(slot, pl.ds(start, length)),
                                    q_t[:, cols],
                                    (((1,), (0,)), ((), ())),
                                    preferred_element_type=_F32,
                                )
                            return lax.dot_general(
                                keys_of(slot, pl.ds(start, length)),
                                q[at % 2, cols, :],
                                _CONTRACT_LAST,
                                preferred_element_type=_F32,
                            )

                        l_tile = None
                        for c_start, c_len, p_ref in c_chunks:
                            scores = qk_c(c_start, c_len)
                            if c_start + c_len > in_cut_floor:
                                key = lax.broadcasted_iota(jnp.int32, (c_len, 1), 0)
                                vis = key + k_start + c_start < used
                                probs = (
                                    jnp.exp2(scores - jnp.where(vis, _FIXED_M, jnp.inf))
                                    if mask_scores
                                    else jnp.where(
                                        vis, jnp.exp2(scores - _FIXED_M), 0.0
                                    )
                                )
                            else:
                                probs = jnp.exp2(scores - _FIXED_M)
                            if p_refs:
                                p_ref[pl.ds(0, c_len), cols] = probs.astype(_BF16)
                            else:
                                p_ref[pl.ds(c_start, c_len), cols] = probs.astype(_BF16)
                            s_row = probs.sum(axis=0, keepdims=True)
                            l_tile = s_row if l_tile is None else l_tile + s_row
                        l_run[0:1, cols] = (
                            l_tile if first else l_run[0:1, cols] + l_tile
                        )
                        if finalize:
                            if sum_bounds:
                                sums_copy[0:1, :] = l_run[0:1, :]
                            if width < block_q:
                                pad_w = block_q - width
                                stage[at % 2, width:, :] = jnp.zeros(
                                    (pad_w, dim), _BF16
                                )
                                o_run[:, width:] = jnp.zeros((dim, pad_w), _F32)
                        if finalize and qt_ov:
                            q_t[:, :] = q[(at + 1) % 2, :, :].T
                        _run_pv(cut_total, finalize)
                        if finalize:
                            l_run[...] = jnp.zeros(l_run.shape, _F32)
                            if tail_rows:
                                nxt_tail = (
                                    q_tile_of(item_of(at + 1)) == (used - 1) // block_q
                                )
                                pad_s = (l_run.shape[0], block_q - tail_rows)
                                l_run[:, tail_rows:] = jnp.where(
                                    nxt_tail,
                                    jnp.ones(pad_s, _F32),
                                    jnp.zeros(pad_s, _F32),
                                )
                        return

                if roll_onl or roll_onl_cut:

                    def _onl_sub(si, _):
                        s0 = si * sub_kv
                        sc = lax.dot_general(
                            keys_of(slot, pl.ds(s0, sub_kv)),
                            q[at % 2, cols, :],
                            _CONTRACT_LAST,
                            preferred_element_type=_F32,
                        )
                        mp = m_run[:, cols]
                        mn = jnp.maximum(mp, sc.max(axis=0, keepdims=True))
                        pr = jnp.exp2(sc - mn[0:1])
                        p_onl[:, cols] = pr.astype(_BF16)
                        tot = pr.sum(axis=0, keepdims=True)
                        alpha = jnp.exp2(mp - mn)
                        l_run[:, cols] = alpha * l_run[:, cols] + tot
                        for c0, cw in _pv_groups2(width):
                            cs = pl.ds(c0, cw)
                            acc = lax.dot_general(
                                values_of(slot, pl.ds(s0, 256)),
                                p_onl[pl.ds(0, 256), cs],
                                _CONTRACT_FIRST,
                                preferred_element_type=_F32,
                            )
                            for k0 in range(256, sub_kv, 256):
                                step = lax.dot_general(
                                    values_of(slot, pl.ds(s0 + k0, 256)),
                                    p_onl[pl.ds(k0, 256), cs],
                                    _CONTRACT_FIRST,
                                    preferred_element_type=_F32,
                                )
                                acc = step + acc
                            o_run[:, cs] = alpha[0:1, c0 : c0 + cw] * o_run[:, cs] + acc
                        m_run[:, cols] = mn
                        return None

                    if roll_onl:
                        lax.fori_loop(0, n_subs, _onl_sub, None)
                        return
                    lax.fori_loop(0, clear, _onl_sub, None)
                    m, l = m_run[:, cols], l_run[:, cols]
                    for start in range(clear * sub_kv, n_subs * sub_kv, sub_kv):
                        m, l = one(start, qk(start), True, False, m, l)
                    m_run[:, cols], l_run[:, cols] = m, l
                    return

                # Online: the next sub-block's scores are issued before this one's
                # max, so the MXU runs under the reductions.
                ahead = not fixed
                starts = range(0, n_subs * sub_kv, sub_kv)
                pending = qk(starts[0]) if ahead and len(starts) else None
                for index, start in enumerate(starts):
                    if ahead:
                        scores = pending
                        if index + 1 < len(starts):
                            pending = qk(starts[index + 1])
                    else:
                        scores = qk(start)
                    m, l = one(
                        start,
                        scores,
                        masked and start // sub_kv >= clear,
                        first and start == 0,
                        m,
                        l,
                    )
                if carry:
                    m_run[:, cols], l_run[:, cols] = m, l

            def visit(item, slot, k_start, real, masked, fresh=False):
                """``update`` with the traced ``masked``, on the last real query
                tile's ``tail_rows`` rows only when it has no more real ones.

                The item's first tile where ``fresh`` (True, or traced: both
                kinds of ``update``, each where it holds).
                """
                tail = (q_tile_of(item) == (used - 1) // block_q) if tail_rows else None
                narrow = subs_cut < block_kv // sub_kv
                split = narrow or full_cut > 0
                firsts = (fresh,) if isinstance(fresh, bool) else (True, False)
                for cut in (True, False):
                    for width in (block_q, tail_rows) if tail_rows else (block_q,):
                        for short in (True, False) if cut and split else (False,):
                            when = masked if cut else ~masked
                            if tail is not None:
                                when = when & (tail if width == tail_rows else ~tail)
                            if cut and split:
                                # A real tile's cut tile: only its real sub-blocks, the
                                # leading all-real ones unmasked.
                                when = when & (real if short else ~real)
                            args = (
                                item,
                                slot,
                                k_start,
                                real,
                                cut,
                                width,
                                subs_cut if short and narrow else None,
                            )
                            clear = full_cut if short else 0
                            for first in firsts:
                                gate = when
                                if len(firsts) > 1:
                                    gate = gate & (fresh if first else ~fresh)
                                pl.when(gate)(
                                    functools.partial(
                                        update, *args, first=first, clear=clear
                                    )
                                )

            def zero_runs(item):
                """The running state an item starts from: the max at the mask value,
                the sum and the output zero."""
                if not fixed:
                    m_run[...] = jnp.full(m_run.shape, _MASK_VALUE, _F32)
                l_run[...] = jnp.zeros(l_run.shape, _F32)
                o_run[...] = jnp.zeros(o_run.shape, _F32)
                if tail_rows:
                    # The tail tile's rows past tail_rows (padding) never update: a
                    # finite 0 / 1 for them.

                    def pad_sums():
                        l_run[:, tail_rows:] = jnp.ones(
                            (l_run.shape[0], block_q - tail_rows), _F32
                        )

                    pl.when(q_tile_of(item) == (used - 1) // block_q)(pad_sums)

            merge_online_split = bool(split and not fixed and use_p_onl)

            def zero_state(item):
                """zero_ahead: ``zero_runs(item)`` with no branch (the tail tile's
                padding sums by a select), so it shares the previous item's
                epilogue block: the same state."""
                if not fixed:
                    m_run[...] = jnp.full(m_run.shape, _MASK_VALUE, _F32)
                l_run[...] = jnp.zeros(l_run.shape, _F32)
                o_run[...] = jnp.zeros(o_run.shape, _F32)
                if tail_rows and not merge_online_split:
                    tail = q_tile_of(item) == (used - 1) // block_q
                    l_run[:, tail_rows:] = jnp.where(
                        tail,
                        jnp.ones((l_run.shape[0], block_q - tail_rows), _F32),
                        jnp.zeros((l_run.shape[0], block_q - tail_rows), _F32),
                    )

            def pad_tail():
                """``zero_runs``'s state of the tail tile's padding rows, which no
                update writes."""
                pad = (l_run.shape[0], block_q - tail_rows)
                if not fixed:
                    m_run[:, tail_rows:] = jnp.full(pad, _MASK_VALUE, _F32)
                l_run[:, tail_rows:] = jnp.ones(pad, _F32)
                o_run[:, tail_rows:] = jnp.zeros((dim, block_q - tail_rows), _F32)

            def item_body(item: jax.Array, base: jax.Array) -> jax.Array:
                # ``base``: the ring slot the previous item primed this item's first
                # key tile into, with its query tile, during its last key tile.
                if bulk_exchange:
                    bulk_sends(item)[0]()
                head, _, real, lo, count = span(item)
                # The first key tile writes the running state, so only the tail
                # tile's padding rows start from the zero fill.
                if tail_rows:
                    tail = q_tile_of(item) == (used - 1) // block_q
                    pl.when(tail)(pad_tail)
                q_copy(item).wait()
                # The keys a tile sees are cut at ``used`` only in one key tile: a
                # real tile's last real one, a padding tile's first.
                cut = (used % block_kv != 0) & (~real)
                cut_real = (used % block_kv != 0) & real

                def prime_after(slot):
                    """Primes the next item into ``1 - slot``, the slot no key tile of
                    this item refills."""
                    if bulk_exchange:

                        def prime_next():
                            await_head(item + 1)
                            prime(item + 1, 1 - slot)

                        pl.when(item + 1 < item_hi)(prime_next)
                    else:
                        pl.when(item + 1 < item_hi)(lambda: prime(item + 1, 1 - slot))
                    if on_last_item is not None:
                        pl.when(item + 1 == total_items)(on_last_item)

                def kv_body(index, slot, fresh=False):
                    """One key tile: the last primes the next item, and the first
                    (peeled) writes the running state where ``fresh``."""
                    now = lo + index
                    kv_copy(head, now, slot).wait()

                    @pl.when(index + 1 < count)
                    def _next():
                        kv_copy(head, lo + (index + 1), 1 - slot).start()

                    pl.when(index + 1 == count)(lambda: prime_after(slot))
                    masked = (cut & (index == 0)) | (cut_real & (now == real_tiles - 1))
                    visit(item, slot, now * block_kv, real, masked, fresh)
                    return 1 - slot

                after = kv_body(0, base, True)
                slot = 1 - lax.fori_loop(1, count, kv_body, after)
                finish_item(item)
                return 1 - slot

            def placed_transfer(at):
                """``out_transfer`` of walk position ``at``'s item."""
                return out_transfer(item_of(at), at)

            def written_rows(item):
                """``[1, block_q]``: the query rows of ``item`` whose attention
                counts. In the tail tile (that of the last real row) those up to
                ``used`` rounded up to 128 (``clear_tail``: the loops may run
                more), else the first ``tail_rows``; in the others all."""
                lanes = lax.broadcasted_iota(jnp.int32, (1, block_q), 1)
                tail = q_tile_of(item) == (used - 1) // block_q
                count = tail_rows
                if clear_tail:
                    count = (((used - 1) % block_q) // 128 + 1) * 128
                return (lanes < count) | ~tail

            def finish_item(at, then=None, clear=False):
                """The output of walk position ``at``'s item: two positions back's
                transfers waited, o / l into its stage slot and out to the query
                tile's owner. ``then``: run after o / l are read, before the
                transfer starts (zero_ahead: the next item's state, in this block).
                ``clear``: zeros for the rows ``written_rows`` leaves out, as where
                no update writes them."""
                pl.when(at >= item_lo + 2)(placed_transfer(at - 2)[1])
                if bulk_exchange:
                    pl.when(at >= item_lo + 2)(sends(at - 2)[1])
                out = o_run[...] / l_run[0:1]
                if clear:
                    out = jnp.where(written_rows(item_of(at)), out, 0.0)
                if cast_first:  # the same bf16 values, transposed packed
                    stage[at % 2] = out.astype(_BF16).T
                else:
                    stage[at % 2] = out.T.astype(_BF16)
                if merge_online_split and not clear:
                    # Online fallback shares one full-width loop; clear the
                    # unused tail-tile padding rows before transfer so outputs
                    # match the narrowed tail-width loop bit-for-bit.
                    def _zero_tail_pad():
                        stage[at % 2, tail_rows:, :] = jnp.zeros(
                            (block_q - tail_rows, dim), _BF16
                        )

                    pl.when(at >= middle)(_zero_tail_pad)
                if sum_bounds:
                    # A copy of the final sum (and max) rows in this block, before
                    # ``then`` (zero_ahead) clears them; the recording branches
                    # off after the transfer starts, so the block stays whole.
                    sums_copy[0:1, :] = l_run[0:1, :]
                    if not fixed:
                        sums_copy[1:2, :] = m_run[0:1, :]
                if then is not None:
                    then()
                placed_transfer(at)[0]()
                if sum_bounds:
                    pl.when(~proven)(functools.partial(record_sums, item_of(at)))

            def record_sums(item):
                """sum_bounds: the largest and the largest reciprocal of the
                fixed-max sums (``l``; online ``l * 2^(m - _FIXED_M)``, the sum a
                fixed max would take) of item's rows into ``peaks`` [0] and [1],
                row 0, at its head's lane: maxed over the head's items (zeroed
                each layer). Padding rows count too: the next layer's cut key
                tile reads their keys and values at weight 0, where a NaN or inf
                would still reach the real rows. Only the tail tile's rows
                ``written_rows`` leaves out do not count: they hold zeros. A sum that is not finite reads
                +inf (its reciprocal 0), a zero sum's reciprocal +inf."""
                head = head_order[item // q_tiles]
                sums = sums_copy[0:1, :]
                if not fixed:
                    sums = sums * jnp.exp2(sums_copy[1:2, :] - _FIXED_M)
                sums = jnp.where(jnp.abs(sums) < jnp.inf, sums, jnp.inf)
                recips = 1.0 / sums
                if tail_rows or clear_tail:
                    written = written_rows(item)
                    sums = jnp.where(written, sums, 0.0)
                    recips = jnp.where(written, recips, 0.0)
                top = jnp.max(sums, axis=1, keepdims=True)
                inv = jnp.max(recips, axis=1, keepdims=True)
                lane = lax.broadcasted_iota(jnp.int32, (1, TABLE_LANES), 1)
                hit = lane == computed_head(head)
                for k, value in ((0, top), (1, inv)):
                    peaks[k, 0:1, :] = jnp.maximum(
                        peaks[k, 0:1, :], jnp.where(hit, value, 0.0)
                    )

            def static_item(
                at: jax.Array, base: jax.Array, width: int = 0
            ) -> jax.Array:
                """static_used: every item is real and walks key tiles 0 .. last
                (``used`` static), the last cut iff ``used`` is not a multiple of
                block_kv. One loop per query width, its body one softmax variant
                (a small loop body), then the last tile peeled. ``at``: the walk
                position (of item ``item_of(at)``); ``width``: split_items' query
                width of every item of the loop (0: the item's own)."""
                item = item_of(at)
                if bulk_exchange:
                    sends(at)[0]()
                head = head_order[item // q_tiles]
                if not zero_ahead:  # else the item before zeroed it (zero_state)
                    zero_runs(item)
                if qt_ov:

                    def _early_q():
                        nxt = at + 1
                        if bulk_exchange:
                            await_at(nxt)
                        q_copy(item_of(nxt), nxt).start()

                    pl.when(at + 1 < item_hi)(_early_q)
                else:
                    q_copy(item, at).wait()
                last = (static_used + block_kv - 1) // block_kv - 1
                cut = static_used % block_kv != 0

                def prime_after(slot):
                    if qt_ov:

                        def prime_next():
                            nxt = at + 1
                            it_n = item_of(nxt)
                            hd_n, _, _, lo_n, _ = span(it_n)
                            kv_copy(hd_n, lo_n + 0, 1 - slot).start()
                            q_copy(it_n, nxt).wait()

                        pl.when(at + 1 < item_hi)(prime_next)
                    elif bulk_exchange:

                        def prime_next():
                            await_at(at + 1)
                            nxt = at + 1
                            prime(item_of(nxt), 1 - slot, nxt)

                        pl.when(at + 1 < item_hi)(prime_next)
                    else:

                        def prime_next():
                            nxt = at + 1
                            prime(item_of(nxt), 1 - slot, nxt)

                        pl.when(at + 1 < item_hi)(prime_next)
                    if on_last_item is not None:
                        pl.when(at + 1 == total_items)(on_last_item)

                # Hoist the two-back transfer waits ahead of the peeled cut tile
                # so per-group PV normalization and zero_ahead run under the next
                # group's matmuls instead of behind a post-matmul DMA wait.
                ff_narrow = cut and subs_cut < block_kv // sub_kv
                ff_nsubs = subs_cut if ff_narrow else block_kv // sub_kv
                ff_tot = (ff_nsubs - 1) * sub_kv + (cut_keys or sub_kv)
                fuse_fin = bool(
                    fuse_pv
                    and cut
                    and static_used
                    and zero_ahead
                    and not clear_tail
                    and (width or not tail_rows)
                    and 512 <= ff_tot <= block_kv
                    and ff_tot % 128 == 0
                )

                def walk(width):

                    def body(index, slot):
                        kv_copy(head, index, slot).wait()
                        kv_copy(head, index + 1, 1 - slot).start()
                        update(at, slot, index * block_kv, True, False, width)
                        return 1 - slot

                    slot = lax.fori_loop(0, last, body, base)
                    kv_copy(head, last, slot).wait()
                    prime_after(slot)
                    narrow = cut and subs_cut < block_kv // sub_kv
                    tail_keys = 0
                    if cut and fixed:
                        tail_keys = cut_keys
                    elif (
                        cut
                        and static_used
                        and not clear_tail
                        and cut_subs[1]
                        and block_q % 128 == 0
                        and block_kv % 128 == 0
                        and sub_kv % 128 == 0
                    ):
                        in_cut_o = (
                            static_used - (static_used - 1) // block_kv * block_kv
                        )
                        real_o = in_cut_o - (subs_cut - 1) * sub_kv
                        tight_o = -(-real_o // 128) * 128
                        if 0 < tight_o < sub_kv:
                            tail_keys = tight_o
                    if fuse_fin:
                        pl.when(at >= item_lo + 2)(lambda: placed_transfer(at - 2)[1]())
                        if bulk_exchange:
                            pl.when(at >= item_lo + 2)(lambda: sends(at - 2)[1]())
                    update(
                        at,
                        slot,
                        last * block_kv,
                        True,
                        cut,
                        width,
                        subs_cut if narrow else None,
                        clear=full_cut if cut else 0,
                        last_keys=tail_keys,
                        finalize=fuse_fin,
                    )

                if width:
                    walk(width)
                elif tail_rows:
                    tail = q_tile_of(item) == (static_used - 1) // block_q
                    pl.when(tail)(lambda: walk(tail_rows))
                    pl.when(~tail)(lambda: walk(block_q))
                else:
                    walk(block_q)
                # zero_ahead: the next item's state, under this one's epilogue.
                if fuse_fin:
                    placed_transfer(at)[0]()
                    if sum_bounds:
                        pl.when(~proven)(functools.partial(record_sums, item_of(at)))
                else:
                    finish_item(
                        at,
                        functools.partial(zero_state, item_of(at + 1))
                        if zero_ahead
                        else None,
                        # split_items' full-width loop has no tail item.
                        clear=clear_tail and not (tail_rows and width == block_q),
                    )
                return 1 - (base + last) % 2

            with scope("B.items", 2):

                def prime_first():
                    pl.when(item_lo == 0)(lambda: await_kv(parity))
                    if bulk_exchange:
                        await_at(item_lo)
                    prime(item_of(item_lo), 0, item_lo)
                    if qt_ov:
                        q_copy(item_of(item_lo), item_lo).wait()
                        q_t[:, :] = q[item_lo % 2, :, :].T
                    if zero_ahead and static_used:
                        zero_state(item_of(item_lo))

                pl.when(item_lo < item_hi)(prime_first)
                if split and not merge_online_split:
                    # The last full-width item primes the first tail item.
                    base = lax.fori_loop(
                        item_lo,
                        middle,
                        functools.partial(static_item, width=block_q),
                        jnp.int32(0),
                    )
                    lax.fori_loop(
                        middle,
                        item_hi,
                        functools.partial(static_item, width=tail_rows),
                        base,
                    )
                elif merge_online_split:
                    # Keep split walk order (matching sends/await and deferred
                    # stage drain) in one full-width loop for the step-1 online
                    # fallback, dropping the duplicate tail-width overlay.
                    lax.fori_loop(
                        item_lo,
                        item_hi,
                        functools.partial(static_item, width=block_q),
                        jnp.int32(0),
                    )
                else:
                    lax.fori_loop(
                        item_lo,
                        item_hi,
                        static_item if static_used else item_body,
                        jnp.int32(0),
                    )
            with scope("B.drain"):
                for back in (2, 1):
                    last = item_hi - back
                    need_out = last >= item_lo
                    if b_stage is not None:
                        need_out = need_out & (item_hi < total_items)
                    pl.when(need_out)(lambda last=last: placed_transfer(last)[1]())
                    if bulk_exchange:
                        pl.when(last >= item_lo)(sends(last)[1])

        pl.run_scoped(
            scoped,
            pltpu.VMEM((2, block_q, dim), _BF16),
            # K and V: [slot, k | v, rows, D].
            pltpu.VMEM((2, 2, block_kv, dim), _BF16),
            # Running max and sum, one row per sublane as custom splash keeps
            # them; row 0 is read.
            pltpu.VMEM((8, block_q), _F32),
            pltpu.VMEM((8, block_q), _F32),
            pltpu.VMEM((dim, block_q), _F32),
            # K and V slots (0, 1); 2 and 3 unused; staging slots (4, 5); query
            # slots (6, 7).
            pltpu.SemaphoreType.DMA((8,)),
            *((pltpu.VMEM((2, block_q, dim), _BF16),) if b_stage is None else ()),
            *((pltpu.VMEM((8, block_q), _F32),) if sum_bounds else ()),
            *(
                tuple(pltpu.VMEM((sz, block_q), _BF16) for sz in p_splits)
                if p_splits
                else ((pltpu.VMEM((block_kv, block_q), _BF16),) if fuse_pv else ())
            ),
            *((pltpu.VMEM((sub_kv, block_q), _BF16),) if use_p_onl else ()),
            *((pltpu.VMEM((dim, block_q), _BF16),) if qt_ov else ()),
        )

    _c_tile = tiling.mlp_rows
    _c_tiles = rows // _c_tile
    _proj_col_tiles = hidden // out_cols
    _down_col_tiles = hidden // down_cols
    if (
        _c_tiles % 4 == 0
        and 4 * _c_tile <= 2432
        and (4 * _c_tile) % 128 == 0
        and 8 * _c_tile <= rows
    ):
        _c_grp = 4
    elif (
        _c_tiles == 2 and _c_tile >= 256 and _c_tile % 128 == 0 and 2 * _c_tile <= rows
    ):
        _c_grp = 1
    else:
        _c_grp = 0
    _use_c_2x = (
        _c_grp > 0
        # Pass 2 splits a group's rows into two 128-row matmul spans or more.
        and _c_grp * _c_tile >= 256
        and _c_tiles % 2 == 0
        and 2 * _c_tile <= 1216
        and hidden <= 5376
        and hidden <= config.width
        and ffn >= 512
        and ffn <= 14336
        and ffn % 512 == 0
        and (ffn // 4) % ffn_cols == 0
        and (ffn // 4) // ffn_cols >= 2
        and (ffn // 4) % 256 == 0
        and (ffn // 2) <= config.width
        and ffn_cols <= 256
        and _proj_col_tiles >= 2
        and out_cols % 256 == 0
        and out_cols <= 768
        and config.width >= 512
        and config.width % 512 == 0
        and config.width <= 7168
        and _down_col_tiles >= 2
        and down_cols % 256 == 0
        and down_cols <= 256
        and table_rows % 16 == 0
        and table_rows <= 16
    )

    def drain_b_tail(
        parity: jax.Array,
        split_heads: jax.Array,
        b_stage,
        b_stage_sems,
        *,
        local_only: bool,
    ) -> None:
        """Waits on the final two phase B output transfers deferred into
        pass1_proj_wide (local copies before reading ``attn_ref``, remote
        ``wait_send`` before releasing ``b_stage``)."""
        block_q = tiling.block_q
        q_tiles = rows * devices // block_q
        pieces = out_pieces(block_q)
        unit = block_q // pieces
        total_items = local_heads * q_tiles
        final_lo = jnp.where(
            split_heads == local_heads, jnp.int32(0), split_heads * q_tiles
        )
        if pieces == 1:
            shift = (me + 1) * (rows // block_q) % q_tiles
        else:
            shift = (((me + 1) * rows - 1) // block_q + 1) % q_tiles
        split_b = bool(split_items and static_used and tail_rows and q_tiles > 1)
        if split_b:
            full = q_tiles - 1
            middle = final_lo + (total_items - final_lo) // q_tiles * full
            tail_at = ((static_used - 1) // block_q + q_tiles - shift) % q_tiles
        for back in (2, 1):
            at = total_items - back
            if at < 0:
                continue
            slot = at % 2

            def _wait_one(at=at, slot=slot):
                if split_b:
                    j = at - final_lo
                    in_full = at < middle
                    rank = j % full
                    h_idx = jnp.where(
                        in_full,
                        final_lo // q_tiles + j // full,
                        final_lo // q_tiles + (at - middle),
                    )
                    tile_at = jnp.where(
                        in_full,
                        rank + (rank >= tail_at).astype(jnp.int32),
                        tail_at,
                    )
                    item = h_idx * q_tiles + tile_at
                else:
                    item = jnp.int32(at)
                head = head_order[item // q_tiles]
                start = ((item % q_tiles + shift) % q_tiles) * block_q
                for piece in range(pieces):
                    first = start + piece * unit
                    owner = first // rows
                    src_v = b_stage.at[slot, pl.ds(piece * unit, unit)]
                    win = attn_ref.at[
                        parity,
                        pl.ds(first - owner * rows, unit),
                        pl.ds(computed_head(head) * dim, dim),
                    ]
                    if local_only:
                        loc = copy(src_v, win, b_stage_sems.at[slot])
                        if devices == 1:
                            loc.wait()
                        else:
                            pl.when(owner == me)(loc.wait)
                    elif devices > 1:
                        rem = pltpu.make_async_remote_copy(
                            src_v,
                            win,
                            attn_send.at[slot],
                            attn_recv.at[parity],
                            device_id=device(owner),
                        )
                        pl.when(owner != me)(rem.wait_send)

            pl.when(at >= final_lo)(_wait_one)

    # ------------------------------------------------------------ phase C
    def phase_c(
        layer: jax.Array,
        parity: jax.Array,
        *,
        run_proj: bool = True,
        run_mlp: bool = True,
        b_stage=None,
        b_stage_sems=None,
        split_heads=None,
        wo_0=None,
        wo_0_sem=None,
    ) -> None:
        tile = tiling.mlp_rows
        sub = sub_rows(tile)
        # Each streamed tile's epilogue (gated residual, SiLU * up) runs under
        # the next tile's matmul; the output and down projections look their
        # gates up a step ahead (``_stream_ahead``). prefetch_down: the down
        # projection's first weight tile loads during the up projection, into
        # a buffer of the MLP's scope.
        down_lead = prefetch_down
        norm_ref = layer_norms(parity)[0]
        # uniform_adaln: meta's per row tile flags, after the head words and
        # the row_tile_modes.
        uniform_at = 1 + 3 * layers + rows // tiling.qkv_rows

        # Two-pass wide phase C: pass 1 runs C.proj at p_grp * tile rows (2432
        # at 8x4864; 512 on 256-row test tilings) and pass 2 runs C.mlp at
        # grp * tile rows (2432 at 8x4864; 256 on 256-row test tilings), cutting
        # wo and w13/w2 HBM loads 4x (at grp=4) with no extra HBM buffers
        # (reusing x_ref in place and both private attn_ref parities during
        # pass 2) and compact 16-row AdaLN tables. Layouts that do not satisfy
        # the width or tile bounds (e.g. 640-row tiles at 2/4 devices, 624-row
        # at 8x4992, or padded width=8192 at 16 devices) stay on the 1x path
        # below. When uniform_adaln is enabled, uniform sub-tiles cache one 1xH
        # gate row per pass and skip the per-column MXU lookup without cloning
        # the matmul body.
        c_tiles = _c_tiles
        proj_col_tiles = _proj_col_tiles
        down_col_tiles = _down_col_tiles
        grp = _c_grp
        use_c_2x = _use_c_2x

        if use_c_2x:

            def _fill_gate_rows(
                gate_rows,
                onehot,
                buf,
                slot,
                t_base,
                count,
                *,
                carry_prev: bool = False,
            ):
                modes_c = 1 + 3 * layers
                has_modes = tiling.qkv_rows == tile
                for k in range(count):

                    def _load(k=k):
                        gate_rows[k] = ref.round_bf16(
                            lookup(onehot, buf, slot, pl.ds(k * tile, 16))[0:1]
                        )

                    if has_modes and (k > 0 or carry_prev):
                        tk = t_base + k
                        mk = meta_ref[modes_c + tk]
                        mp = meta_ref[modes_c + jnp.maximum(tk - 1, 0)]
                        same = (mk == 2) & (mp != 0)
                        if k == 0:
                            same = same & (t_base > 0)
                        prev_k = k - 1 if k > 0 else count - 1

                        def _copy_prev(k=k, prev_k=prev_k):
                            gate_rows[k] = gate_rows[prev_k]

                        pl.when(same)(_copy_prev)
                        pl.when((mk != 0) & jnp.logical_not(same))(_load)
                    else:
                        pl.when(meta_ref[uniform_at + t_base + k] != 0)(_load)

            # ---- Pass 1: C.proj at p_grp * tile (in-place x_ref via x_col) ----
            # Run C.proj at 4 * tile (2432 rows at 8x4864; 2 * tile when grp==1)
            # with single out_cols-wide K-split tiles: halves wo HBM loads vs 2x,
            # eliminates odd-tail code and staging, and pairs two tile-row spans
            # per half-block for balanced dual-MXU execution (4 static dots).
            p_grp = 4 if grp == 4 else 2
            p_tile = p_grp * tile
            p_half = 2 * tile
            p_halves = p_grp // 2
            p_tiles_n = c_tiles // p_grp
            proj_half_k = config.width // 2
            p_col_step = tl.divisor(out_cols, 256, 128)
            p_fin_chunk = 32
            p_drain_chunk = tl.divisor(tile, 64, 16)
            p_lk = tl.divisor(tile, 304, 16)

            def pass1_proj_wide(
                table,
                onehot,
                sems,
                attn,
                w1,
                acc_hi,
                gates,
                x_col,
                p_sems,
                *extra,
            ):
                ex_i = 0
                if wo_0 is None:
                    w0 = extra[ex_i]
                    ex_i += 1
                else:
                    w0 = wo_0
                gate_rows = extra[ex_i] if uniform_adaln else None
                w_slots = (w0, w1)
                w_sems = (
                    wo_0_sem.at[0] if wo_0 is not None else p_sems.at[0],
                    p_sems.at[1],
                )
                ks0 = pl.ds(0, proj_half_k)
                ks1 = pl.ds(proj_half_k, proj_half_k)

                def _col_cs(col):
                    return _rslice(col * out_cols, 0, out_cols, out_cols)

                def oh_load(rt):
                    rs = _rslice(rt * p_tile, 0, p_tile, 16)
                    return copy(onehot_ref.at[rs], onehot, sems.at[0])

                def attn_k0_half(rt, hb):
                    rs_h = _rslice(rt * p_tile, hb * p_half, p_half, 16)
                    rs_v = _rslice(hb * p_half, 0, p_half, 16)
                    return copy(
                        attn_ref.at[parity, rs_h, ks0],
                        attn.at[rs_v, ks0],
                        p_sems.at[2 + hb],
                    )

                def attn_k1_half(rt, hb):
                    rs_h = _rslice(rt * p_tile, hb * p_half, p_half, 16)
                    rs_v = _rslice(hb * p_half, 0, p_half, 16)
                    return copy(
                        attn_ref.at[parity, rs_h, ks1],
                        attn.at[rs_v, ks1],
                        p_sems.at[4 + hb],
                    )

                def fetch_w(col, k_slice, slot):
                    return copy(
                        wo_ref.at[layer, col, k_slice],
                        w_slots[slot],
                        w_sems[slot],
                    )

                def x_load_rt(rt, col):
                    rs_t = _rslice(rt * p_tile, 0, p_tile, 16)
                    return copy(
                        x_ref.at[rs_t, _col_cs(col)],
                        x_col,
                        p_sems.at[6],
                    )

                def x_store_rt(rt, col):
                    rs_t = _rslice(rt * p_tile, 0, p_tile, 16)
                    return copy(
                        x_col,
                        x_ref.at[rs_t, _col_cs(col)],
                        p_sems.at[7],
                    )

                # Launch independent prologue DMAs before awaiting peer
                # attention outputs; wo[0, ks0] is already in flight from
                # phase B's last item when wo_0 is hoisted.
                oh_load(0).start()
                t_msa = load_tables(layer, (_GATE_MSA,), table, sems.at[pl.ds(1, 1)])[0]
                if wo_0 is None:
                    fetch_w(0, ks0, 0).start()
                await_attn(parity)
                if b_stage is not None:
                    with scope("B.drain"):
                        drain_b_tail(
                            parity,
                            split_heads,
                            b_stage,
                            b_stage_sems,
                            local_only=True,
                        )
                for _hb in range(p_halves):
                    attn_k0_half(0, _hb).start()
                t_msa.wait()
                oh_load(0).wait()
                if uniform_adaln:
                    _fill_gate_rows(gate_rows, onehot, table, 0, 0, p_grp)

                def look_half(hb, cs, t0_arg):
                    for s in (0, 1):
                        k_idx = 2 * hb + s
                        r_oh = hb * p_half + s * tile

                        def _mixed(s=s, r_oh=r_oh):
                            for at in range(0, tile, p_lk):
                                rs_oh = _rslice(r_oh, at, p_lk, 16)
                                rs_g = pl.ds(s * tile + at, p_lk)
                                gates[rs_g, :] = lookup(
                                    onehot, table, 0, rs_oh, cs
                                ).astype(_BF16)

                        if uniform_adaln:
                            pl.when(meta_ref[uniform_at + t0_arg + k_idx] == 0)(_mixed)
                        else:
                            _mixed()

                def finish_span(hb, s, t0_arg, col_arg):
                    k_idx = 2 * hb + s
                    r0 = hb * p_half + s * tile
                    is_uni = (
                        meta_ref[uniform_at + t0_arg + k_idx] != 0
                        if uniform_adaln
                        else None
                    )
                    for c_off in range(0, out_cols, p_col_step):
                        cs_loc = pl.ds(c_off, p_col_step)
                        if uniform_adaln:
                            c_abs = col_arg * out_cols + c_off
                            if not isinstance(c_abs, numbers.Integral):
                                c_abs = pl.multiple_of(c_abs, p_col_step)
                            u_row = gate_rows.at[k_idx][:, pl.ds(c_abs, p_col_step)]
                        for at in range(0, tile, p_fin_chunk):
                            csz = min(p_fin_chunk, tile - at)
                            rs = _rslice(r0, at, csz, 16)
                            rs_g = pl.ds(s * tile + at, csz)
                            factor = gates[rs_g, cs_loc].astype(_F32)
                            if uniform_adaln:
                                factor = jnp.where(is_uni, u_row, factor)
                            prod = ref.round_bf16(acc_hi[rs, cs_loc])
                            base = x_col[rs, cs_loc].astype(_F32)
                            x_col[rs, cs_loc] = (base + factor * prod).astype(_BF16)

                def _run_proj_rt(rt: jax.Array, carry: None) -> None:
                    t0 = p_grp * rt

                    # Delay each column's gated residual into the next column's
                    # ks0 matmul (including across the rt boundary) via a WAR
                    # dependency on acc_hi, freeing ks1's MRB drain from VPU
                    # and register-spill pressure with zero extra VMEM.
                    def _col_step(col: jax.Array, _: None) -> None:
                        has_prev = (col > 0) | (rt > 0)
                        prev_rt = jnp.where(col > 0, rt, jnp.maximum(rt - 1, 0))
                        prev_col = jnp.where(
                            col > 0,
                            col - 1,
                            jnp.where(rt > 0, proj_col_tiles - 1, 0),
                        )
                        prev_t0 = p_grp * prev_rt
                        cs_prev = _col_cs(prev_col)

                        fetch_w(col, ks0, 0).wait()
                        fetch_w(col, ks1, 1).start()

                        @pl.when(col == 0)
                        def _lead_k0():
                            attn_k0_half(rt, 0).wait()
                            for _hb in range(p_halves):
                                attn_k1_half(rt, _hb).start()

                        @pl.when(has_prev)
                        def _wxl_prev():
                            x_load_rt(prev_rt, prev_col).wait()

                        def _ks0_hb(hb: jax.Array, _c: None) -> None:
                            if p_halves > 1:

                                @pl.when((col == 0) & (hb == 1))
                                def _wk0_1():
                                    attn_k0_half(rt, 1).wait()

                            @pl.when(has_prev)
                            def _lk_prev():
                                look_half(hb, cs_prev, prev_t0)

                            rs0 = _rslice(hb * p_half, 0, tile, 16)
                            rs1 = _rslice(hb * p_half, tile, tile, 16)
                            # Unconditional to keep finish_span in ks0's basic
                            # block; at (rt=0, col=0) no x_col DMA is live, the
                            # dummy write is never stored, and x_load_rt(0, 0)
                            # overwrites x_col in _ks1_hb.
                            finish_span(hb, 0, prev_t0, prev_col)
                            acc_hi[rs0, :] = jnp.dot(
                                attn[rs0, ks0],
                                w_slots[0][:, :],
                                preferred_element_type=_F32,
                            )
                            finish_span(hb, 1, prev_t0, prev_col)
                            acc_hi[rs1, :] = jnp.dot(
                                attn[rs1, ks0],
                                w_slots[0][:, :],
                                preferred_element_type=_F32,
                            )
                            return None

                        if p_halves == 1:
                            _ks0_hb(jnp.int32(0), None)
                        else:
                            lax.fori_loop(0, p_halves, _ks0_hb, None)

                        @pl.when(has_prev)
                        def _sxs_prev():
                            x_store_rt(prev_rt, prev_col).start()

                        if p_tiles_n > 1:

                            @pl.when((col == 0) & (rt > 0))
                            def _soh_cur():
                                oh_load(rt).start()

                        fetch_w(col, ks1, 1).wait()

                        @pl.when(col + 1 < proj_col_tiles)
                        def _pf_next_col():
                            fetch_w(col + 1, ks0, 0).start()

                        if p_tiles_n > 1:

                            @pl.when((col + 1 == proj_col_tiles) & (rt + 1 < p_tiles_n))
                            def _pf_next_rt():
                                fetch_w(0, ks0, 0).start()
                                for _hb in range(p_halves):
                                    attn_k0_half(rt + 1, _hb).start()

                        def _ks1_hb(hb: jax.Array, _c: None) -> None:
                            @pl.when(col == 0)
                            def _wk1():
                                attn_k1_half(rt, hb).wait()

                            rs0 = _rslice(hb * p_half, 0, tile, 16)
                            rs1 = _rslice(hb * p_half, tile, tile, 16)
                            acc_hi[rs0, :] = acc_hi[rs0, :] + jnp.dot(
                                attn[rs0, ks1],
                                w_slots[1][:, :],
                                preferred_element_type=_F32,
                            )
                            acc_hi[rs1, :] = acc_hi[rs1, :] + jnp.dot(
                                attn[rs1, ks1],
                                w_slots[1][:, :],
                                preferred_element_type=_F32,
                            )

                            @pl.when(hb == 0)
                            def _swap_x():
                                @pl.when(has_prev)
                                def _wxs_prev():
                                    x_store_rt(prev_rt, prev_col).wait()

                                x_load_rt(rt, col).start()

                            return None

                        if p_halves == 1:
                            _ks1_hb(jnp.int32(0), None)
                        else:
                            lax.fori_loop(0, p_halves, _ks1_hb, None)

                        if p_tiles_n > 1:

                            @pl.when((col == 0) & (rt > 0))
                            def _woh_cur():
                                oh_load(rt).wait()
                                if uniform_adaln:
                                    _fill_gate_rows(
                                        gate_rows,
                                        onehot,
                                        table,
                                        0,
                                        t0,
                                        p_grp,
                                        carry_prev=True,
                                    )

                        return None

                    lax.fori_loop(0, proj_col_tiles, _col_step, None)
                    return carry

                def _drain_last_col():
                    last_rt = p_tiles_n - 1
                    last_col = proj_col_tiles - 1
                    last_t0 = p_grp * last_rt
                    cs_last = _col_cs(last_col)
                    x_load_rt(last_rt, last_col).wait()

                    def _drain_hb(hb: jax.Array, _c: None) -> None:
                        look_half(hb, cs_last, last_t0)
                        for s in (0, 1):
                            k_idx = 2 * hb + s
                            r0 = hb * p_half + s * tile
                            is_uni = (
                                meta_ref[uniform_at + last_t0 + k_idx] != 0
                                if uniform_adaln
                                else None
                            )

                            def _one(idx: jax.Array, _x: None) -> None:
                                off = idx * p_drain_chunk
                                rs = _rslice(r0, off, p_drain_chunk, 16)
                                rs_g = _rslice(s * tile, off, p_drain_chunk, 16)
                                for c_off in range(0, out_cols, p_col_step):
                                    cs_loc = pl.ds(c_off, p_col_step)
                                    factor = gates[rs_g, cs_loc].astype(_F32)
                                    if uniform_adaln:
                                        c_abs = last_col * out_cols + c_off
                                        u_row = gate_rows.at[k_idx][
                                            :, pl.ds(c_abs, p_col_step)
                                        ]
                                        factor = jnp.where(is_uni, u_row, factor)
                                    prod = ref.round_bf16(acc_hi[rs, cs_loc])
                                    base = x_col[rs, cs_loc].astype(_F32)
                                    x_col[rs, cs_loc] = (base + factor * prod).astype(
                                        _BF16
                                    )
                                return None

                            lax.fori_loop(0, tile // p_drain_chunk, _one, None)
                        return None

                    if p_halves == 1:
                        _drain_hb(jnp.int32(0), None)
                    else:
                        lax.fori_loop(0, p_halves, _drain_hb, None)
                    x_store_rt(last_rt, last_col).start()
                    x_store_rt(last_rt, last_col).wait()

                with scope("C.proj", 2):
                    lax.fori_loop(0, p_tiles_n, _run_proj_rt, None)
                    _drain_last_col()

            if run_proj:
                pl.run_scoped(
                    pass1_proj_wide,
                    pltpu.VMEM((1, table_rows, hidden), _BF16),
                    pltpu.VMEM((p_tile, TABLE_LANES), _BF16),
                    pltpu.SemaphoreType.DMA((2,)),
                    pltpu.VMEM((p_tile, config.width), _BF16),
                    pltpu.VMEM((proj_half_k, out_cols), wo_ref.dtype),
                    pltpu.VMEM((p_tile, out_cols), _F32),
                    pltpu.VMEM((p_half, out_cols), _BF16),
                    pltpu.VMEM((p_tile, out_cols), _BF16),
                    pltpu.SemaphoreType.DMA((8,)),
                    *(
                        [pltpu.VMEM((proj_half_k, out_cols), wo_ref.dtype)]
                        if wo_0 is None
                        else []
                    ),
                    *([pltpu.VMEM((p_grp, 1, hidden), _F32)] if uniform_adaln else []),
                )
                if b_stage is not None:
                    with scope("B.drain"):
                        drain_b_tail(
                            parity,
                            split_heads,
                            b_stage,
                            b_stage_sems,
                            local_only=False,
                        )
            if not run_mlp:
                return

            # ---- Pass 2: C.mlp at 4 * tile (2432 rows, attn_ref scratch) ----
            # Both attn_ref parities are strictly private during phase C pass 2
            # (pass 1 finished reading attn_ref[parity], and no peer enters the
            # next layer's phase B before awaiting our next layer's phase A
            # sends; attn_ref is discarded on return). Spilling Q0..Q2 of act to
            # attn_ref[parity] (keeping Q3 resident in VMEM) and exact F32 acc0
            # (bitcast along rows into BF16) to attn_ref[1 - parity] halves w13 and
            # w2 HBM loads again with zero new HBM buffers. Matmuls are split
            # into 128-row-aligned spans of at most 896 rows (224/256 MRB
            # entries, leaving >=32 spare entries for inter-span overlap), e.g.
            # (896, 768, 768) at 2432 rows.
            mlp_tile = grp * tile
            mlp_tiles_n = c_tiles // grp
            _m_blocks = mlp_tile // 128
            _n_sp = max(2, (_m_blocks + 6) // 7)
            _sq, _sr = divmod(_m_blocks, _n_sp)
            mm_spans = []
            _cur = 0
            for _i in range(_n_sp):
                _sz = (_sq + (1 if _i < _sr else 0)) * 128
                mm_spans.append((_cur, _sz))
                _cur += _sz
            mm_spans = tuple(mm_spans)
            q_ffn = ffn // 4
            q_tiles_ffn = q_ffn // ffn_cols
            total_up_cols = ffn // ffn_cols
            spill_cols = 3 * q_tiles_ffn
            dn_pair_cols = 2 * down_cols
            dn_n_pairs = down_col_tiles // 2
            dn_has_tail = (down_col_tiles % 2) == 1
            up_chunk4 = 128
            dn_chunk4 = 64
            dn_tail_chunk4 = tl.divisor(tile, 64, 16)
            other_parity = 1 - parity

            def pass2_mlp_4x(act_keep, mtables, t_sems, w2_0, w2_0_sems):
                mlp_picks = (_SHIFT_MLP, _SCALE_MLP, _GATE_MLP)
                load_tables(layer, mlp_picks, mtables, t_sems)

                def _run_mlp4_rt(rt: jax.Array, carry: None) -> None:
                    rs_tile = _rslice(rt * mlp_tile, 0, mlp_tile, 16)
                    t_base = grp * rt

                    def up_4x(h, w13, gate_up, w_sems, st_sems):
                        def w_copy(col, sl):
                            return copy(
                                w13_ref.at[layer, col],
                                w13.at[sl],
                                w_sems.at[sl],
                            )

                        def spill_copy_at(q, qc, sl):
                            r_off = (q >> 1) * mlp_tile
                            c_off = (q & 1) * q_ffn + qc * ffn_cols
                            return copy(
                                act_keep.at[
                                    :,
                                    _rslice(qc * ffn_cols, 0, ffn_cols, ffn_cols),
                                ],
                                attn_ref.at[
                                    parity,
                                    _rslice(r_off, 0, mlp_tile, 16),
                                    _rslice(c_off, 0, ffn_cols, ffn_cols),
                                ],
                                st_sems.at[sl],
                            )

                        def prologue():
                            def _pbody(onehot, h_sems, *scratch):
                                firsts = scratch[0] if uniform_adaln else None

                                def _h_oh(ki):
                                    rs_h = _rslice((t_base + ki) * tile, 0, tile, 16)
                                    dst_h = _rslice(ki * tile, 0, tile, tile)
                                    return (
                                        copy(
                                            x_ref.at[rs_h],
                                            h.at[dst_h],
                                            h_sems.at[ki],
                                        ),
                                        copy(
                                            onehot_ref.at[rs_h],
                                            onehot.at[ki],
                                            h_sems.at[grp + ki],
                                        ),
                                    )

                                # Start sub-tile 0's x/onehot ahead of w13[0]
                                # so modulation starts without head-of-line
                                # blocking; w13[0] hides under prologue().
                                for one in _h_oh(0):
                                    one.start()
                                w_copy(0, 0).start()
                                for ki in range(1, grp):
                                    for one in _h_oh(ki):
                                        one.start()

                                @pl.when(rt == 0)
                                def _wait_mtables():
                                    # Build fresh descriptors inside the nested
                                    # scope instead of closing over outer refs.
                                    for slot, pick in enumerate(mlp_picks):
                                        copy(
                                            tables_ref.at[layer, pick],
                                            mtables.at[slot, pl.ds(0, table_rows)],
                                            t_sems.at[slot],
                                        ).wait()

                                def _mod_q(ki: jax.Array, _: None) -> None:
                                    for one in _h_oh(ki):
                                        one.wait()
                                    off = pl.multiple_of(ki * tile, tile)
                                    oh_q = onehot.at[ki]
                                    mod_q = functools.partial(
                                        modulate,
                                        h,
                                        h,
                                        oh_q,
                                        mtables,
                                        norm_ref.at[1],
                                        tile,
                                        base=off,
                                    )
                                    if uniform_adaln:
                                        tk = t_base + ki
                                        u_flag = meta_ref[uniform_at + tk] != 0
                                        need_fill = u_flag
                                        if tiling.qkv_rows == tile:
                                            mc = 1 + 3 * layers
                                            mk = meta_ref[mc + tk]
                                            mp = meta_ref[mc + jnp.maximum(tk - 1, 0)]
                                            need_fill = u_flag & (
                                                (ki == 0) | (mk != 2) | (mp == 0)
                                            )
                                        pl.when(need_fill)(
                                            functools.partial(
                                                fill, firsts, oh_q, mtables, (0, 1)
                                            )
                                        )
                                        rows_u = (firsts.at[0], firsts.at[1])
                                        pl.when(u_flag)(lambda: mod_q(rows_u))
                                        pl.when(~u_flag)(mod_q)
                                    else:
                                        mod_q()
                                    return None

                                lax.fori_loop(0, grp, _mod_q, None)

                            pl.run_scoped(
                                _pbody,
                                pltpu.VMEM((grp, tile, TABLE_LANES), _BF16),
                                pltpu.SemaphoreType.DMA((2 * grp,)),
                                *(
                                    [pltpu.VMEM((2, 1, hidden), _F32)]
                                    if uniform_adaln
                                    else []
                                ),
                            )

                        def compute_span(r0, sz, sl):
                            rs = _rslice(r0, 0, sz, 16)
                            gate_up[rs, :] = jnp.dot(
                                h[rs, :],
                                w13.at[sl][:, :],
                                preferred_element_type=_F32,
                            ).astype(_BF16)

                        def _swiglu(rs):
                            g = gate_up[rs, pl.ds(0, ffn_cols)].astype(_F32)
                            u = gate_up[rs, pl.ds(ffn_cols, ffn_cols)].astype(_F32)
                            hg = 0.5 * g
                            return (ref.round_bf16(hg + hg * jnp.tanh(hg)) * u).astype(
                                _BF16
                            )

                        def finish_span_keep(r0, sz, keep_col):
                            cols = _rslice(keep_col * ffn_cols, 0, ffn_cols, ffn_cols)
                            for at in range(0, sz, up_chunk4):
                                rs = pl.ds(r0 + at, up_chunk4)
                                act_keep[rs, cols] = _swiglu(rs)

                        with scope("C.up.lead", 3):
                            prologue()
                            w_copy(0, 0).wait()
                            w_copy(1, 1).start()
                            # Roll the single lead column over tile-row slices
                            # to save compile time and instruction memory; the
                            # hot unified column loop remains unrolled.
                            lax.fori_loop(
                                0,
                                grp,
                                lambda k, _: (compute_span(k * tile, tile, 0), None)[1],
                                None,
                            )
                            w_copy(2, 0).start()

                        # Stage Q0..Q2 in act_keep as a q_tiles_ffn-slot ring
                        # and spill to attn_ref[parity]; because spill_cols is
                        # 3 * q_tiles_ffn, Q3 lands directly in its final slot
                        # with one compiled loop body and no separate staging buffer.
                        # Carry (q, kc) = divmod(col - 1, q_tiles_ffn) and use
                        # bit masks/shifts to drop signed integer division.
                        def _up_step(col: jax.Array, qkc):
                            q, kc = qkc
                            prev = col - 1
                            sl = col & 1
                            w_copy(col, sl).wait()

                            @pl.when((prev >= 2) & (prev < spill_cols + 2))
                            def _ws():
                                kc_m2 = jnp.where(
                                    kc >= 2, kc - 2, kc + (q_tiles_ffn - 2)
                                )
                                q_m2 = jnp.maximum(jnp.where(kc >= 2, q, q - 1), 0)
                                spill_copy_at(q_m2, kc_m2, prev & 1).wait()

                            r0_0, sz_0 = mm_spans[0]
                            finish_span_keep(r0_0, sz_0, kc)
                            compute_span(r0_0, sz_0, sl)
                            for r0, sz in mm_spans[1:]:
                                finish_span_keep(r0, sz, kc)
                            for r0, sz in mm_spans[1:]:
                                compute_span(r0, sz, sl)

                            # Start next prefetches at loop tail so DMA
                            # descriptor stores overlap the matmul drain.
                            @pl.when(col + 2 < total_up_cols)
                            def _nw():
                                w_copy(col + 2, sl).start()

                            @pl.when(col + 2 == total_up_cols)
                            def _pf_w2():
                                k_q3_pf = pl.ds(3 * q_ffn, q_ffn)
                                copy(
                                    w2_ref.at[layer, 0, k_q3_pf],
                                    w2_0.at[:, pl.ds(0, down_cols)],
                                    w2_0_sems.at[0],
                                ).start()
                                copy(
                                    w2_ref.at[layer, 1, k_q3_pf],
                                    w2_0.at[:, pl.ds(down_cols, down_cols)],
                                    w2_0_sems.at[1],
                                ).start()

                            @pl.when(prev < spill_cols)
                            def _ss():
                                spill_copy_at(jnp.minimum(q, 2), kc, prev & 1).start()

                            wrap = kc + 1 == q_tiles_ffn
                            return (
                                jnp.where(wrap, q + 1, q),
                                jnp.where(wrap, jnp.int32(0), kc + 1),
                            )

                        lax.fori_loop(
                            1,
                            total_up_cols,
                            _up_step,
                            (jnp.int32(0), jnp.int32(0)),
                        )

                        last_cols = pl.ds((q_tiles_ffn - 1) * ffn_cols, ffn_cols)

                        def _last_act(rs):
                            act_keep[rs, last_cols] = _swiglu(rs)

                        if q_tiles_ffn == 2:
                            spill_copy_at(
                                2, q_tiles_ffn - 1, (spill_cols - 1) & 1
                            ).wait()
                        _for_chunks(mlp_tile, up_chunk4, _last_act)

                    with scope("C.up", 2):
                        pl.run_scoped(
                            up_4x,
                            pltpu.VMEM((mlp_tile, hidden), _BF16),
                            pltpu.VMEM((2, hidden, 2 * ffn_cols), w13_ref.dtype),
                            pltpu.VMEM((mlp_tile, 2 * ffn_cols), _BF16),
                            pltpu.SemaphoreType.DMA((2,)),
                            pltpu.SemaphoreType.DMA((2,)),
                        )

                    def down_4x(
                        act_b,
                        w2_1,
                        acc_hi,
                        acc_hl,
                        gates,
                        onehot,
                        d_sems,
                        *extra,
                    ):
                        gate_rows = extra[0] if uniform_adaln else None
                        w2_slots = (w2_0, w2_1)
                        w2_sems = (
                            (w2_0_sems.at[0], w2_0_sems.at[1]),
                            (d_sems.at[2], d_sems.at[3]),
                        )
                        act_a = act_keep
                        k_q0 = pl.ds(0, q_ffn)
                        k_q1 = pl.ds(q_ffn, q_ffn)
                        k_q2 = pl.ds(2 * q_ffn, q_ffn)
                        k_q3 = pl.ds(3 * q_ffn, q_ffn)
                        left_cols = pl.ds(0, down_cols)
                        right_cols = pl.ds(down_cols, down_cols)
                        cs_tail = pl.ds((down_col_tiles - 1) * down_cols, down_cols)
                        rs_hi = pl.ds(0, mlp_tile)
                        rs_lo = pl.ds(mlp_tile, mlp_tile)
                        rs_acc = pl.ds(0, 2 * mlp_tile)

                        def _pair_cs(pair_idx):
                            return _rslice(
                                pair_idx * dn_pair_cols, 0, dn_pair_cols, dn_pair_cols
                            )

                        load_q2 = copy(
                            attn_ref.at[parity, rs_lo, k_q0],
                            act_b,
                            d_sems.at[5],
                        )
                        load_q0 = copy(
                            attn_ref.at[parity, rs_hi, k_q0],
                            act_a,
                            d_sems.at[4],
                        )
                        load_q1 = copy(
                            attn_ref.at[parity, rs_hi, k_q1],
                            act_b,
                            d_sems.at[5],
                        )
                        oh_copy = copy(onehot_ref.at[rs_tile], onehot, d_sems.at[12])

                        def fetch_pair_q(pair_idx, k_slice, slot):
                            c0 = 2 * pair_idx
                            return [
                                copy(
                                    w2_ref.at[layer, c0, k_slice],
                                    w2_slots[slot].at[:, left_cols],
                                    w2_sems[slot][0],
                                ),
                                copy(
                                    w2_ref.at[layer, c0 + 1, k_slice],
                                    w2_slots[slot].at[:, right_cols],
                                    w2_sems[slot][1],
                                ),
                            ]

                        def fetch_tail_q(ka, kb, slot):
                            return [
                                copy(
                                    w2_ref.at[layer, down_col_tiles - 1, ka],
                                    w2_slots[slot].at[:, left_cols],
                                    w2_sems[slot][0],
                                ),
                                copy(
                                    w2_ref.at[layer, down_col_tiles - 1, kb],
                                    w2_slots[slot].at[:, right_cols],
                                    w2_sems[slot][1],
                                ),
                            ]

                        def store_acc0(pair_idx):
                            sl = pair_idx & 1
                            cs = _pair_cs(pair_idx)
                            return copy(
                                acc_hl.at[sl],
                                attn_ref.at[other_parity, rs_acc, cs],
                                d_sems.at[6 + sl],
                            )

                        def store_acc0_tail(sl):
                            return copy(
                                acc_hl.at[sl, :, left_cols],
                                attn_ref.at[other_parity, rs_acc, cs_tail],
                                d_sems.at[6 + sl],
                            )

                        def load_acc0(pair_idx):
                            cs = _pair_cs(pair_idx)
                            return copy(
                                attn_ref.at[other_parity, rs_acc, cs],
                                acc_hl.at[0],
                                d_sems.at[6],
                            )

                        def load_acc0_tail():
                            return copy(
                                attn_ref.at[other_parity, rs_acc, cs_tail],
                                acc_hl.at[0, :, left_cols],
                                d_sems.at[6],
                            )

                        # In pass B, acc_hl[1]'s two mlp_tile row halves act as
                        # the 2-slot x_col ring (0 B extra VMEM).
                        def _x_rows(sl):
                            return _rslice(sl * mlp_tile, 0, mlp_tile, 16)

                        def x_load(pair_idx):
                            sl = pair_idx & 1
                            return copy(
                                x_ref.at[rs_tile, _pair_cs(pair_idx)],
                                acc_hl.at[1, _x_rows(sl)],
                                d_sems.at[10 + sl],
                            )

                        def x_store(pair_idx):
                            sl = pair_idx & 1
                            return copy(
                                acc_hl.at[1, _x_rows(sl)],
                                x_ref.at[rs_tile, _pair_cs(pair_idx)],
                                d_sems.at[8 + sl],
                            )

                        def x_load_tail(sl):
                            return copy(
                                x_ref.at[rs_tile, cs_tail],
                                acc_hl.at[1, _x_rows(sl), left_cols],
                                d_sems.at[10 + sl],
                            )

                        def x_store_tail(sl):
                            return copy(
                                acc_hl.at[1, _x_rows(sl), left_cols],
                                x_ref.at[rs_tile, cs_tail],
                                d_sems.at[8 + sl],
                            )

                        def look_pair(dst_cols, cs):
                            def _lk(k: jax.Array, _: None) -> None:
                                rs = _rslice(k * tile, 0, tile, 16)

                                def _mixed():
                                    gates[rs, dst_cols] = lookup(
                                        onehot, mtables, 2, rs, cs
                                    ).astype(_BF16)

                                if uniform_adaln:
                                    pl.when(meta_ref[uniform_at + t_base + k] == 0)(
                                        _mixed
                                    )
                                else:
                                    _mixed()
                                return None

                            lax.fori_loop(0, grp, _lk, None)

                        def mm_a(w_slot):
                            for r0, sz in mm_spans:
                                rs = pl.ds(r0, sz)
                                acc_hi[rs, :] = jnp.dot(
                                    act_a[rs, :],
                                    w2_slots[w_slot][:, :],
                                    preferred_element_type=_F32,
                                )

                        def mm_b_pack(w_slot, out_sl):
                            for r0, sz in mm_spans:
                                rs = pl.ds(r0, sz)
                                s = acc_hi[rs, :] + jnp.dot(
                                    act_b[rs, :],
                                    w2_slots[w_slot][:, :],
                                    preferred_element_type=_F32,
                                )
                                acc_hl[out_sl, pl.ds(2 * r0, 2 * sz), :] = (
                                    pltpu.bitcast(s, _BF16)
                                )

                        def mm_b_add(w_slot):
                            # Accumulate acc_hi + dot + a0 in place; the gated
                            # residual runs under the next pair's mm_a before
                            # each span of acc_hi is overwritten.
                            for r0, sz in mm_spans:
                                rs = pl.ds(r0, sz)
                                rs2 = pl.ds(2 * r0, 2 * sz)
                                s = acc_hi[rs, :] + jnp.dot(
                                    act_b[rs, :],
                                    w2_slots[w_slot][:, :],
                                    preferred_element_type=_F32,
                                )
                                a0 = pltpu.bitcast(acc_hl[0, rs2, :], _F32)
                                acc_hi[rs, :] = s + a0

                        def finish_prev_range(r_lo, r_hi, out_sl, pair_idx):
                            cur = r_lo
                            while cur < r_hi:
                                k = cur // tile
                                seg_end = min(r_hi, (k + 1) * tile)
                                if uniform_adaln:
                                    is_uni = meta_ref[uniform_at + t_base + k] != 0
                                    u_row = gate_rows.at[k][:, _pair_cs(pair_idx)]
                                for at in range(cur, seg_end, dn_chunk4):
                                    csz = min(dn_chunk4, seg_end - at)
                                    rs = pl.ds(at, csz)
                                    rs_x = _rslice(out_sl * mlp_tile, at, csz, 16)
                                    prod = ref.round_bf16(acc_hi[rs, :])
                                    gate = gates[rs, :].astype(_F32)
                                    if uniform_adaln:
                                        gate = jnp.where(is_uni, u_row, gate)
                                    base = acc_hl[1, rs_x, :].astype(_F32)
                                    acc_hl[1, rs_x, :] = (base + gate * prod).astype(
                                        _BF16
                                    )
                                cur = seg_end

                        def finish_prev_tile(k, out_sl, pair_idx, r_off=0, r_len=tile):
                            r0 = k * tile + r_off
                            if uniform_adaln:
                                is_uni = meta_ref[uniform_at + t_base + k] != 0
                                u_row = gate_rows.at[k][:, _pair_cs(pair_idx)]
                            for off in range(0, r_len, dn_chunk4):
                                csz = min(dn_chunk4, r_len - off)
                                rs = _rslice(r0, off, csz, 16)
                                rs_x = _rslice(out_sl * mlp_tile + r0, off, csz, 16)
                                prod = ref.round_bf16(acc_hi[rs, :])
                                gate = gates[rs, :].astype(_F32)
                                if uniform_adaln:
                                    gate = jnp.where(is_uni, u_row, gate)
                                base = acc_hl[1, rs_x, :].astype(_F32)
                                acc_hl[1, rs_x, :] = (base + gate * prod).astype(_BF16)

                        def mm_a_finish_prev(w_slot, prev_idx):
                            prev_sl = prev_idx % 2
                            for r0, sz in mm_spans:
                                rs = pl.ds(r0, sz)
                                finish_prev_range(r0, r0 + sz, prev_sl, prev_idx)
                                acc_hi[rs, :] = jnp.dot(
                                    act_a[rs, :],
                                    w2_slots[w_slot][:, :],
                                    preferred_element_type=_F32,
                                )

                        # Halve the rolled span on once-per-tile cold
                        # down-projection matmuls to shrink the MLP loop overlay
                        # and compile time without touching the hot pair loops.
                        dn_cold_split = 2 if (tile >= 512 and tile % 32 == 0) else 1
                        dn_cold_sz = tile // dn_cold_split
                        dn_cold_n = grp * dn_cold_split

                        def mm_a_rolled(w_slot):
                            def _sp(sp: jax.Array, _: None) -> None:
                                rs = _rslice(sp * dn_cold_sz, 0, dn_cold_sz, 16)
                                acc_hi[rs, :] = jnp.dot(
                                    act_a[rs, :],
                                    w2_slots[w_slot][:, :],
                                    preferred_element_type=_F32,
                                )
                                return None

                            lax.fori_loop(0, dn_cold_n, _sp, None)

                        def mm_tail_half(act_src, col_slice, w_slot):
                            # Pair two spans per basic block to preserve 1:1
                            # dual-MXU balance while finishing act_a ahead of
                            # load_q0.
                            def _pair(p: jax.Array, _: None) -> None:
                                rs0 = _rslice((2 * p) * dn_cold_sz, 0, dn_cold_sz, 16)
                                rs1 = _rslice(
                                    (2 * p + 1) * dn_cold_sz, 0, dn_cold_sz, 16
                                )
                                acc_hi[rs0, col_slice] = jnp.dot(
                                    act_src[rs0, :],
                                    w2_slots[w_slot][:, col_slice],
                                    preferred_element_type=_F32,
                                )
                                acc_hi[rs1, col_slice] = jnp.dot(
                                    act_src[rs1, :],
                                    w2_slots[w_slot][:, col_slice],
                                    preferred_element_type=_F32,
                                )
                                return None

                            lax.fori_loop(0, dn_cold_n // 2, _pair, None)

                        def mm_tail(w_slot):
                            # Tail runs only twice per 4x tile; keep rolled
                            # to save compile time and instruction memory.
                            def _sp(sp: jax.Array, _: None) -> None:
                                rs = _rslice(sp * dn_cold_sz, 0, dn_cold_sz, 16)
                                acc_hi[rs, left_cols] = jnp.dot(
                                    act_a[rs, :],
                                    w2_slots[w_slot][:, left_cols],
                                    preferred_element_type=_F32,
                                )
                                acc_hi[rs, right_cols] = jnp.dot(
                                    act_b[rs, :],
                                    w2_slots[w_slot][:, right_cols],
                                    preferred_element_type=_F32,
                                )
                                return None

                            lax.fori_loop(0, dn_cold_n, _sp, None)

                        # Pass A: Q3 (resident in act_a) + Q2 (act_b) -> acc0.
                        # Fold pair 0 into the loop so mm_a and mm_b_pack
                        # compile only once.
                        with scope("C.down.lead", 3):
                            load_q2.start()
                            for one in fetch_pair_q(0, k_q2, 1):
                                one.start()

                        def _pass_a_step(pair_idx: jax.Array, _: None) -> None:
                            for one in fetch_pair_q(pair_idx, k_q3, 0):
                                one.wait()
                            mm_a(0)

                            # Issue next-pair starts before the mid-step DMA
                            # waits so descriptor setup overlaps mm_a's drain.
                            @pl.when(pair_idx + 1 < dn_n_pairs)
                            def _np():
                                for one in fetch_pair_q(pair_idx + 1, k_q3, 0):
                                    one.start()

                            if dn_has_tail:

                                @pl.when(pair_idx + 1 == dn_n_pairs)
                                def _nt():
                                    for one in fetch_tail_q(k_q3, k_q2, 0):
                                        one.start()

                            @pl.when(pair_idx == 0)
                            def _wq2():
                                load_q2.wait()

                            for one in fetch_pair_q(pair_idx, k_q2, 1):
                                one.wait()

                            @pl.when(pair_idx >= 2)
                            def _wp2():
                                store_acc0(pair_idx - 2).wait()

                            mm_b_pack(1, pair_idx & 1)
                            store_acc0(pair_idx).start()

                            @pl.when(pair_idx + 1 < dn_n_pairs)
                            def _np_q2():
                                for one in fetch_pair_q(pair_idx + 1, k_q2, 1):
                                    one.start()

                            return None

                        lax.fori_loop(0, dn_n_pairs, _pass_a_step, None)

                        if dn_has_tail:
                            for one in fetch_tail_q(k_q3, k_q2, 0):
                                one.wait()
                            for one in fetch_pair_q(0, k_q0, 1):
                                one.start()
                            oh_copy.start()
                            if grp % 2 == 0:
                                # Drain act_a (Q3) first so load_q0 overlaps
                                # act_b (Q2) and the tail pack.
                                mm_tail_half(act_a, left_cols, 0)
                                load_q0.start()
                                mm_tail_half(act_b, right_cols, 0)
                            else:
                                mm_tail(0)
                                load_q0.start()
                            # Drain both acc_hl slots and stage the tail in
                            # acc_hl[1] so its store overlaps Pass B pair 0's
                            # Q0 matmul while load_acc0(0) fills acc_hl[0].
                            if dn_n_pairs >= 2:
                                store_acc0(dn_n_pairs - 2).wait()
                            store_acc0(dn_n_pairs - 1).wait()

                            def _pack_tail(idx: jax.Array, _: None) -> None:
                                rs = _rslice(idx * dn_chunk4, 0, dn_chunk4, 16)
                                rs2 = _rslice(
                                    idx * (2 * dn_chunk4), 0, 2 * dn_chunk4, 16
                                )
                                acc_hl[1, rs2, left_cols] = pltpu.bitcast(
                                    acc_hi[rs, left_cols] + acc_hi[rs, right_cols],
                                    _BF16,
                                )
                                return None

                            lax.fori_loop(0, mlp_tile // dn_chunk4, _pack_tail, None)
                            store_acc0_tail(1).start()
                            sl_a, sl_b = 1, 0
                        else:
                            oh_copy.start()
                            load_q0.start()
                            for one in fetch_pair_q(0, k_q0, 0):
                                one.start()
                            if dn_n_pairs >= 2:
                                store_acc0(dn_n_pairs - 2).wait()
                            store_acc0(dn_n_pairs - 1).wait()
                            sl_a, sl_b = 0, 1

                        # Pass B: Q0 (act_a) + Q1 (act_b) + acc0 -> x_ref.
                        # Defer each pair's gated residual into the next pair's
                        # mm_a so mm_b_add and mm_a_finish_prev share the VPU.
                        load_acc0(0).start()
                        load_q0.wait()
                        load_q1.start()
                        for one in fetch_pair_q(0, k_q1, sl_b):
                            one.start()

                        def _pass_b_step(pair_idx: jax.Array, _: None) -> None:
                            @pl.when(pair_idx >= 2)
                            def _wx2():
                                x_store(pair_idx - 2).wait()

                            for one in fetch_pair_q(pair_idx, k_q0, sl_a):
                                one.wait()

                            @pl.when(pair_idx == 0)
                            def _mma0():
                                mm_a_rolled(sl_a)

                            @pl.when(pair_idx >= 1)
                            def _mma_fin():
                                prev = jnp.maximum(pair_idx - 1, 0)
                                x_load(prev).wait()
                                mm_a_finish_prev(sl_a, prev)
                                x_store(prev).start()

                            @pl.when(pair_idx + 1 < dn_n_pairs)
                            def _np():
                                for one in fetch_pair_q(pair_idx + 1, k_q0, sl_a):
                                    one.start()

                            if dn_has_tail:

                                @pl.when(pair_idx + 1 == dn_n_pairs)
                                def _nt():
                                    for one in fetch_tail_q(k_q0, k_q1, sl_a):
                                        one.start()

                            if dn_has_tail:

                                @pl.when(pair_idx > 0)
                                def _xl_mid():
                                    x_load(pair_idx).start()

                            else:
                                x_load(pair_idx).start()

                            @pl.when(pair_idx == 0)
                            def _woh():
                                oh_copy.wait()
                                if uniform_adaln:
                                    _fill_gate_rows(
                                        gate_rows, onehot, mtables, 2, t_base, grp
                                    )

                            look_pair(slice(None), _pair_cs(pair_idx))

                            @pl.when(pair_idx == 0)
                            def _wq1():
                                if dn_has_tail:
                                    store_acc0_tail(1).wait()
                                    x_load(0).start()
                                load_q1.wait()

                            for one in fetch_pair_q(pair_idx, k_q1, sl_b):
                                one.wait()
                            load_acc0(pair_idx).wait()
                            mm_b_add(sl_b)

                            @pl.when(pair_idx + 1 < dn_n_pairs)
                            def _np_q1():
                                load_acc0(pair_idx + 1).start()
                                for one in fetch_pair_q(pair_idx + 1, k_q1, sl_b):
                                    one.start()

                            if dn_has_tail:

                                @pl.when(pair_idx + 1 == dn_n_pairs)
                                def _lt():
                                    load_acc0_tail().start()

                            return None

                        lax.fori_loop(0, dn_n_pairs, _pass_b_step, None)

                        if dn_has_tail:
                            tail_sl = dn_n_pairs % 2
                            if dn_n_pairs >= 2:
                                x_store(dn_n_pairs - 2).wait()
                            x_load_tail(tail_sl).start()
                            for one in fetch_tail_q(k_q0, k_q1, sl_a):
                                one.wait()
                            last_p = dn_n_pairs - 1
                            last_sl = last_p % 2
                            x_load(last_p).wait()

                            def _tail_mm_fin(sp: jax.Array, _: None) -> None:
                                k = sp // dn_cold_split
                                half_off = (sp % dn_cold_split) * dn_cold_sz
                                rs = _rslice(sp * dn_cold_sz, 0, dn_cold_sz, 16)
                                finish_prev_tile(
                                    k, last_sl, last_p, half_off, dn_cold_sz
                                )
                                acc_hi[rs, left_cols] = jnp.dot(
                                    act_a[rs, :],
                                    w2_slots[sl_a][:, left_cols],
                                    preferred_element_type=_F32,
                                )
                                acc_hi[rs, right_cols] = jnp.dot(
                                    act_b[rs, :],
                                    w2_slots[sl_a][:, right_cols],
                                    preferred_element_type=_F32,
                                )
                                return None

                            lax.fori_loop(0, dn_cold_n, _tail_mm_fin, None)
                            x_store(last_p).start()
                            look_pair(left_cols, cs_tail)
                            load_acc0_tail().wait()
                            x_load_tail(tail_sl).wait()

                            def _tail_k(k: jax.Array, _: None) -> None:
                                r0 = k * tile
                                is_uni = (
                                    meta_ref[uniform_at + t_base + k] != 0
                                    if uniform_adaln
                                    else None
                                )

                                def _one(idx: jax.Array, _c: None) -> None:
                                    off = idx * dn_tail_chunk4
                                    rs = _rslice(r0, off, dn_tail_chunk4, 16)
                                    rs2 = _rslice(
                                        2 * r0, 2 * off, 2 * dn_tail_chunk4, 16
                                    )
                                    rs_x = _rslice(
                                        tail_sl * mlp_tile + r0,
                                        off,
                                        dn_tail_chunk4,
                                        16,
                                    )
                                    a0 = pltpu.bitcast(acc_hl[0, rs2, left_cols], _F32)
                                    prod = ref.round_bf16(
                                        acc_hi[rs, left_cols]
                                        + acc_hi[rs, right_cols]
                                        + a0
                                    )
                                    gate = gates[rs, left_cols].astype(_F32)
                                    if uniform_adaln:
                                        u_row = gate_rows.at[k][:, cs_tail]
                                        gate = jnp.where(is_uni, u_row, gate)
                                    base = acc_hl[1, rs_x, left_cols].astype(_F32)
                                    acc_hl[1, rs_x, left_cols] = (
                                        base + gate * prod
                                    ).astype(_BF16)
                                    return None

                                lax.fori_loop(0, tile // dn_tail_chunk4, _one, None)
                                return None

                            lax.fori_loop(0, grp, _tail_k, None)
                            x_store_tail(tail_sl).start()
                            x_store(dn_n_pairs - 1).wait()
                            x_store_tail(tail_sl).wait()
                        else:
                            last_p = dn_n_pairs - 1
                            last_sl = last_p % 2
                            x_load(last_p).wait()
                            lax.fori_loop(
                                0,
                                grp,
                                lambda k, _: (
                                    finish_prev_tile(k, last_sl, last_p),
                                    None,
                                )[1],
                                None,
                            )
                            x_store(last_p).start()
                            if dn_n_pairs >= 2:
                                x_store(dn_n_pairs - 2).wait()
                            x_store(last_p).wait()

                    with scope("C.down", 2):
                        pl.run_scoped(
                            down_4x,
                            pltpu.VMEM((mlp_tile, q_ffn), _BF16),
                            pltpu.VMEM((q_ffn, dn_pair_cols), w2_ref.dtype),
                            pltpu.VMEM((mlp_tile, dn_pair_cols), _F32),
                            pltpu.VMEM((2, 2 * mlp_tile, dn_pair_cols), _BF16),
                            pltpu.VMEM((mlp_tile, dn_pair_cols), _BF16),
                            pltpu.VMEM((mlp_tile, TABLE_LANES), _BF16),
                            pltpu.SemaphoreType.DMA((13,)),
                            *(
                                [pltpu.VMEM((grp, 1, hidden), _F32)]
                                if uniform_adaln
                                else []
                            ),
                        )
                    return carry

                with scope("C.mlp", 2):
                    lax.fori_loop(0, mlp_tiles_n, _run_mlp4_rt, None)

            pl.run_scoped(
                pass2_mlp_4x,
                pltpu.VMEM((mlp_tile, q_ffn), _BF16),
                pltpu.VMEM((3, table_rows, hidden), _BF16),
                pltpu.SemaphoreType.DMA((3,)),
                pltpu.VMEM((q_ffn, dn_pair_cols), w2_ref.dtype),
                pltpu.SemaphoreType.DMA((2,)),
            )
            return

        def outer(index, x, onehot, tables, uniform):
            """Row tile ``index`` (its x and one-hot already in): the output
            projection and gated residual, then the MLP. ``tables``: this layer's
            gate_msa, shift_mlp, scale_mlp, gate_mlp. ``uniform``: uniform_adaln's
            traced flag, every row of the tile reads one AdaLN row; else None."""
            rs_tile = pl.ds(index * tile, tile)
            ptables, mtables = tables.at[pl.ds(0, 1)], tables.at[pl.ds(1, 3)]

            # uniform_adaln: run_scoped's scratch for the MLP's shift and scale
            # (``fill``).
            fill_scratch = [] if uniform is None else [pltpu.VMEM((2, 1, hidden), _F32)]

            def prepare(firsts, tables, slots):
                """uniform_adaln: ``fill`` ``firsts`` where the tile is uniform."""
                pl.when(uniform)(functools.partial(fill, firsts, onehot, tables, slots))

            def branch(fn, rows):
                """``fn()``, or under uniform_adaln ``fn(rows=rows)`` where the tile
                is uniform and ``fn()`` where not."""
                if uniform is None:
                    fn()
                    return
                pl.when(uniform)(functools.partial(fn, rows=rows))
                pl.when(~uniform)(fn)

            def ahead_parts(lhs, w, acc, ahead, tables, slot, width, x_first):
                """``_stream_ahead``'s compute, gates and finish of a stream into
                ``width`` columns of x a tile, gated by table ``slot``: ``ahead``
                (``[slots, tile, width]`` f32) holds the lookups of the gates, the
                one-hot rows' table entries (exact: a one-hot row picks one entry),
                and ``finish`` is ``x += gate * bf16(acc)``. ``x_first``: ``finish`` loads x
                before the gate and the product (the down projection schedules
                shorter that way, the output projection in the other order)."""

                def cols(column):
                    return pl.ds(pl.multiple_of(column * width, width), width)

                def compute(column, ring, buf):
                    matmul(lhs, w.at[ring], acc.at[buf], tile, sub)

                def look(column, g):
                    cs = cols(column)

                    def one(rs):
                        ahead.at[g][rs, :] = lookup(onehot, tables, slot, rs, cs)

                    _unrolled_chunks(tile, chunk, one)

                def finish(column, buf, g):
                    cs, result, gate = cols(column), acc.at[buf], ahead.at[g]

                    def one(rs):
                        if x_first:
                            value = x[rs, cs].astype(_F32) + gate[
                                rs, :
                            ] * ref.round_bf16(result[rs, :])
                        else:
                            factor, product = gate[rs, :], result[rs, :]
                            value = x[rs, cs].astype(_F32) + factor * ref.round_bf16(
                                product
                            )
                        x[rs, cs] = value.astype(_BF16)

                    _unrolled_chunks(tile, chunk, one)

                return compute, look, finish

            def projection(attn, w, acc, p_sems, gates):
                tables = ptables

                def start_attn():
                    copy(attn_ref.at[parity, rs_tile], attn, p_sems.at[0]).start()

                # On row tile 0, defer awaiting peer attention outputs until
                # tables, x[0], onehot[0], wo[0], and gate lookup 0 are already
                # in flight or done; later row tiles start attn immediately.
                pl.when(index > 0)(start_attn)

                def prologue():
                    @pl.when(index == 0)
                    def _await_and_start():
                        await_attn(parity)
                        start_attn()

                    copy(attn_ref.at[parity, rs_tile], attn, p_sems.at[0]).wait()

                def fetch(column, slot):
                    return [
                        copy(wo_ref.at[layer, column], w.at[slot], p_sems.at[1 + slot])
                    ]

                _stream_ahead(
                    hidden // out_cols,
                    fetch,
                    *ahead_parts(
                        attn, w, acc, gates, tables, 0, out_cols, x_first=False
                    ),
                    prologue,
                    gate_slots=1,
                    lead=lambda: scope("C.proj.lead", 3),
                )

            with scope("C.proj", 2):
                pl.run_scoped(
                    projection,
                    pltpu.VMEM((tile, config.width), _BF16),
                    pltpu.VMEM((2, config.width, out_cols), wo_ref.dtype),
                    pltpu.VMEM((2, tile, out_cols), _F32),
                    pltpu.SemaphoreType.DMA((3,)),
                    # The gates, a step ahead.
                    pltpu.VMEM((1, tile, out_cols), _F32),
                )

            def mlp(act, *lead_scratch):
                tables = mtables
                lead_copy = (
                    copy(w2_ref.at[layer, 0], lead_scratch[0], lead_scratch[1].at[0])
                    if down_lead
                    else None
                )

                # Up: every FFN channel's activation for the row tile, into VMEM.
                def up(h, w13, gate_up, u_sems, *scratch):
                    # uniform_adaln: fill's shift and scale; slab_modulate (uniform
                    # tiles): then the rms factors' scratch.
                    slabs = slab_modulate and uniform is not None
                    factors = scratch[-1] if slabs else None
                    if slabs:
                        scratch = scratch[:-1]
                    firsts = None if uniform is None else scratch[-1]

                    def prologue():
                        if lead_copy is not None:  # behind this stream's first tile
                            lead_copy.start()
                        if firsts is not None:  # under the first weight tile's load
                            prepare(firsts, tables, (0, 1))
                        rows = None if firsts is None else (firsts.at[0], firsts.at[1])
                        if slabs:
                            # A uniform tile: modulate_slabs' values (each row's rms
                            # factor, then 256-lane slabs), no whole rows held.
                            pl.when(uniform)(
                                functools.partial(
                                    modulate_slabs,
                                    x,
                                    h,
                                    norm_ref.at[1],
                                    rows,
                                    factors,
                                    tile,
                                )
                            )
                            pl.when(~uniform)(
                                functools.partial(
                                    modulate, x, h, onehot, tables, norm_ref.at[1], tile
                                )
                            )
                        else:
                            branch(
                                functools.partial(
                                    modulate, x, h, onehot, tables, norm_ref.at[1], tile
                                ),
                                rows,
                            )

                    def activation(column, result):
                        cols = pl.ds(
                            pl.multiple_of(column * ffn_cols, ffn_cols), ffn_cols
                        )

                        def activate(rs):
                            product = result[rs, :]
                            gate = ref.round_bf16(
                                jax.nn.silu(ref.round_bf16(product[:, :ffn_cols]))
                            )
                            value = gate * ref.round_bf16(product[:, ffn_cols:])
                            act[rs, cols] = value.astype(_BF16)

                        _unrolled_chunks(tile, chunk, activate)

                    # One result buffer, read by finish(i - 1) before compute(i)
                    # overwrites it, holding the bf16 rounding the activation
                    # applies first to both halves.

                    def compute(column, slot):
                        matmul(h, w13.at[slot], gate_up.at[0], tile, sub)

                    def finish(column):
                        activation(column, gate_up.at[0])

                    def fetch(column, slot):
                        return [
                            copy(
                                w13_ref.at[layer, column], w13.at[slot], u_sems.at[slot]
                            )
                        ]

                    _stream_pipelined(
                        ffn // ffn_cols,
                        fetch,
                        compute,
                        finish,
                        prologue,
                        lead=lambda: scope("C.up.lead", 3),
                    )

                with scope("C.up", 2):
                    pl.run_scoped(
                        up,
                        pltpu.VMEM((tile, hidden), _BF16),
                        pltpu.VMEM((2, hidden, 2 * ffn_cols), w13_ref.dtype),
                        pltpu.VMEM((1, tile, 2 * ffn_cols), _BF16),
                        pltpu.SemaphoreType.DMA((2,)),
                        *fill_scratch,
                        *(
                            [pltpu.VMEM((tile, 1), _F32)]
                            if slab_modulate and uniform is not None
                            else []
                        ),
                    )

                # Down: each column tile contracts every FFN channel in one MXU
                # accumulation, with the second gated residual in its epilogue.
                def down(w2, acc, d_sems, gates):

                    def fetch(column, slot):
                        return [
                            copy(w2_ref.at[layer, column], w2.at[slot], d_sems.at[slot])
                        ]

                    _stream_ahead(
                        hidden // down_cols,
                        fetch,
                        *ahead_parts(
                            act, w2, acc, gates, tables, 2, down_cols, x_first=True
                        ),
                        None,
                        gate_slots=2,
                        lead=lambda: scope("C.down.lead", 3),
                        first=None
                        if lead_copy is None
                        else (
                            [lead_copy],
                            lambda: matmul(act, lead_scratch[0], acc.at[0], tile, sub),
                        ),
                    )

                with scope("C.down", 2):
                    pl.run_scoped(
                        down,
                        pltpu.VMEM((2, ffn, down_cols), _BF16),
                        pltpu.VMEM((2, tile, down_cols), _F32),
                        pltpu.SemaphoreType.DMA((2,)),
                        # The gates, a step ahead.
                        pltpu.VMEM((2, tile, down_cols), _F32),
                    )

            with scope("C.mlp", 2):
                pl.run_scoped(
                    mlp,
                    pltpu.VMEM((tile, ffn), _BF16),
                    *(
                        [
                            pltpu.VMEM((ffn, down_cols), _BF16),
                            pltpu.SemaphoreType.DMA((1,)),
                        ]
                        if down_lead
                        else []
                    ),
                )

        tiles = rows // tile

        def phase(tables, xs, onehots, sems):
            """The layer's four phase C tables once; each row tile's x and one-hot
            double buffered (the next tile's load and this tile's store overlap
            compute)."""
            picks = (_GATE_MSA, _SHIFT_MLP, _SCALE_MLP, _GATE_MLP)
            table_copies = load_tables(layer, picks, tables, sems.at[pl.ds(6, 4)])

            def loads(index):
                rs, slot = pl.ds(index * tile, tile), index % 2
                return (
                    copy(x_ref.at[rs], xs.at[slot], sems.at[slot]),
                    copy(onehot_ref.at[rs], onehots.at[slot], sems.at[2 + slot]),
                )

            def store(index):
                rs, slot = pl.ds(index * tile, tile), index % 2
                return copy(xs.at[slot], x_ref.at[rs], sems.at[4 + slot])

            # Overlap row tile 0's x and one-hot loads with the table loads
            # (disjoint semaphores 0/2 vs 6..9).
            for one in loads(0):
                one.start()
            for one in table_copies:
                one.wait()

            def row_tile(index: jax.Array, carry: None) -> None:
                slot = index % 2
                for one in loads(index):
                    one.wait()

                @pl.when(index >= 1)
                def _stored():  # the buffer the next load refills
                    store(index - 1).wait()

                @pl.when(index + 1 < tiles)
                def _prefetch():
                    for one in loads(index + 1):
                        one.start()

                uniform = meta_ref[uniform_at + index] != 0 if uniform_adaln else None
                outer(index, xs.at[slot], onehots.at[slot], tables, uniform)
                store(index).start()
                return carry

            lax.fori_loop(0, tiles, row_tile, None)
            store(tiles - 1).wait()

        pl.run_scoped(
            phase,
            pltpu.VMEM((4, TABLE_LANES, hidden), _BF16),
            pltpu.VMEM((2, tile, hidden), _BF16),
            pltpu.VMEM((2, tile, TABLE_LANES), _BF16),
            # x loads, one-hot loads, stores, four tables.
            pltpu.SemaphoreType.DMA((10,)),
        )

    # ------------------------------------------------------------- layers
    def norm_copies(layer, slot):
        """``layer``'s norm1, norm2, q_norm and k_norm into ``slot`` of their
        double buffers."""
        sources = (norm1_ref, norm2_ref, qn_ref, kn_ref)
        targets = (
            norms.at[slot, 0],
            norms.at[slot, 1],
            qk_norms.at[slot, 0],
            qk_norms.at[slot, 1],
        )
        return [
            copy(src.at[layer], dst, norm_sems.at[i])
            for i, (src, dst) in enumerate(zip(sources, targets))
        ]

    def peaks_write(layer):
        """``layer``'s peaks, VMEM -> ``peaks_ref``."""
        return copy(peaks, peaks_ref.at[layer], peaks_sem.at[0])

    def prepare_layer_state(layer: jax.Array) -> None:
        """Waits for the previous layer's peaks DMA, clears ``peaks``, and
        populates ``orders`` (under ``bulk_exchange``). Called inside phase A
        once prologue DMAs are in flight and before any epilogue or send."""
        with scope("L.peaks"):
            pl.when(layer > 0)(peaks_write(layer - 1).wait)
        peaks[...] = jnp.zeros(peaks.shape, _F32)
        if bulk_exchange:
            at = 1 + layers + 2 * layer
            for owner in range(devices):
                count = jnp.int32(0)
                for fixed_pass in (True, False):
                    for head in range(local_heads):
                        index = owner * local_heads + head
                        bit = (meta_ref[at + index // 32] >> (index % 32)) & 1
                        orders[owner, count] = head
                        count = count + (bit if fixed_pass else 1 - bit)

    for one in norm_copies(0, 0):  # layer 0's norms start before the barrier
        one.start()
    if devices > 1:
        # Every peer must be inside the kernel before anyone writes into it.
        barrier = pltpu.get_barrier_semaphore()
        for offset in range(1, devices):
            pl.semaphore_signal(barrier, 1, device_id=device((me + offset) % devices))
        pl.semaphore_wait(barrier, devices - 1)

    def layer_body(layer: jax.Array, carry: None) -> None:
        parity = layer % 2
        with scope("L.norms"):
            # This layer's norms loaded during the last layer (layer 0's at the
            # start); the next layer's load during this one, into the slot the
            # last layer read.
            for one in norm_copies(layer, parity):
                one.wait()

            @pl.when(layer + 1 < layers)
            def _prefetch():
                for one in norm_copies(layer + 1, 1 - parity):
                    one.start()

        proven_layer = (meta_ref[1 + layer] & 32) != 0
        with scope("A"):
            if sum_bounds:  # the softmax sums certify, not the q/k peaks
                phase_a(layer, parity, False)
            else:
                pl.when(proven_layer)(functools.partial(phase_a, layer, parity, False))
                pl.when(~proven_layer)(functools.partial(phase_a, layer, parity, True))

        def write_peaks():
            with scope("L.peaks"):
                # Waited before the buffer's next use.
                peaks_write(layer).start()

        if not sum_bounds:
            write_peaks()
        # This layer's local heads, those that run at a fixed max (meta's head
        # bits) first: two item loops, one per softmax.
        q_tiles = rows * devices // tiling.block_q
        heads_at = 1 + layers + 2 * layer
        count = jnp.int32(0)
        for head in range(local_heads):
            index = me * local_heads + head
            bit = (meta_ref[heads_at + index // 32] >> (index % 32)) & 1
            head_order[count] = head
            count = count + bit
        split = count
        for head in range(local_heads):
            index = me * local_heads + head
            bit = (meta_ref[heads_at + index // 32] >> (index % 32)) & 1
            head_order[count] = head
            count = count + (1 - bit)
        items = local_heads * q_tiles
        attend = functools.partial(phase_b, layer, parity)
        if _use_c_2x and tiling.block_q <= 4864:
            # Skip hoisting wo_0 (5.25 MiB) above 3,072-key tiles to preserve
            # phase B VMEM headroom for the 4-ref BF16 probability buffer.
            _hoist_wo0 = tiling.block_kv <= 3072

            def _run_b_and_proj(b_stage, b_stage_sems, *wo_extra):
                if _hoist_wo0:
                    wo_0, wo_0_sem = wo_extra

                    def _pf_wo0():
                        copy(
                            wo_ref.at[layer, 0, pl.ds(0, config.width // 2)],
                            wo_0,
                            wo_0_sem.at[0],
                        ).start()

                else:
                    wo_0 = wo_0_sem = _pf_wo0 = None

                with scope("B"):
                    attend(
                        True,
                        jnp.int32(0),
                        split * q_tiles,
                        b_stage=b_stage,
                        b_stage_sems=b_stage_sems,
                        on_last_item=_pf_wo0,
                    )
                    attend(
                        False,
                        split * q_tiles,
                        jnp.int32(items),
                        b_stage=b_stage,
                        b_stage_sems=b_stage_sems,
                        on_last_item=_pf_wo0,
                    )
                if sum_bounds:  # phase B wrote them
                    write_peaks()
                with scope("C"):
                    phase_c(
                        layer,
                        parity,
                        run_proj=True,
                        run_mlp=False,
                        b_stage=b_stage,
                        b_stage_sems=b_stage_sems,
                        split_heads=split,
                        wo_0=wo_0,
                        wo_0_sem=wo_0_sem,
                    )

            pl.run_scoped(
                _run_b_and_proj,
                pltpu.VMEM((2, tiling.block_q, dim), _BF16),
                pltpu.SemaphoreType.DMA((2,)),
                *(
                    (
                        pltpu.VMEM((config.width // 2, out_cols), wo_ref.dtype),
                        pltpu.SemaphoreType.DMA((1,)),
                    )
                    if _hoist_wo0
                    else ()
                ),
            )
            with scope("C"):
                phase_c(layer, parity, run_proj=False, run_mlp=True)
        else:
            with scope("B"):
                attend(True, jnp.int32(0), split * q_tiles)
                attend(False, split * q_tiles, jnp.int32(items))
            if sum_bounds:  # phase B wrote them
                write_peaks()
            with scope("C"):
                phase_c(layer, parity)
        return carry

    with_step_tables(lambda: lax.fori_loop(0, layers, layer_body, None))
    with scope("L.peaks"):  # the last layer's peaks are out before the end
        peaks_write(layers - 1).wait()


def _kernel_bulk(*refs: Any, inner: Any, outputs: int, **kwargs: Any) -> None:
    """``inner`` with bulk_exchange's refs passed by name: kv_mine after the
    four outputs (which start at ref ``outputs``), and the two scratch refs
    after the others."""
    kv_mine = refs[outputs + 4]
    inner(
        *refs[: outputs + 4],
        *refs[outputs + 5 : -2],
        bulk_exchange=True,
        kv_mine_ref=kv_mine,
        bulk_send=refs[-2],
        orders=refs[-1],
        **kwargs,
    )


def fixed_max_layers(weights: Mapping[str, jax.Array], config: ref.Config) -> jax.Array:
    """``[L]`` bool: the layers whose softmax runs at a fixed max.

    RMSNorm leaves q and k at norm ``sqrt(D)`` before their norm weights, and
    RoPE rotates dim ``d`` with ``d + R/2``. Cauchy-Schwarz over each rotated
    pair, then over the pairs and the unrotated dims, gives ``|q . k| <= D
    max c``: ``c`` is a pair's largest q weight times its largest k weight, or
    an unrotated dim's q weight times its k weight. So the norm weights bound
    every score, padding rows' too.
    """
    half = config.rope_dims // 2
    q, k = (jnp.abs(weights[name].astype(_F32))[:, 0] for name in ("q_norm", "k_norm"))

    def pairs(w):
        return jnp.maximum(w[:, :half], w[:, half : 2 * half])

    rotated = (pairs(q) * pairs(k)).max(axis=1)
    plain = (q[:, 2 * half :] * k[:, 2 * half :]).max(axis=1, initial=0.0)
    peak = jnp.maximum(rotated, plain)
    bound = peak * math.sqrt(config.head_dim) * math.log2(math.e)
    return bound * _BOUND_SLACK <= _FIXED_BOUND


def head_words(head_fixed: jax.Array) -> jax.Array:
    """``[L, 2]`` int32: the fixed-max head flags of ``[L, heads]`` bool
    ``head_fixed`` (at most 64 heads) as two 32-bit words a layer, head ``i``
    at bit ``i % 32`` of word ``i // 32`` (the kernel reads head ``i`` of
    layer ``l`` as ``meta[1 + L + 2 l + i // 32] >> (i % 32) & 1``)."""
    layers, heads = head_fixed.shape
    bits = jnp.pad(head_fixed.astype(jnp.uint32), ((0, 0), (0, 64 - heads)))
    bits = bits.reshape(layers, 2, 32) << jnp.arange(32, dtype=jnp.uint32)
    return lax.bitcast_convert_type(bits.sum(axis=2, dtype=jnp.uint32), jnp.int32)


def _equal_rows(bits: jax.Array) -> jax.Array:
    """``[tiles]`` bool: the tiles of ``[tiles, tile, lanes]`` integer ``bits``
    whose rows are all the same.

    By each lane's extremes: libtpu aborts ("Cannot find a valid window") on
    every row against the tile's first, reduced, at 9,216 and other row counts
    above 8,448 under ``--xla_tpu_scoped_vmem_limit_kib=65536``, which the
    diffusion launcher sets.
    """
    return (bits.max(axis=1) == bits.min(axis=1)).all(axis=1)


def row_tile_modes(onehot: jax.Array, tile: int) -> jax.Array:
    """``[T_l / tile]`` int32: how phase A modulates each row tile.

    0: with a one-hot lookup per chunk of rows, as without it. 1: every
    row's one-hot is the tile's first row's, bit for bit, so one lookup of
    its first rows gives the shift and scale of all (a row of a product
    depends on that row alone). 2: as 1, and the row is also the one of the
    last tile before it in mode 1 or 2, so it reuses that tile's lookup.

    Args:
      onehot: ``[T_l, 128]`` bf16, this device's rows of
        ``ref.table_onehot``.
      tile: Rows a phase A row tile holds (``tl.Tiling.fit``'s
        ``qkv_rows``).
    """
    # Reduce across the tile's rows as int32 min/max before comparing: bit-exact
    # with comparing every row to row 0 (unsigned bit patterns have no NaN), and
    # avoids XLA TPU's FusionEmitter failing to find a window for the fused
    # 1-D pred[T_l] reduce_and when T_l >= 9600 and tile is not a multiple of 128.
    bits = lax.bitcast_convert_type(jnp.asarray(onehot, _BF16), jnp.uint16).astype(
        jnp.int32
    )
    bits = bits.reshape(-1, tile, bits.shape[-1])
    first = bits[:, 0]
    shared = _equal_rows(bits)
    index = jnp.arange(first.shape[0], dtype=jnp.int32)
    # The last tile before each that shares one row, or -1.
    last = lax.cummax(jnp.where(shared, index, -1))
    last = jnp.concatenate((jnp.full((1,), -1, jnp.int32), last[:-1]))
    again = (last >= 0) & (first[jnp.maximum(last, 0)] == first).all(axis=1)
    return jnp.where(shared, jnp.where(again, 2, 1), 0).astype(jnp.int32)


def uniform_row_tiles(onehot: jax.Array, tile: int) -> jax.Array:
    """``[T_l / tile]`` int32: 1 for each ``tile``-row tile of this device's
    ``onehot`` whose rows are all the same, bit for bit (they read one AdaLN
    row), else 0: ``stack``'s ``uniform_adaln`` tiles."""
    width = onehot.dtype.itemsize * 8
    bits = lax.bitcast_convert_type(onehot, jnp.dtype(f"uint{width}"))
    if width < 32:
        bits = bits.astype(jnp.int32)
    bits = bits.reshape(-1, tile, onehot.shape[-1])
    return _equal_rows(bits).astype(jnp.int32)


def row_chunk_ids(onehot: jax.Array, chunk: int, table_rows: int) -> jax.Array:
    """``[T_l / chunk]`` int32: shared 1-hot row index in ``[0, table_rows)``,
    or ``-1`` when a ``chunk``-row slice is mixed or not strictly 1-hot.

    Uses ``_equal_rows`` so XLA TPU's fusion emitter stays happy for large
    ``T_l``.
    """
    bits = lax.bitcast_convert_type(jnp.asarray(onehot, _BF16), jnp.uint16).astype(
        jnp.int32
    )
    bits = bits.reshape(-1, chunk, bits.shape[-1])
    same = _equal_rows(bits)
    first = bits[:, 0]
    is_one = first == jnp.int32(0x3F80)
    is_zero = first == jnp.int32(0)
    one_i = is_one.astype(jnp.int32)
    valid = same & (is_one | is_zero).all(axis=1) & (one_i.sum(axis=1) == 1)
    lanes = jnp.arange(first.shape[-1], dtype=jnp.int32)
    idx = (one_i * lanes).sum(axis=1)
    return jnp.where(valid & (idx < table_rows), idx, jnp.int32(-1))


def check_options(
    config: ref.Config,
    tiling: tl.Tiling,
    rows: int,
    devices: int,
    group: int,
    *,
    cut_kv_compute: int = 0,
    epilogue_chunk: int = 0,
    modulate_pieces: int = 0,
    kv_group: int | tuple[int, int] = 1,
    step_tables: bool = False,
) -> tuple[tl.Tiling, tuple[int, int]]:
    """``stack``'s checks of a call's static options at ``rows`` a device on
    ``devices``, ``group`` heads a QKV tile: the tiling fitted to the rows
    (``tl.Tiling.fit``) and the (fixed-max, online) key groups.
    ``op.check_structured`` runs them when the op is registered, before any
    weight is packed.

    Raises:
      ValueError: If the tiling does not fit the rows or an option is out of
        range (see ``stack``).
    """
    if any(value < 0 or value % 16 for value in (cut_kv_compute, epilogue_chunk)):
        raise ValueError(
            "cut_kv_compute and epilogue_chunk take multiples of 16 rows; got"
            f" {cut_kv_compute} and {epilogue_chunk}"
        )
    groups = (kv_group,) * 2 if isinstance(kv_group, numbers.Integral) else kv_group
    if len(groups) != 2 or any(
        not isinstance(group_, numbers.Integral) or group_ < 1 for group_ in groups
    ):
        raise ValueError(
            f"kv_group takes a whole number >= 1 or a pair of them; got {kv_group}"
        )
    tiling = tiling.fit(config, rows, devices)
    chunks = tiling.qkv_rows // tiling.chunk_rows
    if modulate_pieces < 0 or (
        modulate_pieces
        and (modulate_pieces > config.heads // group or chunks % modulate_pieces)
    ):
        raise ValueError(
            f"modulate_pieces takes a divisor of the row tile's {chunks} chunks"
            f" up to its {config.heads // group} head groups; got"
            f" {modulate_pieces}"
        )
    if step_tables:
        # One field each: a step's row tile, head groups and staging slot; a
        # head's owner and its local index there.
        fields = (
            rows // tiling.qkv_rows,
            config.heads // group,
            tiling.stage_slots,
            devices,
            config.heads // devices,
        )
        if max(fields) > _STEP_FIELD:
            raise ValueError(
                f"step_tables packs each step's row tile, head group and staging"
                f" slot and each head's owner into {_STEP_FIELD}-value fields; got"
                f" {fields[0]} row tiles, {fields[1]} head groups, {fields[2]}"
                f" staging slots, {fields[3]} devices and {fields[4]} heads a device"
            )
    return tiling, tuple(int(group_) for group_ in groups)


def phase_scratch(
    config: ref.Config, tiling: tl.Tiling, group: int, *, prefetch_down: bool = True
) -> tuple[int, int, int]:
    """The VMEM, in bytes, phases A, B and C of a static-structure call ask
    ``run_scoped`` for at once, with the fitted ``tiling``."""
    hidden, ffn, width, dim = config.hidden, config.ffn, config.width, config.head_dim
    qkv, mlp, block_q = tiling.qkv_rows, tiling.mlp_rows, tiling.block_q
    qkv_cols, out_cols = group * 3 * dim, tl.divisor(hidden, 768, 128)
    up_cols, down_cols = 2 * tl.divisor(ffn, 256, 128), tl.divisor(hidden, 256, 128)
    bf16, f32 = 2, 4
    phase_a = bf16 * (
        2 * qkv * hidden
        + 2 * hidden * qkv_cols
        + tiling.stage_slots * group * 3 * qkv * dim
        + 4 * qkv * dim
        + qkv * TABLE_LANES
        + 2 * TABLE_LANES * hidden
    ) + f32 * (2 * qkv * qkv_cols + 2 * hidden + qkv)
    phase_b = bf16 * 4 * dim * (block_q + tiling.block_kv) + f32 * block_q * (
        3 * 8 + dim
    )
    act = bf16 * ffn * (mlp + (down_cols if prefetch_down else 0))
    phase_c = bf16 * (
        4 * TABLE_LANES * hidden + 2 * mlp * hidden + 2 * mlp * TABLE_LANES
    ) + max(
        bf16 * width * (mlp + 2 * out_cols) + f32 * 3 * mlp * out_cols,
        act
        + bf16 * (mlp * hidden + 2 * hidden * up_cols + mlp * up_cols)
        + f32 * (2 * hidden + mlp),
        act + bf16 * 2 * ffn * down_cols + f32 * 4 * mlp * down_cols,
    )
    return phase_a, phase_b, phase_c


# What the compiler adds to phase_scratch (bytes), fitted to what libtpu's
# compile-only tpu7x client reports for tilings over the limit. Phases A and C:
# a constant and a part that grows with the row chunk (no smaller under 32
# rows); phase A a little more, also for epilogue passes over 64 rows. Phase B:
# its spilled f32 score tiles (queries x a key sub-block, two for the fixed-max
# softmax and four for the online one) and a constant.
_SCOPED_VMEM_BASE = int(0.55 * 2**20)
_SCOPED_VMEM_CHUNK_ROW = int(0.0305 * 2**20)
_SCOPED_VMEM_PHASE_A = int(0.2 * 2**20)
_SCOPED_VMEM_EPILOGUE_ROW = int(0.0024 * 2**20)
_SCOPED_VMEM_PHASE_B = int(0.7 * 2**20)
# libtpu keeps this much of xla_tpu_scoped_vmem_limit_kib: 63.94 of 64 MiB are
# a kernel's.
SCOPED_VMEM_RESERVED = 64 * 2**10


def scoped_vmem(
    config: ref.Config, tiling: tl.Tiling, group: int, *, prefetch_down: bool = True
) -> int:
    """About the scoped VMEM, in bytes, of a static-structure call with the
    fitted ``tiling``: within 0.3 MiB where phase A or C decides it, up to 4
    MiB high where phase B does."""
    phase_a, phase_b, phase_c = phase_scratch(
        config, tiling, group, prefetch_down=prefetch_down
    )
    scores = max(
        2 * tl.divisor(tiling.block_kv, tiling.block_kv_compute, 16),
        4 * tl.divisor(tiling.block_kv, tiling.block_kv_compute_online, 16),
    )
    chunk = _SCOPED_VMEM_CHUNK_ROW * max(tiling.chunk_rows, 32)
    phase_a += _SCOPED_VMEM_PHASE_A
    phase_a += _SCOPED_VMEM_EPILOGUE_ROW * max(tiling.epilogue_rows - 64, 0)
    return max(
        max(phase_a, phase_c) + chunk + _SCOPED_VMEM_BASE,
        phase_b + 4 * tiling.block_q * scores + _SCOPED_VMEM_PHASE_B,
    )


def stack(
    x: jax.Array,
    weights: Mapping[str, jax.Array],
    tables: jax.Array,
    onehot: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    used: int | jax.Array,
    *,
    config: ref.Config,
    tiling: tl.Tiling,
    axis: str | None = None,
    interpret: bool | Any = False,
    return_peaks: bool = False,
    narrow_tail: bool = False,
    trace: int = 0,
    fixed_heads: jax.Array | None = None,
    prefetch_down: bool = True,
    static_structure: int | None = None,
    structure_rows: int = 1,
    cut_kv_compute: int = 0,
    split_items: bool = False,
    epilogue_chunk: int = 0,
    modulate_pieces: int = 0,
    uniform_adaln: bool = False,
    zero_ahead: bool = False,
    mask_scores: bool = False,
    sum_bounds: bool = False,
    cast_first: bool = False,
    step_tables: bool = False,
    slab_modulate: bool = False,
    kv_group: int | tuple[int, int] = 1,
) -> Any:
    """Runs every block of ``weights`` on this device's rows.

    Args:
      x: ``[T_l, H]`` bf16, this device's contiguous slice of the packed
        rows, a multiple of 128 (see ``padded_rows``).
      weights: ``ref.pack_weights``'s output, on every device.
      tables: ``[L, 6, R, H]`` from ``ref.adaln_tables``.
      onehot: ``[T_l, 128]``, ``cos`` and ``sin`` ``[T_l, D]``: this
        device's rows of ``ref.table_onehot`` and ``ref.rope_tables``.
      cos: See ``onehot``.
      sin: See ``onehot``.
      used: Rows of the whole sequence before its padding.
      config: The stack's hyper-parameters.
      tiling: Bounds on how the kernel cuts the work.
      axis: The sequence-parallel axis of the enclosing ``shard_map``, or
        None on one device; other mesh axes hold independent replicas.
      interpret: Passed to ``pallas_call`` (CPU tests).
      return_peaks: Also return ``[L, 2, 8, 128]`` f32 peaks: per layer, row 0
        of ``[0]`` / ``[1]`` holds each head's (lane's) largest squared q / k
        norm over this device's rows (q in log2 score units).
      fixed_heads: ``[L, heads]`` bool: heads to run at a fixed max besides
        the layers the norm weights prove (``fixed_max_layers``). The caller
        vouches for their scores: ``layer_bounds`` of their peaks must stay at
        or under the fixed-max bound (``safe_heads``), or the result is not
        the reference's.
      trace: xprof trace regions in the kernel: 1 per layer phase and
        their tails, 2 also per row tile and stream, 3 also per weight
        stream's lead (profiling only).
      narrow_tail: With a static ``used``, run the last real query tile's
        attention on its real rows only (rounded up to 128): the same math,
        rounded differently (one ulp here and there).
      prefetch_down: Phase C's down projection gets its first weight tile from
        a ``[ffn, down_cols]`` bf16 buffer of the MLP's scope, loaded during
        the up projection, so its first matmul waits for no load.
      static_structure: With a traced ``used``, a static row count whose
        ``loop_structure`` the traced one shares (the caller checks that it
        does): the loops take their shape from it as from a static ``used``
        (``narrow_tail`` and the dense walk below), while the masks read the
        traced one. The result is the static ``used``'s, bit for bit; one
        compiled program serves every ``used`` of the structure. None: a
        traced ``used`` takes the generic walk, without either.
      structure_rows: The live lengths from ``static_structure`` on that the
        call's loops cover, within one query tile and one key tile of the
        dense walk: the loops run the last one's query rows and real key
        sub-blocks, and mask every sub-block the first one does not fill. The
        traced ``used`` may be any of them, with the same bits as its own
        ``loop_structure``: what the wider loops add are keys at weight 0 and
        padding rows, whose attention is cleared. 1: that structure only.

        The dense walk: a static ``used`` (or structure) that leaves no query
        tile of padding rows walks every item over the same real key tiles.
        Phase B runs one loop per query width whose body is a single softmax
        variant (small loop bodies stay resident in the instruction memory),
        the last key tile peeled with the one cut variant; each item starts
        from the zero fill. The same real rows, bit for bit.
      cut_kv_compute: With the dense walk and ``narrow_tail``,
        the fixed-max softmax halves the last sub-block of its cut key tile
        that holds real keys while those keys fit in the first half and the
        half keeps at least this many keys (a multiple of 16; 0: off): at
        2,048-key sub-blocks and at most 1,024 real keys there, one 1,024-key
        sub-block instead of 2,048 keys. The dropped keys are padding, their
        probabilities exactly 0: the row sum and the P V product lose only
        trailing zero terms, the same bits where those reductions keep the
        first half's order (interpret mode checks it). ``loop_structure``
        takes the same value.
      split_items: With the dense walk and a narrowed tail
        (``narrow_tail``), phase B runs every head's full-width items in one
        loop and the tail items after them in a second, each loop body one
        query width (two smaller hot loops). Each item keeps its own running
        state, key walk and output rows, so only their order changes: the
        same bits. bulk_exchange's sends for head k + 1 go out during head
        k's full-width items.
      epilogue_chunk: Phase A's pipelined QKV epilogue (q/k norms, RoPE,
        staging) in chunks of this many rows and a shorter last one instead
        of ``tiling.epilogue_rows``. Any chunk computes the same per-row
        values: the same bits. 0: off.
      modulate_pieces: The next row tile's modulate
        in this many pieces of whole chunks (``tiling.chunk_rows``), one per
        head group step from the middle of the tile on, instead of 2 (1 at an
        odd number of chunks): at one chunk a piece, each piece fits under
        its step's QKV matmul instead of running after it with the MXUs idle.
        Each chunk computes the same values (``modulate_slabs``), so the same
        bits. 0: off.
      uniform_adaln: In phase C, a row tile whose one-hot rows are all the
        same (``uniform_row_tiles``) modulates the MLP's input with norm2's
        shift and scale looked up once (``fill``'s ``[1, H]`` f32 rows)
        instead of a one-hot matmul per chunk; other tiles keep the lookups.
        ``fill`` is the same lookup on the tile's first rows and every row of
        the tile has the same one-hot row: the same bits. (The residual gates
        of the output and down projections keep their lookups: their streams
        schedule no shorter without them.)
      zero_ahead: With the dense walk, each item's running
        state (sum and output zero, the online max at the mask value, the tail
        tile's padding sums one) is written at the end of the item before it,
        in its epilogue's block, instead of at the start of the item: the
        stores run under the epilogue's transposes rather than ahead of the
        item's first key tile. The same state, so the same bits.
      mask_scores: A masked sub-block (keys past ``used``) subtracts a per-key
        column from its scores, the fixed max (the online softmax: 0) at a
        visible key and +inf at a masked one, in place of selecting its
        probabilities (the online softmax's masked max too): a visible score
        gets the same difference, a masked one -inf and ``exp2(-inf)`` the
        select's +0. The same probabilities and max, so the same bits, with no
        per-element select between the EUP's results and the sums.
      sum_bounds: The peaks certify by the softmax's own row sums instead of
        the q/k norms: phase A records no peaks, and each item of a layer the
        norm weights leave unproven records, at its head's lane, the largest
        fixed-max row sum of its real rows (``l``; online ``l * 2^(m -
        17)``, the sum a fixed max would take) in row 0 of peaks[0] and
        the largest reciprocal of one in peaks[1], maxed over the head's items
        (``sum_safe_heads``). A fixed-max head whose sums stay in
        [2^_SUM_LO, 2^_SUM_HI] ran the softmax up to rounding (see
        ``_SUM_LO``), whatever its q/k norms. Only the peaks change, not the
        rows.
      cast_first: Phase B's item epilogue rounds o / l to bf16 before the
        transpose into the output tile instead of after it (half the bytes
        through the transposes): the same values, the same bits.
      step_tables: Phase A's per-step scalars (row tile, head group, staging
        slot) and each head's owner and local index come from SMEM tables
        filled once a call instead of integer divisions every step, whose
        chains lengthen the scalar blocks around each step's matmul (the
        MXUs idle there). The same steps, the same bits. At most 256 row
        tiles, head groups, staging slots, devices and heads a device (each
        an 8-bit field).
      slab_modulate: With uniform_adaln, phase C's uniform tiles modulate the
        MLP input as phase A's modulate does (``modulate_slabs``: each
        row's rms factor, then 256-lane slabs) instead of whole rows a chunk,
        whose spills lengthen the pass the MXUs idle through between the
        output and the up projection. The same values, the same bits.
      kv_group: With the dense walk, phase B moves and walks the
        keys this many of ``tiling``'s key tiles at a time: one DMA and one
        step of the key loop per group, its sub-blocks those of one key tile
        (``block_kv_compute``, ``block_kv_compute_online``), so each row's
        running sum and output add the same sub-blocks in the same order and
        every cut parameter (``cut_kv_compute``, ``narrow_tail``) sees the
        same last sub-block: the same bits, with
        1 / kv_group of the key steps and their DMAs. (A fixed-max key tile
        after a group's first adds its P V to the running output through an
        identity select on a traced flag: without it the compiler sums two
        tiles' P V in the MXU before adding them to the output, another
        rounding.) The q, k, v buffer grows to a whole number of groups (its
        extra rows are only ever copied, never read); a group's K and V take
        kv_group times the VMEM. The loop structure is the plain one's
        (``loop_structure``): a group's cut follows from the key tiles'. 1:
        off, the plain program; other walks ignore it. A pair: the fixed-max
        and the online softmax's groups.

    Returns:
      ``[T_l, H]`` bf16, the rows after the last block. Rows from ``used``
      on are padding: finite, but not the reference's. Then the peaks if
      ``return_peaks``.

    Raises:
      ValueError: If the shapes do not tile (see ``tl.Tiling.fit``) or an
        option is out of range.
    """
    devices = lax.axis_size(axis) if axis is not None else 1
    rows = x.shape[0]
    group = weights["wqkv"].shape[-1] // (3 * config.head_dim)
    tiling, groups = check_options(
        config,
        tiling,
        rows,
        devices,
        group,
        cut_kv_compute=cut_kv_compute,
        epilogue_chunk=epilogue_chunk,
        modulate_pieces=modulate_pieces,
        kv_group=kv_group,
        step_tables=step_tables,
    )
    layers = weights["wqkv"].shape[0]
    if tables.shape[0] != layers or (
        isinstance(used, numbers.Integral) and not 0 < used <= rows * devices
    ):
        raise ValueError(
            f"MiniMax H3 megakernel takes tables for its {layers} layers and"
            f" 0 < used <= {rows * devices} rows; got {tables.shape[0]} and"
            f" {used}"
        )
    if tables.shape[2] > TABLE_LANES:
        raise ValueError(f"{tables.shape[2]} AdaLN rows exceed {TABLE_LANES}")
    dim = config.head_dim
    local_heads = config.heads // devices
    # The bulk exchange (see the module docstring); one device exchanges
    # nothing, and one head a device sends it all first.
    bulk = devices > 1 and local_heads > 1
    attn_shape = (2, rows, config.width)
    norm_proven = fixed_max_layers(weights, config)
    # Bit 5: the norm weights bound the layer (a fixed max, no peaks).
    flags = 32 * norm_proven.astype(jnp.int32)
    if config.heads > 64:
        raise ValueError(f"{config.heads} heads exceed two 32-bit flag words")
    head_fixed = jnp.broadcast_to(norm_proven[:, None], (layers, config.heads))
    if fixed_heads is not None:
        head_fixed = head_fixed | fixed_heads.astype(bool)
    meta = jnp.concatenate(
        (
            jnp.asarray(used, jnp.int32).reshape(1),
            flags,
            head_words(head_fixed).reshape(-1),
            row_tile_modes(onehot, tiling.qkv_rows),
            *((uniform_row_tiles(onehot, tiling.mlp_rows),) if uniform_adaln else ()),
            *(
                (row_chunk_ids(onehot, tiling.chunk_rows, tables.shape[2]),)
                if (
                    tables.shape[2] % 16 == 0
                    and tables.shape[2] <= 16
                    and rows % tiling.chunk_rows == 0
                )
                else ()
            ),
        )
    )
    # The loops' shape comes from a static ``used`` (or ``static_structure``
    # standing in for a traced one); the masks read the meta word.
    shape_used = used
    if static_structure is not None and not isinstance(used, numbers.Integral):
        if not 0 < static_structure <= rows * devices:
            raise ValueError(
                f"static_structure takes 0 < rows <= {rows * devices}; got"
                f" {static_structure}"
            )
        shape_used = int(static_structure)
    # The last live length the loops cover; ``shape_used`` is the first.
    shape_last = shape_used
    if structure_rows > 1 and shape_used is not used:
        shape_last = shape_used + structure_rows - 1
        if shape_last > rows * devices or any(
            (shape_used - 1) // tile != (shape_last - 1) // tile
            for tile in (tiling.block_q, tiling.block_kv)
        ):
            raise ValueError(
                f"structure_rows={structure_rows} from live length {shape_used}"
                f" leaves its {tiling.block_q}-row query tile, its"
                f" {tiling.block_kv}-row key tile or the {rows * devices} rows"
            )
    # A static ``used`` whose last real query tile holds few real rows: that
    # tile's attention runs on its first ``tail_rows`` (a multiple of 128).
    tail_rows, cut_subs, cut_full = 0, (0, 0), (0, 0)
    # The dense walk: a static ``used`` that leaves no query tile of padding
    # rows, every item walks the same real key tiles.
    static_used = 0
    if (
        isinstance(shape_used, numbers.Integral)
        and rows * devices - shape_used < tiling.block_q
    ):
        static_used = int(shape_used)
    if (rows * devices) % tiling.block_kv and not static_used:
        raise ValueError(
            f"a key tile of {tiling.block_kv} rows that does not divide"
            f" {rows * devices} rows takes the dense walk (a static live length"
            " that leaves no query tile of padding)"
        )
    if shape_last is not shape_used and not static_used:
        raise ValueError("structure_rows takes the dense walk")
    # The dense walk's key tiles (fixed-max, online): kv_group of the tiling's.
    kv_group = tuple(int(group) for group in groups) if static_used else (1, 1)
    walks = tuple(tiling.block_kv * group for group in kv_group)
    # The q, k, v buffer holds whole key groups: the last group's DMA may
    # reach past the rows, into rows nothing reads.
    kv_shape = (
        2,
        local_heads,
        3,
        max(-(-rows * devices // walk) * walk for walk in walks),
        dim,
    )
    # The exchange buffers start uninitialized: the kernel writes every row
    # before it reads it.
    kv = jax.ShapeDtypeStruct(kv_shape, _BF16)
    attn = jax.ShapeDtypeStruct(attn_shape, _BF16)
    if narrow_tail and isinstance(shape_used, numbers.Integral):
        in_last = shape_last - (shape_last - 1) // tiling.block_q * tiling.block_q
        if -(-in_last // 128) * 128 < tiling.block_q:
            tail_rows = -(-in_last // 128) * 128
        # The last real key tile's real rows, in sub-blocks of each softmax.
        first_cuts, in_cuts = (
            tuple(value - (value - 1) // walk * walk for walk in walks)
            for value in (shape_used, shape_last)
        )
        subs = tuple(
            tl.divisor(tiling.block_kv, compute, 16)
            for compute in (tiling.block_kv_compute, tiling.block_kv_compute_online)
        )
        cut_subs = tuple(-(-in_cut // sub) for in_cut, sub in zip(in_cuts, subs))
        # Of those, the ones that hold real keys only.
        cut_full = tuple(in_cut // sub for in_cut, sub in zip(first_cuts, subs))
        cut_keys = _cut_keys(in_cuts[0], subs[0], cut_kv_compute)
        # loop_structure already buckets live lengths on 128-row boundaries when
        # structure_rows == 1, so when block_q, walk, and sub0 are multiples of
        # 128, tightening the last sub-block to ceil(real0 / 128) * 128 is
        # invariant within every bucket and skips dead QK/exp2 rows without
        # changing _cut_keys's contract.
        if (
            cut_kv_compute
            and shape_last is shape_used
            and tiling.block_q % 128 == 0
            and walks[0] % 128 == 0
            and subs[0] % 128 == 0
        ):
            real0 = in_cuts[0] - (cut_subs[0] - 1) * subs[0]
            tight = -(-real0 // 128) * 128
            if tight < (cut_keys or subs[0]):
                cut_keys = tight
    else:
        cut_keys = 0
    operands = (x, onehot, cos, sin, tables, *(weights[name] for name in _WEIGHT_ORDER))
    hbm = pl.BlockSpec(memory_space=pl.ANY)
    kernel = functools.partial(
        _kernel,
        config=config,
        tiling=tiling,
        axis=axis,
        devices=devices,
        tail_rows=tail_rows,
        trace=trace,
        cut_subs=cut_subs,
        cut_full=cut_full,
        cut_keys=cut_keys,
        split_items=split_items,
        epilogue_chunk=epilogue_chunk,
        modulate_pieces=modulate_pieces,
        uniform_adaln=uniform_adaln,
        zero_ahead=zero_ahead,
        sum_bounds=sum_bounds,
        cast_first=cast_first,
        step_tables=step_tables,
        slab_modulate=slab_modulate,
        mask_scores=mask_scores,
        kv_group=kv_group,
        static_used=static_used,
        clear_tail=shape_last is not shape_used,
        prefetch_down=prefetch_down,
    )
    # bulk_exchange: kv_mine, an output after the four; kv receive per (parity,
    # local head); phase B's send semaphore and every device's head order
    # after the other scratch.
    bulk_out, bulk_scratch = (), ()
    # The norm weights, double buffered by layer parity.
    norm_slots = (2,)
    kv_recv = pltpu.SemaphoreType.DMA((2,))
    if bulk:
        kernel = functools.partial(
            _kernel_bulk, inner=kernel, outputs=1 + len(operands)
        )
        bulk_out = (jax.ShapeDtypeStruct((devices, local_heads, 3, rows, dim), _BF16),)
        kv_recv = pltpu.SemaphoreType.DMA((2, local_heads))
        bulk_scratch = (
            pltpu.SemaphoreType.DMA((1,)),
            # One spare slot a row, as head_order.
            pltpu.SMEM((devices, local_heads + 1), jnp.int32),
        )
    out = pl.pallas_call(
        kernel,
        out_shape=(
            *(jax.ShapeDtypeStruct(a.shape, _BF16) for a in (x, kv, attn)),
            jax.ShapeDtypeStruct((layers, 2, 8, TABLE_LANES), _F32),
            *bulk_out,
        ),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            in_specs=[hbm] * len(operands),
            out_specs=[hbm] * (4 + len(bulk_out)),
            scratch_shapes=[
                pltpu.VMEM((*norm_slots, 2, 1, config.hidden), _BF16),
                pltpu.VMEM((*norm_slots, 2, 1, dim), _BF16),
                pltpu.SemaphoreType.DMA((4,)),
                # kv send per (slot, head), kv receive, attn send, attn
                # receive.
                pltpu.SemaphoreType.DMA((tiling.stage_slots * group,)),
                kv_recv,
                *[pltpu.SemaphoreType.DMA((2,))] * 2,
                pltpu.VMEM((2, 8, TABLE_LANES), _F32),
                pltpu.SemaphoreType.DMA((1,)),
                # One spare slot: the compaction writes before it counts.
                pltpu.SMEM((local_heads + 1,), jnp.int32),
                *bulk_scratch,
            ],
        ),
        # Operand 0 is the scalar prefetch; x (1) is updated in place.
        input_output_aliases={1: 0},
        compiler_params=pltpu.CompilerParams(
            collective_id=_COLLECTIVE_ID if devices > 1 else None,
            vmem_limit_bytes=tiling.vmem_limit_bytes,
            disable_bounds_checks=True,
            flags=(
                {"XLA_TPU_EXTRA_HOISTING_RANGE_FOR_REGISTER_PRODUCERS": 768}
                if (
                    devices in (2, 4, 8)
                    and tiling.block_q <= 4864
                    and tiling.qkv_rows <= 608
                    and tiling.mlp_rows <= 608
                    and tiling.chunk_rows >= 32
                )
                else None
            ),
        ),
        interpret=interpret,
        name="minimax_h3_stack",
    )(meta, *operands)
    result = (out[0],) + ((out[3],) if return_peaks else ())
    return result if len(result) > 1 else result[0]


def _cut_keys(in_cut: int, sub: int, minimum: int) -> int:
    """``stack``'s cut_kv_compute: the keys the last sub-block that holds real
    keys of a cut key tile with ``in_cut`` real keys runs, at ``sub``-key
    sub-blocks: the sub-block halved while its real keys fit in the first
    half and the half keeps ``minimum`` keys; 0 if it is not halved (or
    ``minimum`` is 0)."""
    if not minimum:
        return 0
    real = in_cut - (-(-in_cut // sub) - 1) * sub
    keys = sub
    while keys % 32 == 0 and keys // 2 >= max(real, minimum):
        keys //= 2
    return keys if keys < sub else 0


def loop_structure(
    used: int,
    rows: int,
    devices: int,
    config: ref.Config,
    tiling: tl.Tiling,
    cut_kv_compute: int = 0,
) -> tuple[int, ...]:
    """What ``stack``'s loops take from a static ``used`` (``narrow_tail``
    on): the last real query tile and its
    rows rounded up to 128, the last real key tile, whether ``used`` cuts it
    and its real and all-real sub-blocks of each softmax, and whether a query
    tile holds only padding; with ``stack``'s ``cut_kv_compute`` also the
    keys its fixed-max cut tile's last real sub-block runs. Two row counts
    with the same structure run the same loops; ``static_structure`` lets a
    traced ``used`` take them.
    """
    fitted = tiling.fit(config, rows, devices)
    block_q, block_kv = fitted.block_q, fitted.block_kv
    in_last = used - (used - 1) // block_q * block_q
    in_cut = used - (used - 1) // block_kv * block_kv
    subs = [
        tl.divisor(block_kv, compute, 16)
        for compute in (fitted.block_kv_compute, fitted.block_kv_compute_online)
    ]
    return (
        (used - 1) // block_q,
        -(-in_last // 128) * 128,
        (used - 1) // block_kv,
        int(used % block_kv != 0),
        *(-(-in_cut // sub) for sub in subs),
        *(in_cut // sub for sub in subs),
        int(rows * devices - used < block_q),
        *((_cut_keys(in_cut, subs[0], cut_kv_compute),) if cut_kv_compute else ()),
    )


def safe_heads(peaks: jax.Array, margin: float = 1.0) -> jax.Array:
    """``[L, heads]`` bool: ``safe_layers`` per head (lane)."""
    return layer_bounds(peaks) * margin * _BOUND_SLACK <= _FIXED_BOUND


def sum_safe_heads(peaks: jax.Array, margin: float = 0.0) -> jax.Array:
    """``[L, heads]`` bool from ``stack``'s ``sum_bounds`` peaks (maxed over
    devices first): every real row's fixed-max sum of the head within
    [2^(_SUM_LO + margin), 2^(_SUM_HI - margin)] (``margin`` in log2 units).
    A head with no rows recorded (norm-proven layers) reads True."""
    top, inv = peaks[..., 0, 0, :], peaks[..., 1, 0, :]
    return (top <= 2.0 ** (_SUM_HI - margin)) & (inv <= 2.0 ** (-_SUM_LO - margin))


def layer_bounds(peaks: jax.Array) -> jax.Array:
    """``[L, heads]`` score bounds (log2 units) from ``stack``'s peaks,
    maxed over devices first: by Cauchy-Schwarz no score exceeds its head's
    largest q norm times its largest k norm."""
    return jnp.sqrt(peaks[..., 0, 0, :] * peaks[..., 1, 0, :])


def safe_layers(peaks: jax.Array, margin: float = 1.0) -> jax.Array:
    """``[L]`` bool: layers whose every head's bound, times ``margin``, keeps
    the fixed-max softmax exact (the f32 dot of bf16 rows is within
    128 x 2^-24 of the bound, far inside the slack)."""
    return (layer_bounds(peaks) * (margin * _BOUND_SLACK) <= _FIXED_BOUND).all(axis=-1)
