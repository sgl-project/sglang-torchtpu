# SPDX-License-Identifier: Apache-2.0
"""ShortConv with 2D activation I/O and a register-striped full-tile path.

Prefill carries FP32 history across ordered token blocks. Decode stages the
active batch at full channel width when the rows are tile-aligned and fit
in VMEM. Both paths update only the requested slots of the donated pool.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

_TOKEN_TILE = 128  # Rows per activation DMA for packed requests.
_LONG_TILE = 2 * _TOKEN_TILE  # Amortize transfers on long single requests.
_PREFETCH = 4  # Four input and four output tiles use at most 8 MiB.
_BOUNDARY = 32  # VMEM rows per window when a tile spans requests.
_STRIPE = 16  # Whole BF16 stores and 32 FP32 vectors per 2048-channel stripe.
_DECODE_TILE = 8  # FP32 sublanes per vector for the tiled fallback.
_LANES = 128
_STAGED_MIN_CHANNELS = 8 * _LANES  # One 8 x 128 FP32 tile per history row.
_STAGED_MAX_REQUESTS = 64  # Bound both SMEM scans, even for narrower rows.
_WIDE_HISTORY_BYTES = 1 << 20  # Cap the staged FP32 history at 1 MiB.
_WIDE_STRIPE_ELEMENTS = _STRIPE * 2048  # 32 FP32 vectors per live operand.


def _channel_tile(channels):
    # Every native state row and every channel partition must be DMA aligned.
    # Full-width copies alone do not make small channel counts DMA safe.
    if channels <= 0 or channels % 128:
        raise ValueError(
            "TPU ShortConv requires channels to be a positive multiple of 128"
        )
    # A partition of the rank-one bias also needs a power-of-two block size.
    return next(c for c in (2048, 1024, 512, 256, 128) if channels % c == 0)


def _transfer_prefill_history(slots, starts, flags, pool, bank, sem, *, write):
    """Batch disjoint history DMAs before the first tile or after the last.

    Args:
        slots, starts, flags: Dynamic SMEM slots, token offsets and prefix bits.
        pool: Aliased HBM pool. Active requests must own distinct positive slots.
        bank: FP32 VMEM [physical batch, 2, 1, C], indexed by request.
        sem: Private DMA semaphore for this direction, initially empty.
        write: Static direction. Prefix is needed only on the read path.
    """

    def issue(r, count):
        slot = slots[r]
        active = (slot > 0) & (starts[r] < starts[r + 1])
        copy = active if write else active & (flags[r] != 0)

        @pl.when(copy)
        def start():
            if write:
                pltpu.make_async_copy(bank.at[r], pool.at[slot], sem).start()
            else:
                pltpu.make_async_copy(pool.at[slot], bank.at[r], sem).start()

        if not write:

            @pl.when(active & (flags[r] == 0))
            def fresh():
                for i in range(bank.shape[1]):
                    bank[r, i, 0] = jnp.zeros((bank.shape[-1],), jnp.float32)

        return count + copy.astype(jnp.int32)

    count = jax.lax.fori_loop(0, bank.shape[0], issue, jnp.int32(0))

    @pl.when(count > 0)
    def drain():
        # The wait descriptor provides only the byte count. No new DMA starts.
        size = bank.at[pl.ds(0, count)]
        pltpu.make_async_copy(size, size, sem).wait()


def _prefill_kernel(
    slots,
    starts,
    has_prefix,
    x,
    state_in,
    weight,
    bias,
    state,
    out,
    history,
    state_sem,
    cursor,
    *,
    last_tile=None,
):
    """Compute one aligned token/channel tile, including any internal boundaries.

    Args:
        slots, starts, has_prefix: Dynamic SMEM metadata for packed requests.
        x, out: Matching static [tile tokens, block channels] VMEM blocks.
        state_in, state: Aliased FP32 [slots, K-1, 1, C] HBM references.
        weight, bias: FP32 [K, block channels] taps and optional channel bias.
        history: FP32 [K-1, 1, block channels] carry, optionally banked by request.
        state_sem: Read/write pair for banked history, one semaphore otherwise.
        cursor: SMEM index of the first unfinished request for this channel block.
        last_tile: Static final token tile index for batched history writeback.
    """
    cb, tb = pl.program_id(0), pl.program_id(1)
    tile, channels = x.shape
    staged = len(history.shape) == 4
    h = history.shape[-3]
    cols = pl.ds(cb * channels, channels)
    batch = slots.shape[0]
    w = weight[...]
    b = None if bias is None else bias[...][None, :]

    if staged:

        @pl.when(tb == 0)
        def prefetch():
            _transfer_prefill_history(
                slots,
                starts,
                has_prefix,
                state_in,
                history,
                state_sem.at[0],
                write=False,
            )

    def begin(request, slot, base):
        if staged:
            return jnp.concatenate(
                [history[request, i, 0, :][None, :] for i in range(h)], axis=0
            )

        @pl.when(starts[request] >= base)
        def initialize():
            @pl.when(has_prefix[request] == 0)
            def fresh():
                history[...] = jnp.zeros(history.shape, jnp.float32)

            @pl.when(has_prefix[request] != 0)
            def resume():
                dma = pltpu.make_async_copy(
                    state_in.at[slot, :, :, cols], history, state_sem
                )
                dma.start()
                dma.wait()

        return jnp.concatenate([history[i, 0, :][None, :] for i in range(h)], axis=0)

    def finish(request, slot, end, tail, limit):
        if staged:
            for i in range(h):
                history[request, i, 0] = tail[i]
            return

        for i in range(h):
            history[i, 0] = tail[i]

        @pl.when(end <= limit)
        def commit():
            dma = pltpu.make_async_copy(history, state.at[slot, :, :, cols], state_sem)
            dma.start()
            dma.wait()

    def convolve(old, rows):
        # Construct only the rows for each tap. The last tap uses the input directly.
        n = rows.shape[0]
        value = 0.0
        for k in range(h):
            shifted = jnp.concatenate((old[k:], rows[: n - h + k]), axis=0)
            value = value + shifted * w[k : k + 1]
        value = value + rows * w[h : h + 1]
        if b is not None:
            value = value + b
        return value

    if batch > 1:

        @pl.when(tb == 0)
        def reset():
            cursor[0] = jnp.int32(0)

    def process(offset, size):
        """Process a whole tile or one of its packed boundary windows.

        Args:
            offset: VMEM row offset within the DMA tile.
            size: Static window size in tokens, larger than the history.
        """
        # Initialize and commit at request boundaries, even across windows.
        base = tb * tile + offset
        limit = base + size
        first = jnp.minimum(cursor[0], batch - 1) if batch > 1 else 0
        slot = slots[first]
        end = starts[first + 1]

        def full_tile():
            old = begin(first, slot, base)
            # Static slices keep the BF16 block in VMEM. Only the incoming halo
            # crosses stripes. Wider kernels can use the entire tile as one stripe.
            stripe = _STRIPE if h < _STRIPE else size
            for row in range(0, size, stripe):
                block = pl.ds(offset + row, stripe)
                rows = x[block, :].astype(jnp.float32)
                out[block, :] = convolve(old, rows).astype(out.dtype)
                old = rows[-h:]
            finish(first, slot, end, old, limit)
            if batch > 1:
                cursor[0] = first + (end == limit).astype(jnp.int32)

        def boundary_tile():
            # Only packed tiles split, once. Keep the cursor and FP32 history
            # across windows. Wider filters need the whole tile for their halo.
            if batch > 1 and h < _BOUNDARY < size:

                def window(i, _):
                    process(i * _BOUNDARY, _BOUNDARY)

                jax.lax.fori_loop(0, size // _BOUNDARY, window, None)
                return

            block = pl.ds(offset, size)
            current = x[block, :].astype(jnp.float32)
            zero = jnp.zeros(current.shape, jnp.float32)

            def segment(request, result):
                target = slots[request]
                stop = starts[request + 1]
                lo = jnp.maximum(starts[request] - base, 0)
                hi = jnp.minimum(stop - base, size)
                count = hi - lo

                def active():
                    old = begin(request, target, base)
                    rows = pltpu.roll(current, (size - lo) % size, axis=0)
                    value = convolve(old, rows)
                    # Rotate only valid inputs into the static tail slice. Preserve
                    # incoming FP32 rows for segments shorter than the history.
                    tail = pltpu.roll(rows, size - count, axis=0)[-h:]
                    for short_len in range(1, h):
                        short = jnp.concatenate(
                            (old[short_len:], rows[:short_len]), axis=0
                        )
                        tail = jnp.where(count == short_len, short, tail)
                    finish(request, target, stop, tail, limit)
                    pos = jax.lax.broadcasted_iota(jnp.int32, current.shape, 0)
                    placed = pltpu.roll(value, lo, axis=0)
                    return jnp.where((pos >= lo) & (pos < hi), placed, result)

                return jax.lax.cond((target > 0) & (count > 0), active, lambda: result)

            if batch == 1:
                result = segment(0, zero)
            else:

                def overlaps(carry):
                    r, _ = carry  # starts[batch] is the valid end sentinel.
                    return (r < batch) & (starts[r] < limit)

                def visit(carry):
                    r, result = carry
                    result = segment(r, result)
                    cursor[0] = r + (starts[r + 1] <= limit).astype(jnp.int32)
                    return r + 1, result

                _, result = jax.lax.while_loop(overlaps, visit, (cursor[0], zero))
            out[block, :] = result.astype(out.dtype)

        covered = (slot > 0) & (starts[first] <= base) & (end >= limit)
        jax.lax.cond(covered, full_tile, boundary_tile)

    process(0, tile)
    if staged:

        @pl.when(tb == last_tile)
        def scatter():
            _transfer_prefill_history(
                slots, starts, has_prefix, state, history, state_sem.at[1], write=True
            )


def _decode_kernel(
    slots,
    x,
    state_in,
    weight,
    bias,
    state,
    out,
    history,
    read_sem,
    write_sem,
    *,
    batch_tile,
    channels,
):
    """Decode a channel partition for arbitrary filter widths and batch sizes.

    Args:
        slots: Scalar SMEM indices, padded to a multiple of batch_tile.
        x, out: VMEM activation tiles [batch_tile, channels].
        state_in, state: Aliased native FP32 pool [S, K-1, 1, C].
        weight, bias: FP32 taps and optional bias for this channel partition.
        history: FP32 scratch [batch_tile, K-1, 1, channels].
        read_sem, write_sem: Independent DMA semaphores per request.
        batch_tile, channels: Static counts of requests and channels per tile.
    """
    cb, rb = pl.program_id(0), pl.program_id(1)
    col = cb * channels
    h = history.shape[1]
    history[...] = jnp.zeros(history.shape, jnp.float32)

    def load(row):
        return pltpu.make_async_copy(
            state_in.at[slots[rb * batch_tile + row], :, :, pl.ds(col, channels)],
            history.at[row],
            read_sem.at[row],
        )

    def store(row):
        return pltpu.make_async_copy(
            history.at[row],
            state.at[slots[rb * batch_tile + row], :, :, pl.ds(col, channels)],
            write_sem.at[row],
        )

    for row in range(batch_tile):
        pl.when(slots[rb * batch_tile + row] > 0)(lambda row=row: load(row).start())
    for row in range(batch_tile):
        pl.when(slots[rb * batch_tile + row] > 0)(lambda row=row: load(row).wait())

    value = jnp.zeros((batch_tile, channels), jnp.float32)
    w = weight[...].astype(jnp.float32)
    current = x[...].astype(jnp.float32)
    for k in range(h):
        prev = jnp.concatenate(
            [history[row, k, 0][None, :] for row in range(batch_tile)], axis=0
        )
        value = value + prev * w[k : k + 1]
    value = value + current * w[h : h + 1]
    if bias is not None:
        value = value + bias[...].astype(jnp.float32)[None, :]
    # Concatenate i32 rows before comparing: concatenating predicate vectors
    # asks Mosaic to bitcast i1 registers to i32 on multi-request tiles.
    slot_rows = jnp.concatenate(
        [
            jnp.broadcast_to(slots[rb * batch_tile + row], (1, channels))
            for row in range(batch_tile)
        ],
        axis=0,
    )
    # Store the whole BF16 tile: single-row stores would require packed
    # sublane read/modify/write on TPU.
    out[...] = jnp.where(slot_rows > 0, value, 0).astype(out.dtype)
    for row in range(batch_tile):
        active = slots[rb * batch_tile + row] > 0

        @pl.when(active)
        def commit(row=row):
            for k in range(h - 1):
                history[row, k, 0] = history[row, k + 1, 0]
            history[row, h - 1, 0] = current[row]
            store(row).start()

    for row in range(batch_tile):
        pl.when(slots[rb * batch_tile + row] > 0)(lambda row=row: store(row).wait())


def _decode_wide_kernel(
    slots, x, state_in, weight, bias, state, out, history, sem, read_sems=None
):
    """Overlap disjoint state DMAs with three-tap decode.

    Args:
        slots: Dynamic SMEM indices. Positive slots are unique.
        x, out: VMEM blocks [B, C/128, 128]. Each row spans whole tiles.
        state_in, state: Aliased FP32 pool views [S, 2, C/128, 128].
        weight, bias: Three FP32 taps and optional bias in the same row layout.
        history: FP32 scratch [B, 2, C/128, 128] for the active batch.
        sem: Shared write semaphore, also used for non-streaming reads.
        read_sems: One read semaphore per complete stripe, absent for other shapes.
    """
    batch, sublanes, lanes = x.shape
    # Never trace an oversized rectangle when the pool has fewer real slots
    # than the padded batch. Check interiors too: endpoints miss permutations.
    can_coalesce = state_in.shape[0] > batch
    if can_coalesce:
        first = slots[0]
        dense = (first > 0) & (first <= state_in.shape[0] - batch)
        for row in range(1, batch):
            dense &= slots[row] == first + row

    def scatter(start, stop, write, signal, *, count_rows=True):
        def issue(row, count):
            slot = slots[row]

            @pl.when(slot > 0)
            def active():
                if write:
                    pltpu.make_async_copy(
                        history.at[row], state.at[slot], signal
                    ).start()
                else:
                    pltpu.make_async_copy(
                        state_in.at[slot], history.at[row], signal
                    ).start()

            @pl.when(slot <= 0)
            def padding():
                if write:
                    out[row] = jnp.zeros(out.shape[1:], out.dtype)
                else:
                    history[row] = jnp.zeros(history.shape[1:], history.dtype)

            return count + (slot > 0).astype(jnp.int32) if count_rows else count

        return jax.lax.fori_loop(start, stop, issue, 0)

    def wait_rows(signal, count):
        @pl.when(count > 0)
        def drain():
            # This descriptor specifies only the byte count, with no new DMA.
            size = history.at[pl.ds(0, count)]
            pltpu.make_async_copy(size, size, signal).wait()

    def transfer(write):
        def contiguous():
            ids = pl.ds(first, batch)
            if write:
                dma = pltpu.make_async_copy(history, state.at[ids], sem)
            else:
                dma = pltpu.make_async_copy(state_in.at[ids], history, sem)
            dma.start()
            dma.wait()

        def scattered():
            wait_rows(sem, scatter(0, batch, write, sem))

        if can_coalesce:
            jax.lax.cond(dense, contiguous, scattered)
        else:
            scattered()

    def compute(block, w, b):
        prev = history[block, 0]
        last = history[block, 1]
        current = x[block].astype(jnp.float32)
        value = prev * w[0] + last * w[1] + current * w[2]
        if b is not None:
            value += b
        history[block, 0] = last
        history[block, 1] = current
        out[block] = value.astype(out.dtype)

    # The two inner axes are tiled. A short final group needs no padding.
    rows = max(1, _WIDE_STRIPE_ELEMENTS // (sublanes * lanes))

    def stream(contiguous):
        # Each stripe has a private read semaphore. Later reads cannot satisfy
        # an earlier wait. Positive slot IDs and history slices are disjoint.
        reads = []
        counts = []
        for group in range(batch // rows):
            start = group * rows
            signal = read_sems.at[group]
            if contiguous:
                dma = pltpu.make_async_copy(
                    state_in.at[pl.ds(first + start, rows)],
                    history.at[pl.ds(start, rows)],
                    signal,
                )
                dma.start()
                reads.append(dma)
            else:
                counts.append(scatter(start, start + rows, False, signal))

        w = weight[...]
        b = None if bias is None else bias[...]
        for group in range(batch // rows):
            start = group * rows
            if contiguous:
                reads[group].wait()
            else:
                wait_rows(read_sems.at[group], counts[group])
            compute(pl.ds(start, rows), w, b)
            if contiguous:
                pltpu.make_async_copy(
                    history.at[pl.ds(start, rows)],
                    state.at[pl.ds(first + start, rows)],
                    sem,
                ).start()
            else:
                scatter(start, start + rows, True, sem, count_rows=False)

        # Reads and writes use the same slots. Drain all live bytes once.
        if contiguous:
            pltpu.make_async_copy(history, history, sem).wait()
        else:
            wait_rows(sem, sum(counts))

    if read_sems is not None:
        jax.lax.cond(dense, lambda: stream(True), lambda: stream(False))
        return

    transfer(write=False)
    w = weight[...]
    b = None if bias is None else bias[...]
    full_rows = batch - batch % rows
    if full_rows:

        @pl.loop(0, full_rows, step=rows)
        def stripe(start):
            compute(pl.ds(start, rows), w, b)

    if full_rows < batch:
        compute(pl.ds(full_rows, batch - full_rows), w, b)
    transfer(write=True)


def short_conv_pallas(
    x,
    weight,
    bias,
    state,
    slots,
    starts,
    has_prefix,
    *,
    decode,
    interpret=False,
):
    """Return (aliased FP32 state, x.dtype output); real slots must be unique.

    Shapes: x[T,C], weight[C,K], state[S,K-1,1,C]. C must be a positive
    multiple of 128 for native-state DMA. Slot 0 is never written.
    starts[B+1] describes packed prefill; prefix[B] controls old state reads.
    Decode consumes one token per slot. In prefill, empty requests leave
    state unchanged. Inactive rows and unused token capacity return zeros.
    Only static shapes select the schedule. For CPU checks, pass
    ``interpret=pltpu.InterpretParams(detect_races=True)``.
    """
    tokens, channels = x.shape
    h = weight.shape[1] - 1
    assert h > 0 and state.shape[1:] == (h, 1, channels)
    assert state.dtype == jnp.float32
    bc = _channel_tile(channels)
    if tokens == 0 or slots.shape[0] == 0:
        return state, jnp.zeros_like(x)
    slots = slots.astype(jnp.int32)
    weight = weight.T.astype(jnp.float32)
    bias = None if bias is None else bias.astype(jnp.float32)
    # JAX 0.8.1's TPU interpreter reuses aliased buffers only for ANY.
    # Keep the explicit native HBM placement when lowering for the device.
    hbm = pl.BlockSpec(memory_space=pl.ANY if interpret else pltpu.MemorySpace.HBM)

    # A full BF16 row must span a whole 16 x 128 tile, even for singleton
    # requests. This also makes every FP32 history row independently DMA-able.
    if (
        decode
        and h == 2
        and channels % (_STRIPE * _LANES) == 0
        and tokens * h * channels * state.dtype.itemsize <= _WIDE_HISTORY_BYTES
    ):
        # Keep the slot and tap axes outside both tiled dimensions. Each tap
        # can be loaded and stored as a block without assembling 64 vectors.
        tile = (channels // _LANES, _LANES)
        pool = state.reshape(state.shape[0], h, *tile)
        inputs = x.reshape(tokens, *tile)
        full = pl.BlockSpec()
        scratch = (pltpu.VMEM((tokens, h, *tile), jnp.float32), pltpu.SemaphoreType.DMA)
        # One independent read per full compute stripe. The history cap bounds
        # this at four groups. A single stripe cannot overlap with a successor.
        groups, tail = divmod(tokens * channels, _WIDE_STRIPE_ELEMENTS)
        if (
            pool.shape[0] > tokens
            and _WIDE_STRIPE_ELEMENTS % channels == 0
            and groups >= 2
            and not tail
        ):
            scratch += (pltpu.SemaphoreType.DMA((groups,)),)
        updated, y = pl.pallas_call(
            _decode_wide_kernel,
            out_shape=(
                jax.ShapeDtypeStruct(pool.shape, pool.dtype),
                jax.ShapeDtypeStruct(inputs.shape, inputs.dtype),
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(1,),
                in_specs=(full, hbm, full, None if bias is None else full),
                out_specs=(hbm, full),
                scratch_shapes=scratch,
            ),
            input_output_aliases={2: 0},
            interpret=interpret,
            name="lfm2_short_conv_decode_wide",
        )(
            slots,
            inputs,
            pool,
            weight.reshape(h + 1, *tile),
            None if bias is None else bias.reshape(tile),
        )
        return updated.reshape(state.shape), y.reshape(x.shape)

    wspec = pl.BlockSpec((h + 1, bc), lambda c, r, *_: (0, c))
    bspec = None if bias is None else pl.BlockSpec((bc,), lambda c, r, *_: (c,))
    state_shape = jax.ShapeDtypeStruct(state.shape, state.dtype)

    if decode:
        bt = min(_DECODE_TILE, tokens)
        padding = -tokens % bt
        if padding:
            x = jnp.pad(x, ((0, padding), (0, 0)))
            slots = jnp.pad(slots, ((0, padding),))
        xspec = pl.BlockSpec((bt, bc), lambda c, r, *_: (r, c))
        state, output = pl.pallas_call(
            functools.partial(_decode_kernel, batch_tile=bt, channels=bc),
            out_shape=(state_shape, jax.ShapeDtypeStruct(x.shape, x.dtype)),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(channels // bc, x.shape[0] // bt),
                in_specs=(xspec, hbm, wspec, bspec),
                out_specs=(hbm, xspec),
                scratch_shapes=(
                    pltpu.VMEM((bt, h, 1, bc), jnp.float32),
                    pltpu.SemaphoreType.DMA((bt,)),
                    pltpu.SemaphoreType.DMA((bt,)),
                ),
            ),
            input_output_aliases={2: 0},
            interpret=interpret,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel")
            ),
            name="lfm2_short_conv_decode",
        )(slots, x, state, weight, bias)
        return state, output[:tokens]

    batch = slots.shape[0]
    single = batch == 1
    bt = _TOKEN_TILE
    if single:
        # Halve the tile if the bucket cannot fill two transfers. Require four
        # full tiles before doubling it (at least 80% used after tile padding).
        if tokens < 2 * _TOKEN_TILE:
            bt = _TOKEN_TILE // 2
        elif tokens >= 4 * _LONG_TILE and h < _STRIPE:
            bt = _LONG_TILE
    # The tile must fit the entire halo and at least one new row.
    bt = max(bt, pl.cdiv(h + 1, _STRIPE) * _STRIPE)
    # BlockSpec handles a partial last tile for one request. Keep explicit
    # padding for packed requests to preserve prefix state locality.
    padding = 0 if single else -tokens % bt
    if padding:
        x = jnp.pad(x, ((0, padding), (0, 0)))
    grid = (channels // bc, pl.cdiv(tokens, bt))
    # Only queue whole tiles on a TPU target, including CPU-based TPU export.
    pipeline = (
        single
        and channels == bc
        and h < _STRIPE
        and x.dtype == jnp.bfloat16
        and tokens % bt == 0
        and tokens >= _PREFETCH * bt
        and pltpu.is_tpu_device()
    )

    def stream(
        slots, starts, prefix, x, src, w, b, dst, y, history, sem, cursor, buf, dma
    ):
        """Stream full-width tiles with a four-deep DMA queue in each direction.

        Args:
            x, y: Full BF16 activation arrays in token order.
            slots, starts, prefix: Dynamic single-request metadata.
            src, dst: Aliased FP32 state pool.
            w, b: FP32 weights and optional bias.
            history, sem, cursor: Carry, state DMA semaphore and request cursor.
            buf: VMEM ring of [_PREFETCH, bt, bc] BF16 output tiles.
            dma: One completion semaphore per output tile in the ring.
        """

        # JAX 0.11.2 limits emit_pipeline to two output buffers. Queue stores
        # separately and wait for each DMA before overwriting its source tile.
        def store(i):
            r = i % _PREFETCH
            return pltpu.make_async_copy(
                buf.at[r], y.at[pl.ds(i * bt, bt), :], dma.at[r]
            )

        def step(rows):
            i = pl.program_id(1)

            @pl.when(i >= _PREFETCH)
            def reclaim():
                store(i - _PREFETCH).wait()

            out = buf.at[i % _PREFETCH]
            _prefill_kernel(
                slots, starts, prefix, rows, src, w, b, dst, out, history, sem, cursor
            )
            store(i).start()

        spec = pl.BlockSpec(
            (bt, bc), lambda c, t: (t, c), pipeline_mode=pl.Buffered(_PREFETCH)
        )
        pltpu.emit_pipeline(
            step, grid=grid, in_specs=(spec,), out_specs=(), trace_scopes=False
        )(x)
        # Every slot is live because the gate requires at least four whole tiles.
        for i in range(grid[1] - _PREFETCH, grid[1]):
            store(i).wait()

    scratch = ()
    if pipeline:
        # Access the active slot directly instead of staging the whole FP32 pool.
        if not interpret:
            state = pltpu.with_memory_space_constraint(state, pltpu.MemorySpace.HBM)
        scratch = (
            pltpu.VMEM((_PREFETCH, bt, bc), x.dtype),
            pltpu.SemaphoreType.DMA((_PREFETCH,)),
        )
    # One channel block owns the full history of each active request.
    # At 2048 channels, 64 requests x 2 FP32 rows use the full 1 MiB budget.
    staged = (
        not single
        and batch <= _STAGED_MAX_REQUESTS
        and h == 2
        and channels == bc
        and bc >= _STAGED_MIN_CHANNELS
        and batch * h * bc * state.dtype.itemsize <= _WIDE_HISTORY_BYTES
    )
    halo = (batch, h, 1, bc) if staged else (h, 1, bc)
    state_sem = pltpu.SemaphoreType.DMA((2,)) if staged else pltpu.SemaphoreType.DMA
    xspec = hbm if pipeline else pl.BlockSpec((bt, bc), lambda c, t, *_: (t, c))
    kernel = stream if pipeline else _prefill_kernel
    if staged:
        # JAX 0.11.2 can reuse pl.num_programs across grids with identical tiles.
        kernel = functools.partial(_prefill_kernel, last_tile=grid[1] - 1)
    state, output = pl.pallas_call(
        kernel,
        out_shape=(state_shape, jax.ShapeDtypeStruct(x.shape, x.dtype)),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=3,
            grid=(1, 1) if pipeline else grid,
            in_specs=(xspec, hbm, wspec, bspec),
            out_specs=(hbm, xspec),
            scratch_shapes=(
                pltpu.VMEM(halo, jnp.float32),
                state_sem,
                pltpu.SMEM((1,), jnp.int32),
                *scratch,
            ),
        ),
        input_output_aliases={4: 0},
        interpret=interpret,
        # The inner axis carries history and the request cursor across tiles.
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary")
        ),
        name="lfm2_short_conv_prefill",
    )(
        slots,
        starts.astype(jnp.int32),
        has_prefix.astype(jnp.int32),
        x,
        state,
        weight,
        bias,
    )
    return state, output[:tokens] if padding else output
