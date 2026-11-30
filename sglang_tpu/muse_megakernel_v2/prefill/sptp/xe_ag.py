# SPDX-License-Identifier: Apache-2.0
"""The expert input's AG in row chunks, each chunk dequantized to bf16 by a Pallas pass as it lands
(SPTP_XE_AG_CHUNKS). XLA dequantized the whole [T, He] after the AG into a transposed layout and a
SparseCore layout conversion: ~40 us / layer, exposed between the AG and the MoE."""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _dequant_chunk_call(rows: int, cols: int, tp: int, n: int, tiled: int, tm: int = 0):
    """chunk(j, gathered [rows / n, cols] e4m3, xs_all [rows, 1], out | None) -> bf16 out with
    gathered chunk j (rank r's rows [j * Ts / n, (j + 1) * Ts / n)) dequantized in place."""
    Ts = rows // tp
    sub = Ts // n
    nk = cols // 128
    # rows per grid step (0: the whole chunk block)
    bm = tm or sub
    if sub % bm or bm % 32:
        raise ValueError(f"xe dequant: {bm}-row steps do not tile {sub} rows")
    nb = sub // bm

    def kernel(x_ref, s_ref, *rest):
        # (aliased out in HBM,) out, (tiled 2: packed scratch)
        o_ref = rest[-2] if tiled == 2 else rest[-1]
        if not tiled:
            o_ref[...] = (x_ref[...].astype(jnp.float32) * s_ref[...]).astype(
                jnp.bfloat16
            )
            return
        # u32 row (r, i) of the tiled output packs bf16 rows 2i (low half) and 2i + 1 of row r
        nh = nk // 2
        ou = o_ref.bitcast(jnp.uint32).reshape(bm * nh, 128)
        sc = s_ref[...]

        def bits(j):
            v = x_ref[:, j * 128 : (j + 1) * 128].astype(jnp.float32) * sc
            v = v.astype(jnp.bfloat16).astype(jnp.float32)
            return pltpu.bitcast(v, jnp.uint32)

        if tiled == 3:
            # packed column blocks [nh, bm, 128] -> [bm, nh, 128] by a major/sublane einshape
            w = jnp.stack(
                [
                    (bits(2 * i + 1) & jnp.uint32(0xFFFF0000)) | (bits(2 * i) >> 16)
                    for i in range(nh)
                ]
            )
            ou[...] = pltpu.einshape("irl->ril", w).reshape(bm * nh, 128)
            return
        if tiled == 1:
            for i in range(nh):
                w = (bits(2 * i + 1) & jnp.uint32(0xFFFF0000)) | (bits(2 * i) >> 16)
                ou[pl.ds(i, bm, stride=nh), :] = w
            return
        # tiled 2: packed column blocks i-major in VMEM, then each output vreg (8 u32 rows of
        # one row r) is one stride-bm load
        w_ref = rest[-1]
        for i in range(nh):
            w_ref[pl.ds(i * bm, bm), :] = (bits(2 * i + 1) & jnp.uint32(0xFFFF0000)) | (
                bits(2 * i) >> 16
            )

        def row(r, carry):
            for h in range(nh // 8):
                ou[pl.ds(pl.multiple_of(r * nh + h * 8, 8), 8), :] = w_ref[
                    pl.ds(h * 8 * bm + r, 8, stride=bm), :
                ]
            return carry

        jax.lax.fori_loop(0, bm, row, 0, unroll=8)

    def chunk(j, x8, s_all, out):
        # gathered chunk block r = rank r's rows [j * sub, (j + 1) * sub): global block r * n + j
        in_specs = [
            pl.BlockSpec((bm, cols), lambda r, i: (r * nb + i, 0)),
            pl.BlockSpec((bm, 1), lambda r, i: ((r * n + j) * nb + i, 0)),
        ]
        args = [x8, s_all]
        aliases = {}
        if out is not None:
            in_specs.append(pl.BlockSpec(memory_space=pl.ANY))
            args.append(out)
            aliases = {2: 0}
        return pl.pallas_call(
            kernel,
            grid=(tp, nb),
            in_specs=in_specs,
            out_specs=(
                pl.BlockSpec((bm, nk, 128), lambda r, i: ((r * n + j) * nb + i, 0, 0))
                if tiled
                else pl.BlockSpec((bm, cols), lambda r, i: ((r * n + j) * nb + i, 0))
            ),
            out_shape=jax.ShapeDtypeStruct(
                (rows, nk, 128) if tiled else (rows, cols), jnp.bfloat16
            ),
            input_output_aliases=aliases,
            scratch_shapes=(
                [pltpu.VMEM((bm * nk // 2, 128), jnp.uint32)] if tiled == 2 else []
            ),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel")
            ),
            name=f"muse_sptp_xe_ag_dequant_t{rows}_n{n}{f'_tl{tiled}' if tiled else ''}"
            + (f"_m{bm}" if tm else ""),
        )(*args)

    return chunk


def xe_dequant_gathered_call(
    rows: int, cols: int, tp: int, n: int, tiled: int, tm: int = 0
):
    """(n gathered chunks [rows / n, cols] e4m3, chunk j = every rank's rows [j * Ts / n, ..),
    xs_all [rows, 1] f32 rank-major) -> bf16 [rows, cols] (tiled: [rows, cols / 128, 128])."""
    Ts = rows // tp
    if Ts % n or (Ts // n) % 32 or cols % 256:
        raise ValueError(f"xe dequant: {Ts} own rows in {n} chunks, {cols} cols")
    chunk = _dequant_chunk_call(rows, cols, tp, n, tiled, tm)

    def call(gathered: list[jax.Array], xs_all: jax.Array) -> jax.Array:
        if len(gathered) != n:
            raise ValueError(
                f"xe dequant takes {n} gathered chunks, got {len(gathered)}"
            )
        out = None
        for j, g in enumerate(gathered):
            out = chunk(j, g, xs_all, out)
        return out

    return call


def xe_pack_call(Ts: int, cols: int):
    """e4m3 [Ts, cols] -> u32 [Ts, cols / 512, 128]: each row's [cols / 128, 128] e4m3 tile
    as 32-bit words, so its gather moves whole rows in the MoE's row-major tiling."""
    nk = cols // 128
    if Ts % 128 or nk % 4:
        raise ValueError(f"xe pack: {Ts} rows, {cols} cols")

    def kernel(x_ref, o_ref):
        # u32 (r, s, lane) = bytes of e4m3 rows 4s .. 4s + 3 of row r's tile (byte i = row 4s + i)
        ws = []
        for sb in range(nk // 4):
            w = None
            for i in range(4):
                j = 4 * sb + i
                b = pltpu.bitcast(x_ref[:, j * 128 : (j + 1) * 128], jnp.uint8).astype(
                    jnp.uint32
                )
                w = b if w is None else w | (b << (8 * i))
            ws.append(w)
        o_ref[...] = pltpu.einshape("srl->rsl", jnp.stack(ws))

    def call(xe8: jax.Array) -> jax.Array:
        return pl.pallas_call(
            kernel,
            grid=(Ts // 128,),
            in_specs=[pl.BlockSpec((128, cols), lambda i: (i, 0))],
            out_specs=pl.BlockSpec((128, nk // 4, 128), lambda i: (i, 0, 0)),
            out_shape=jax.ShapeDtypeStruct((Ts, nk // 4, 128), jnp.uint32),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
            name=f"muse_sptp_xe_pack_t{Ts}",
        )(xe8)

    return call


def xe_unpack_gathered_call(rows: int, cols: int, tp: int, n: int, tm: int):
    """(n gathered chunks, packed u32 [rows / n, cols / 512, 128] or e4m3 [rows / n, cols / 128,
    128] row tiles, chunk j = every rank's rows
    [j * Ts / n, (j + 1) * Ts / n), xs_all [rows] f32 rank-major) -> bf16 [rows, cols / 128, 128]
    rank-major, dequantized row by row (scales from SMEM: a scalar operand per row)."""
    nk = cols // 128
    sub = rows // tp // n
    bm = min(tm, sub)
    if rows % (tp * n) or sub % bm or bm % 8 or nk % 4:
        raise ValueError(
            f"xe unpack: {rows} rows in {n} chunks of {tp}, {bm}-row steps"
        )
    nb = sub // bm

    def kernel(s_ref, x_ref, *rest, j: int):
        o_ref = rest[-1]  # (aliased previous output,) out
        # [bm, nk, 128] e4m3 (packed u32 row tiles are the same bytes)
        x8 = (
            x_ref
            if x_ref.dtype == jnp.float8_e4m3fn
            else x_ref.bitcast(jnp.float8_e4m3fn)
        )
        base = ((pl.program_id(0) * n + j) * nb + pl.program_id(1)) * bm

        def row(r, carry):
            v = x8[r].astype(jnp.float32) * s_ref[base + r]
            o_ref[r] = v.astype(jnp.bfloat16)
            return carry

        jax.lax.fori_loop(0, bm, row, 0, unroll=8)

    def chunk(j: int, g: jax.Array, s_all: jax.Array, out: jax.Array | None):
        # block (r, i) of chunk j: global rows of block (r * n + j) * nb + i
        def blk(r, i, s):
            return ((r * n + j) * nb + i, 0, 0)

        gk = g.shape[1]
        # g: chunk j alone, or every chunk stacked chunk-major (read in place, no slice copy)
        off = j * tp * nb if g.shape[0] == rows else 0
        in_specs = [
            pl.BlockSpec((bm, gk, 128), lambda r, i, s: (off + r * nb + i, 0, 0))
        ]
        args = [s_all, g]
        aliases = {}
        if out is not None:
            in_specs.append(pl.BlockSpec(memory_space=pl.ANY))
            args.append(out)
            aliases = {2: 0}
        return pl.pallas_call(
            functools.partial(kernel, j=j),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(tp, nb),
                in_specs=in_specs,
                out_specs=pl.BlockSpec((bm, nk, 128), blk),
            ),
            out_shape=jax.ShapeDtypeStruct((rows, nk, 128), jnp.bfloat16),
            input_output_aliases=aliases,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel")
            ),
            name=f"muse_sptp_xe_unpack_rows_t{rows}_n{n}_j{j}_m{bm}",
        )(*args)

    def call(gathered: list[jax.Array], xs_all: jax.Array) -> jax.Array:
        if len(gathered) != n:
            raise ValueError(
                f"xe unpack takes {n} gathered chunks, got {len(gathered)}"
            )
        out = None
        for j, g in enumerate(gathered):
            gk = nk if g.dtype == jnp.float8_e4m3fn else nk // 4
            g = g.reshape(-1, gk, 128)
            if g.shape[0] not in (rows // n, rows):
                raise ValueError(f"xe unpack: chunk of {g.shape[0]} rows")
            out = chunk(j, g, xs_all.reshape(rows), out)
        return out

    return call


def xe_ag_dequant_call(
    rows: int, cols: int, tp: int, n: int, axis: str, tiled: int = 0, tm: int = 0
):
    """(xe8 [Ts, cols] e4m3 own rows, xs_all [rows, 1] f32 every row's scale) -> bf16 [rows, cols]
    in the rank-major row order of a tiled AG; n all-gathers of Ts / n rows, dequantized per chunk.

    tiled: bf16 [rows, cols / 128, 128], the fused-RS MoE's lhs layout (one row = 32 sublane
    rows). Its [rows, cols] input reshape is otherwise a SparseCore layout conversion (~22 us)."""
    Ts = rows // tp
    sub = Ts // n
    nk = cols // 128
    if Ts % n or sub % 32 or cols % 256:
        raise ValueError(f"xe AG: {Ts} own rows in {n} chunks, {cols} cols")

    chunk = _dequant_chunk_call(rows, cols, tp, n, tiled, tm)

    def kernel3d(x_ref, s_ref, o_ref):
        o_ref[...] = (x_ref[...].astype(jnp.float32) * s_ref[...][:, :, None]).astype(
            jnp.bfloat16
        )

    def call3d(xe8, xs_all):
        # tiled 4: own rows to [Ts, nk, 128] before the AG (1/tp of the relayout), then an
        # elementwise dequant of the gathered tiles
        g = jax.lax.all_gather(xe8.reshape(Ts, nk, 128), axis, axis=0, tiled=True)
        tm = 256
        return pl.pallas_call(
            kernel3d,
            grid=(rows // tm,),
            in_specs=[
                pl.BlockSpec((tm, nk, 128), lambda i: (i, 0, 0)),
                pl.BlockSpec((tm, 1), lambda i: (i, 0)),
            ],
            out_specs=pl.BlockSpec((tm, nk, 128), lambda i: (i, 0, 0)),
            out_shape=jax.ShapeDtypeStruct((rows, nk, 128), jnp.bfloat16),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
            name=f"muse_sptp_xe_dequant3d_t{rows}",
        )(g, xs_all)

    def pack_kernel(x_ref, o_ref):
        # u32 (r, s, lane) = bytes of e4m3 rows 4s .. 4s + 3 of row r's [nk, 128] tile (byte i =
        # row 4s + i): the tile's own bytes, typed 32-bit
        ws = []
        for sb in range(nk // 4):
            w = None
            for i in range(4):
                j = 4 * sb + i
                b = pltpu.bitcast(x_ref[:, j * 128 : (j + 1) * 128], jnp.uint8).astype(
                    jnp.uint32
                )
                w = b if w is None else w | (b << (8 * i))
            ws.append(w)
        o_ref[...] = pltpu.einshape("srl->rsl", jnp.stack(ws))

    def unpack_kernel(x_ref, s_ref, o_ref):
        x8 = x_ref.bitcast(jnp.float8_e4m3fn)  # [tm, nk, 128]
        o_ref[...] = (x8[...].astype(jnp.float32) * s_ref[...][:, :, None]).astype(
            jnp.bfloat16
        )

    def call_u32(xe8, xs_all):
        # tiled 5: tiled 4 with the gathered tiles typed u32 [rows, nk / 4, 128] (an e4m3
        # [*, nk, 128] AG measured ~23 us slower than XLA's e4m3 [T, He] one)
        pk = pl.pallas_call(
            pack_kernel,
            grid=(Ts // 128,),
            in_specs=[pl.BlockSpec((128, cols), lambda i: (i, 0))],
            out_specs=pl.BlockSpec((128, nk // 4, 128), lambda i: (i, 0, 0)),
            out_shape=jax.ShapeDtypeStruct((Ts, nk // 4, 128), jnp.uint32),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
            name=f"muse_sptp_xe_pack_t{Ts}",
        )(xe8)
        g = jax.lax.all_gather(pk, axis, axis=0, tiled=True)
        tm = 256
        return pl.pallas_call(
            unpack_kernel,
            grid=(rows // tm,),
            in_specs=[
                pl.BlockSpec((tm, nk // 4, 128), lambda i: (i, 0, 0)),
                pl.BlockSpec((tm, 1), lambda i: (i, 0)),
            ],
            out_specs=pl.BlockSpec((tm, nk, 128), lambda i: (i, 0, 0)),
            out_shape=jax.ShapeDtypeStruct((rows, nk, 128), jnp.bfloat16),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
            name=f"muse_sptp_xe_unpack_t{rows}",
        )(g, xs_all)

    def call_u32_rows(xe8, xs_all):
        # tiled 6 / 7: tiled 5's packed u32 rows gathered as a 2D [*, 128] array (6) or 3D (7),
        # dequantized row by row with SMEM scales
        pk = xe_pack_call(Ts, cols)(xe8)
        if tiled == 6:
            g = jax.lax.all_gather(
                pk.reshape(Ts * nk // 4, 128), axis, axis=0, tiled=True
            ).reshape(rows, nk // 4, 128)
        else:
            g = jax.lax.all_gather(pk, axis, axis=0, tiled=True)
        return xe_unpack_gathered_call(rows, cols, tp, 1, tm or 256)([g], xs_all)

    def call(xe8, xs_all):
        if tiled in (6, 7):
            return call_u32_rows(xe8, xs_all)
        if tiled == 5:
            return call_u32(xe8, xs_all)
        if tiled == 4:
            return call3d(xe8, xs_all)
        out = None
        for j in range(n):
            g = jax.lax.all_gather(
                xe8[j * sub : (j + 1) * sub], axis, axis=0, tiled=True
            )
            out = chunk(j, g, xs_all, out)
        return out

    return call
