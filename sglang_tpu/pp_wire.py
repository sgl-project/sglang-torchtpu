"""Tile-ordered pipeline wire for the buffered hand-off's activation tensor.

The buffered hand-off moves each tensor as a byte copy into a buffer the receive
lays out row-major, so it travels as [rows * width / 128, 128]
(``PPBufferedHandoff._wire_shape``). A plain reshape into that shape is a
physical relayout under the TPU's (8, 128) tiling, run eagerly on both sides.

A tile-ordered wire instead lists the activation's (8, 128) tiles in the order
the forward's own layout stores them, so inside a compiled forward the wire
conversion on either side lowers to a bitcast. The order must match the layout
XLA picks for the activation at that token bucket: ``col`` for a token-minor
{0,1} activation, ``row`` for a row-major {1,0} one. A mismatched order still
delivers exact data (both maps are permutations) but costs a relayout. The
bitcast holds for 32-bit activations, whose TPU tiles are (8, 128); 16-bit ones
pack 16 rows per tile, so the 8-row order costs a relayout there.

The order is a protocol between stages: it is a function of the padded row
count alone, read from SGLANG_TPU_PP_WIRE_TILES (``<rows>:<order>,...[,*:<order>]``)
on every stage, so the sender's and the receiver's maps agree. The scheduler's
all-gather checks that every rank holds the same table, and the hand-off's
start-up probe checks that the maps deliver exact data.

A model opts in with ``pp_wire_tiles = True``. At a row count that has an order,
it hands on its activation already summed with the residual and encoded with
``to_wire_tiles``, as an output of its compiled forward and with no residual;
it receives the wire form as ``hidden_states`` next to a zero residual and
decodes it with ``from_wire_tiles`` inside the forward. Other row counts keep
the plain [rows, width] hidden states and residual.
"""

import functools
from typing import Any

import torch

from sglang_tpu.envs import envs as tpu_envs

WIRE_WIDTH = 128
COL = "col"
ROW = "row"
TILE_ROWS = 8


@functools.cache
def _parse_table(spec: str) -> tuple[dict[int, str | None], str | None]:
    """``"8192:col,*:row"`` -> ({8192: "col"}, "row"): the per-row-count orders
    and the default for other counts ("off" or no ``*`` entry means none)."""
    table: dict[int, str | None] = {}
    default: str | None = None
    seen: set[int | str] = set()
    for entry in filter(None, (part.strip() for part in spec.split(","))):
        key, sep, order = entry.partition(":")
        key, order = key.strip(), order.strip()
        rows: int | str = int(key) if key.isdigit() else key
        if (
            not sep
            or order not in (COL, ROW, "off")
            or not (rows == "*" or (isinstance(rows, int) and rows > 0))
            or rows in seen
        ):
            raise ValueError(
                f"SGLANG_TPU_PP_WIRE_TILES entry {entry!r}: expected one "
                "'<rows>:col|row|off' per positive row count and at most one "
                "'*:col|row|off'"
            )
        seen.add(rows)
        value = None if order == "off" else order
        if rows == "*":
            default = value
        else:
            table[rows] = value
    return table, default


def _wire_table() -> tuple[dict[int, str | None], str | None]:
    return _parse_table(tpu_envs.SGLANG_TPU_PP_WIRE_TILES.get())


def wire_tiles_configured() -> bool:
    """Whether SGLANG_TPU_PP_WIRE_TILES names any order."""
    table, default = _wire_table()
    return default is not None or any(v is not None for v in table.values())


def _near_512(counts: list[int]) -> list[int]:
    """The largest of ``counts`` up to 512, else the smallest above; [] if none."""
    small = [r for r in counts if r <= 512]
    if small:
        return [max(small)]
    return [min(counts)] if counts else []


def probe_row_counts(max_rows: int) -> tuple[int, ...]:
    """Row counts up to ``max_rows`` that cross the wire once in each form the
    table uses: the smallest and the largest explicit entry of each order, one
    count the ``*`` default's order governs, and one count that travels plain
    (an "off" entry or one that does not tile, else an unlisted count no order
    governs). At most six, however long the table: the all-gather already
    proved every rank holds the same table, so the probe only needs each map,
    and the plain wire, to deliver exact data over the real transport."""
    table, default = _wire_table()
    rows: set[int] = set()
    for order in (COL, ROW):
        # Counts that do not tile travel plain (wire_tiles_order).
        listed = [
            r
            for r, o in table.items()
            if o == order and r <= max_rows and _rows_fit(order, r)
        ]
        if listed:
            rows.update((min(listed), max(listed)))
    unlisted = [r for r in range(TILE_ROWS, max_rows + 1, TILE_ROWS) if r not in table]
    if default is not None:
        rows.update(_near_512([r for r in unlisted if _rows_fit(default, r)]))
    plain = sorted(
        r
        for r, o in table.items()
        if r <= max_rows and (o is None or not _rows_fit(o, r))
    )
    ungoverned = [r for r in unlisted if default is None or not _rows_fit(default, r)]
    if plain:
        rows.add(plain[0])
    elif ungoverned:
        rows.update(_near_512(ungoverned))
    else:
        # The default tiles every unlisted multiple of 8 (``*:row``): counts
        # that are not one still travel plain.
        rows.update(
            next(
                (
                    (r,)
                    for r in range(1, max_rows + 1)
                    if r not in table and not _rows_fit(default, r)
                ),
                (),
            )
        )
    return tuple(sorted(rows))


def _rows_fit(order: str, rows: int) -> bool:
    # A col tile holds 128 tokens, a row tile 8.
    return rows % (WIRE_WIDTH if order == COL else TILE_ROWS) == 0


# Opted-in models call this inside their compiled forward. Dynamo ignores
# functools.cache and would trace into the table parsing; it calls this on the
# host instead and keeps the answer, which is fixed per process by the env
# value (part of the compile-cache key). The direct tracer runs it as Python.
@torch.compiler.assume_constant_result
def wire_tiles_order(rows: int, width: int) -> str | None:
    """The tile order a [rows, width] activation travels in, or None for the
    plain wire. Only the buffered hand-off carries a tile-ordered wire, and only
    for a width wire_width_refusal accepts; counts that do not tile evenly travel
    plain. Without the hand-off, at a refused width or under a malformed table
    it gives None: the scheduler refuses a set table on every rank together
    (build_pp_buffered_handoff), so warmup and precompilation must trace the
    plain wire and not raise first."""
    if (
        not tpu_envs.SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF.get()
        or wire_width_refusal(width) is not None
    ):
        return None
    try:
        table, default = _wire_table()
    except ValueError:
        return None
    order = table.get(rows, default)
    if order is None or not _rows_fit(order, rows):
        return None
    return order


def wire_tiles_shape(rows: int, width: int) -> tuple[int, int]:
    return rows * width // WIRE_WIDTH, WIRE_WIDTH


def proxy_wire_shape(rows: int, width: int) -> tuple[int, int] | None:
    """The shape a warmup or profiling proxy of a [rows, width] activation takes
    on a tile-ordered hand-off, or None for the plain [rows, width]."""
    order = wire_tiles_order(rows, width)
    return None if order is None else wire_tiles_shape(rows, width)


def to_wire_tiles(x: torch.Tensor, order: str) -> torch.Tensor:
    """[rows, width] -> [rows * width / 128, 128], tiles listed in ``order``."""
    rows, width = int(x.shape[0]), int(x.shape[1])
    if order == ROW:
        tiles = x.reshape(rows // TILE_ROWS, TILE_ROWS, width // WIRE_WIDTH, WIRE_WIDTH)
    elif order == COL:
        tiles = x.t().reshape(
            width // TILE_ROWS, TILE_ROWS, rows // WIRE_WIDTH, WIRE_WIDTH
        )
    else:
        raise ValueError(f"unknown wire tile order {order!r}")
    return tiles.permute(0, 2, 1, 3).reshape(wire_tiles_shape(rows, width))


def from_wire_tiles(
    w: torch.Tensor, *, rows: int, width: int, order: str
) -> torch.Tensor:
    """The inverse of to_wire_tiles."""
    if order == ROW:
        tiles = w.reshape(rows // TILE_ROWS, width // WIRE_WIDTH, TILE_ROWS, WIRE_WIDTH)
        return tiles.permute(0, 2, 1, 3).reshape(rows, width)
    if order == COL:
        tiles = w.reshape(width // TILE_ROWS, rows // WIRE_WIDTH, TILE_ROWS, WIRE_WIDTH)
        return tiles.permute(0, 2, 1, 3).reshape(width, rows).t()
    raise ValueError(f"unknown wire tile order {order!r}")


def is_wire_tiles(x: torch.Tensor, *, rows: int, width: int) -> bool:
    """Whether ``x`` is a [rows, width] activation in its tile-ordered wire form
    (never, under a malformed table: see wire_tiles_order)."""
    shape = proxy_wire_shape(rows, width)
    return shape is not None and tuple(x.shape) == shape


def model_hands_on_wire_tiles(model: Any) -> bool:
    """Whether ``model`` hands on and takes the tile-ordered wire in its forward.
    ``pp_wire_tiles`` is a class attribute only opted-in models declare; there is
    no common model base class to carry its False default."""
    return bool(getattr(model, "pp_wire_tiles", False))


def wire_width_refusal(hidden: int) -> str | None:
    """Why the tile-ordered wire cannot carry a ``hidden``-wide activation, or
    None: it needs a multiple of WIRE_WIDTH above WIRE_WIDTH (at WIRE_WIDTH the
    plain wire is already tile-ordered)."""
    if hidden % WIRE_WIDTH or hidden == WIRE_WIDTH:
        return (
            f"the tile-ordered wire needs a hidden size that is a multiple of "
            f"{WIRE_WIDTH} above it, got {hidden}"
        )
    return None
