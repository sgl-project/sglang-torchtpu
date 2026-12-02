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
count alone, read from SGLANG_TPU_PP_WIRE_TILES on every stage, so the sender's
and the receiver's maps agree. The hand-off's start-up probe checks that they do.

A model opts in with ``pp_wire_tiles = True``. At a row count that has an order,
it hands on its activation already summed with the residual and encoded with
``to_wire_tiles``, as an output of its compiled forward and with no residual;
it receives the wire form as ``hidden_states`` next to a zero residual and
decodes it with ``from_wire_tiles`` inside the forward. Other row counts keep
the plain [rows, width] hidden states and residual.
"""

import functools

import torch

from sglang_tpu.envs import envs as tpu_envs

WIRE_WIDTH = 128
COL = "col"
ROW = "row"
_TILE_ROWS = 8


@functools.cache
def _parse_table(spec: str) -> tuple[dict[int, str], str | None]:
    """``"8192:col,*:row"`` -> ({8192: "col"}, "row"): per-row-count orders and
    the default for other counts ("off" or no ``*`` entry means none)."""
    table: dict[int, str] = {}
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


def wire_tiles_configured() -> bool:
    """Whether SGLANG_TPU_PP_WIRE_TILES names any order."""
    table, default = _parse_table(tpu_envs.SGLANG_TPU_PP_WIRE_TILES.get())
    return default is not None or any(v is not None for v in table.values())


def probe_row_counts(max_rows: int) -> tuple[int, ...]:
    """Row counts up to ``max_rows`` at which every order the table uses occurs:
    each explicit entry, plus one count the ``*`` default governs (the largest
    unlisted one up to 512, else the smallest unlisted one above)."""
    table, default = _parse_table(tpu_envs.SGLANG_TPU_PP_WIRE_TILES.get())
    rows = {r for r in table if r <= max_rows}
    if default is not None:
        step = WIRE_WIDTH if default == COL else _TILE_ROWS
        unlisted = [r for r in range(step, max_rows + 1, step) if r not in table]
        small = [r for r in unlisted if r <= 512]
        if small or unlisted:
            rows.add(small[-1] if small else unlisted[0])
    return tuple(sorted(rows))


def wire_tiles_order(rows: int, width: int) -> str | None:
    """The tile order a [rows, width] activation travels in, or None for the
    plain wire. Counts that do not tile evenly travel plain."""
    table, default = _parse_table(tpu_envs.SGLANG_TPU_PP_WIRE_TILES.get())
    order = table.get(rows, default)
    if order is None or width % WIRE_WIDTH:
        return None
    if order == COL and rows % WIRE_WIDTH:
        return None
    if order == ROW and rows % _TILE_ROWS:
        return None
    return order


def wire_tiles_shape(rows: int, width: int) -> tuple[int, int]:
    return rows * width // WIRE_WIDTH, WIRE_WIDTH


def proxy_wire_shape(rows: int, width: int) -> tuple[int, int] | None:
    """The shape a warmup or profiling proxy of a [rows, width] activation takes
    on a tile-ordered hand-off, or None for the plain [rows, width]. A malformed
    table gives None: the scheduler refuses it on every rank together
    (build_pp_buffered_handoff), so precompilation must not raise on it first."""
    try:
        order = wire_tiles_order(rows, width)
    except ValueError:
        return None
    return None if order is None else wire_tiles_shape(rows, width)


def to_wire_tiles(x: torch.Tensor, order: str) -> torch.Tensor:
    """[rows, width] -> [rows * width / 128, 128], tiles listed in ``order``."""
    rows, width = int(x.shape[0]), int(x.shape[1])
    if order == ROW:
        tiles = x.reshape(
            rows // _TILE_ROWS, _TILE_ROWS, width // WIRE_WIDTH, WIRE_WIDTH
        )
    elif order == COL:
        tiles = x.t().reshape(
            width // _TILE_ROWS, _TILE_ROWS, rows // WIRE_WIDTH, WIRE_WIDTH
        )
    else:
        raise ValueError(f"unknown wire tile order {order!r}")
    return tiles.permute(0, 2, 1, 3).reshape(wire_tiles_shape(rows, width))


def from_wire_tiles(
    w: torch.Tensor, *, rows: int, width: int, order: str
) -> torch.Tensor:
    """The inverse of to_wire_tiles."""
    if order == ROW:
        tiles = w.reshape(
            rows // _TILE_ROWS, width // WIRE_WIDTH, _TILE_ROWS, WIRE_WIDTH
        )
        return tiles.permute(0, 2, 1, 3).reshape(rows, width)
    if order == COL:
        tiles = w.reshape(
            width // _TILE_ROWS, rows // WIRE_WIDTH, _TILE_ROWS, WIRE_WIDTH
        )
        return tiles.permute(0, 2, 1, 3).reshape(width, rows).t()
    raise ValueError(f"unknown wire tile order {order!r}")


def is_wire_tiles(x: torch.Tensor, *, rows: int, width: int) -> bool:
    """Whether ``x`` is a [rows, width] activation in its tile-ordered wire form
    (never, under a malformed table: see proxy_wire_shape)."""
    shape = proxy_wire_shape(rows, width)
    return shape is not None and tuple(x.shape) == shape
