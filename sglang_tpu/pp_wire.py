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

The table is ``[compiler=<12 hex>;]<rows>:<order>,...[,*:<order>]``. The
optional ``compiler`` field is the libtpu fingerprint (``libtpu_fingerprint``)
of the compiler whose layouts the table was derived from
(``python -m sglang_tpu.tools.derive_pp_wire_tiles``). A process whose libtpu
has another fingerprint, or cannot be read, turns the wire off: another compiler
may pick other layouts. The scheduler's all-gather then checks that every rank
turned it off (build_pp_buffered_handoff). A table without the field is taken
as written.

A model opts in with ``pp_wire_tiles = True``. At a row count that has an order,
it hands on its activation already summed with the residual and encoded with
``to_wire_tiles``, as an output of its compiled forward and with no residual;
it receives the wire form as ``hidden_states`` next to a zero residual and
decodes it with ``from_wire_tiles`` inside the forward. Other row counts keep
the plain [rows, width] hidden states and residual.
"""

import functools
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import torch

from sglang_tpu.envs import envs as tpu_envs

if TYPE_CHECKING:
    from sglang_tpu.compilation.direct_compile import LoweredTrace

WIRE_WIDTH = 128
COL = "col"
ROW = "row"
_TILE_ROWS = 8
# Hex digits of the libtpu SHA-256 a table's compiler field carries.
FINGERPRINT_HEX = 12
_COMPILER = "compiler"
_FINGERPRINT = re.compile(f"[0-9a-f]{{{FINGERPRINT_HEX}}}")
# Read in 16 MiB pieces; libtpu is a few hundred MiB.
_HASH_CHUNK_BYTES = 16 << 20


@functools.cache
def _parse_table(
    spec: str,
) -> tuple[dict[str, str], dict[int, str | None], str | None]:
    """``"compiler=0123456789ab;8192:col,*:row"`` -> ({"compiler":
    "0123456789ab"}, {8192: "col"}, "row"): the tag fields, the per-row-count
    orders and the default for other counts ("off" or no ``*`` entry means none)."""
    *head, body = spec.split(";")
    fields: dict[str, str] = {}
    for field in head:
        key, sep, value = (part.strip() for part in field.partition("="))
        if not sep or key != _COMPILER:
            raise ValueError(
                f"SGLANG_TPU_PP_WIRE_TILES field {field!r}: the only field is "
                f"'compiler=<{FINGERPRINT_HEX} hex digits>;', before the entries"
            )
        if key in fields:
            raise ValueError(f"SGLANG_TPU_PP_WIRE_TILES repeats the field {key!r}")
        if not _FINGERPRINT.fullmatch(value):
            raise ValueError(
                f"SGLANG_TPU_PP_WIRE_TILES field {field!r}: expected "
                f"{FINGERPRINT_HEX} lowercase hex digits"
            )
        fields[key] = value
    table: dict[int, str | None] = {}
    default: str | None = None
    seen: set[int | str] = set()
    for entry in filter(None, (part.strip() for part in body.split(","))):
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
    return fields, table, default


def libtpu_library_path() -> str | None:
    """The libtpu shared object this process loads: TPU_LIBRARY_PATH when set,
    else the installed libtpu package's; None when there is neither."""
    return os.environ.get("TPU_LIBRARY_PATH") or _package_library_path()


@functools.cache
def _package_library_path() -> str | None:
    # find_spec does not import the package, whose import sets TPU_LIBRARY_PATH.
    spec = importlib.util.find_spec("libtpu")
    if spec is None or not spec.submodule_search_locations:
        return None
    return os.path.join(list(spec.submodule_search_locations)[0], "libtpu.so")


def libtpu_fingerprint(path: str) -> str:
    """The first FINGERPRINT_HEX hex digits of the SHA-256 of the file at
    ``path``, hashed once per (path, size, mtime); OSError if it can't be read."""
    stat = os.stat(path)
    return _file_fingerprint(path, stat.st_size, stat.st_mtime_ns)


@functools.cache
def _file_fingerprint(path: str, size: int, mtime_ns: int) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()[:FINGERPRINT_HEX]


def _compiler_off_reason(tag: str, library: str | None) -> str | None:
    """Why a table derived for compiler ``tag`` is off in this process, or None
    when this process loads that compiler."""
    advice = (
        "the tile-ordered wire is off. Re-derive the table for this libtpu "
        "(python -m sglang_tpu.tools.derive_pp_wire_tiles)"
    )
    if library is None:
        return (
            f"SGLANG_TPU_PP_WIRE_TILES was derived for compiler {tag}, but this "
            f"process finds no libtpu (TPU_LIBRARY_PATH unset, no libtpu "
            f"package): {advice}"
        )
    try:
        own = libtpu_fingerprint(library)
    except OSError as exc:
        return (
            f"SGLANG_TPU_PP_WIRE_TILES was derived for compiler {tag}, but this "
            f"process cannot read its libtpu {library} ({exc}): {advice}"
        )
    if own == tag:
        return None
    return (
        f"SGLANG_TPU_PP_WIRE_TILES was derived for compiler {tag}, but this "
        f"process loads compiler {own} ({library}): {advice}"
    )


class _WireTable(NamedTuple):
    """The table in force in this process."""

    entries: dict[int, str | None]
    default: str | None
    # Why a well-formed table is off here (its compiler field does not match).
    off_reason: str | None


@functools.cache
def _effective_table(spec: str, library: str | None) -> _WireTable:
    # Cached for the process: compiled forwards bake in the order, so the
    # decision must not change after the first trace.
    fields, entries, default = _parse_table(spec)
    tag = fields.get(_COMPILER)
    off_reason = None if tag is None else _compiler_off_reason(tag, library)
    if off_reason is not None:
        return _WireTable({}, None, off_reason)
    return _WireTable(entries, default, None)


def _wire_table() -> _WireTable:
    return _effective_table(
        tpu_envs.SGLANG_TPU_PP_WIRE_TILES.get(), libtpu_library_path()
    )


def wire_tiles_configured() -> bool:
    """Whether SGLANG_TPU_PP_WIRE_TILES names any order, whatever its compiler."""
    _, table, default = _parse_table(tpu_envs.SGLANG_TPU_PP_WIRE_TILES.get())
    return default is not None or any(v is not None for v in table.values())


def wire_tiles_off_reason() -> str | None:
    """Why the configured table is off in this process (its compiler field names
    another libtpu, or this process's libtpu can't be read), or None."""
    return _wire_table().off_reason


def probe_row_counts(max_rows: int) -> tuple[int, ...]:
    """Row counts up to ``max_rows`` that cross the wire once in each order the
    table uses: the smallest and the largest explicit entry of each order, plus
    one count the ``*`` default governs (the largest unlisted one up to 512,
    else the smallest unlisted one above). At most five, however long the table:
    the all-gather already proved every rank holds the same table, so the probe
    only needs each map to deliver exact data over the real transport."""
    table, default, _ = _wire_table()
    rows: set[int] = set()
    for order in (COL, ROW):
        listed = [r for r, o in table.items() if o == order and r <= max_rows]
        if listed:
            rows.update((min(listed), max(listed)))
    if default is not None:
        step = WIRE_WIDTH if default == COL else _TILE_ROWS
        unlisted = [r for r in range(step, max_rows + 1, step) if r not in table]
        small = [r for r in unlisted if r <= 512]
        if small or unlisted:
            rows.add(small[-1] if small else unlisted[0])
    return tuple(sorted(rows))


def tiles_fit(order: str, rows: int, width: int) -> bool:
    """Whether a [rows, width] activation tiles evenly in ``order``: col tiles
    hold 128 tokens, row tiles 8, and both 128 columns."""
    if width % WIRE_WIDTH:
        return False
    return rows % (WIRE_WIDTH if order == COL else _TILE_ROWS) == 0


def wire_tiles_order(rows: int, width: int) -> str | None:
    """The tile order a [rows, width] activation travels in, or None for the
    plain wire. Counts that do not tile evenly travel plain."""
    table, default, _ = _wire_table()
    order = table.get(rows, default)
    if order is None or not tiles_fit(order, rows, width):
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


def capture_dir() -> str | None:
    """SGLANG_TPU_PP_WIRE_TILES_CAPTURE: the directory stage forwards write their
    StableHLO modules to for derive_pp_wire_tiles, or None. Refused while the
    table names an order: the capture must see the forwards' own layouts."""
    directory = tpu_envs.SGLANG_TPU_PP_WIRE_TILES_CAPTURE.get()
    if not directory:
        return None
    if wire_tiles_configured():
        raise ValueError(
            "SGLANG_TPU_PP_WIRE_TILES_CAPTURE needs SGLANG_TPU_PP_WIRE_TILES off: "
            "a tile-ordered wire changes the layouts the capture reads"
        )
    return directory


def _activation_index(
    index_by_path: dict[str, int],
    tensors: tuple[torch.Tensor, ...],
    *,
    width: int,
    dtype: torch.dtype,
) -> int | None:
    """The position of the pipeline activation, a [rows, width] tensor of the
    transfer dtype at a ``hidden_states`` key, among ``tensors``; None if absent."""
    found = [
        index
        for path, index in index_by_path.items()
        if path.endswith("['hidden_states']")
        and tensors[index].dim() == 2
        and int(tensors[index].shape[1]) == width
        and tensors[index].dtype == dtype
    ]
    if len(found) > 1:
        raise ValueError(f"several pipeline activations at {sorted(index_by_path)}")
    return found[0] if found else None


def _write_atomic(path: Path, text: str) -> None:
    # Ranks of one stage may write the same file at once.
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


class WireCapture:
    """Writes the StableHLO module of each forward that takes or hands on the
    pipeline activation, with a JSON sidecar, as
    ``<dir>/stage<k>/rows<r>-<digest>.mlir`` and ``.json``. Several forwards can
    share a row count (batch-size buckets, decode), so the module's content
    digest tells them apart and ranks of one stage that trace the same module
    write the same file. Forwards without the activation are skipped."""

    def __init__(
        self,
        directory: str,
        *,
        stage: int,
        pp_size: int,
        tp_size: int,
        layers: tuple[int, int],
        width: int,
        dtype: torch.dtype,
    ) -> None:
        self.stage_dir = Path(directory) / f"stage{stage}"
        self.width = width
        self.dtype = dtype
        self.sidecar = {
            "stage": stage,
            "pp_size": pp_size,
            "tp_size": tp_size,
            "layers": list(layers),
            "width": width,
            "dtype": str(dtype).removeprefix("torch."),
        }

    def __call__(self, trace: "LoweredTrace") -> None:
        hidden_input = _activation_index(
            trace.input_index, trace.graph_inputs, width=self.width, dtype=self.dtype
        )
        hidden_output = _activation_index(
            trace.output_index,
            trace.result_tensors,
            width=self.width,
            dtype=self.dtype,
        )
        rows = {
            int(tensors[index].shape[0])
            for tensors, index in (
                (trace.graph_inputs, hidden_input),
                (trace.result_tensors, hidden_output),
            )
            if index is not None
        }
        if not rows:
            return
        if len(rows) > 1:
            raise ValueError(f"a stage forward takes and hands on rows {sorted(rows)}")
        (count,) = rows
        text = trace.stablehlo_text()
        digest = hashlib.sha256(text.encode()).hexdigest()
        stem = f"rows{count}-{digest[:FINGERPRINT_HEX]}"
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        # The module first: the tool reads a module once its sidecar exists.
        _write_atomic(self.stage_dir / f"{stem}.mlir", text)
        sidecar = {
            **self.sidecar,
            "rows": count,
            "hidden_input": hidden_input,
            "hidden_output": hidden_output,
            "module_sha256": digest,
        }
        _write_atomic(self.stage_dir / f"{stem}.json", json.dumps(sidecar, indent=1))
