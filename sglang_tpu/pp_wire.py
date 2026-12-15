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
optional ``compiler`` field is the tag (``compiler_tag``) of the compiler whose
layouts the table was derived from
(``python -m sglang_tpu.tools.derive_pp_wire_tiles``): a hash of the libtpu's
bytes, the chip kind, the torch_tpu release and LIBTPU_INIT_ARGS, XLA_FLAGS
and TORCH_TPU_INTERNAL_XLA_OPTIONS. A process whose libtpu, chip, release or
flags give another tag, or that cannot read its libtpu or resolve its chip or
release, turns the wire off: another compiler, chip or torch_tpu, or the same
ones with other flags, may pick other layouts. The scheduler's all-gather then
checks that every rank turned it off (build_pp_buffered_handoff). A table
without the field is taken as written.

A model opts in with ``pp_wire_tiles = True``. At a row count that has an order,
it hands on its activation already summed with the residual and encoded with
``to_wire_tiles``, as an output of its compiled forward and with no residual;
it receives the wire form as ``hidden_states`` next to a zero residual and
decodes it with ``from_wire_tiles`` inside the forward. Other row counts keep
the plain [rows, width] hidden states and residual.
"""

import enum
import functools
import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import os
import re
import tempfile
import types
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

from sglang.srt.arg_groups.arg_utils import is_record, record_fields
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.runtime_context import get_parallel
from sglang_tpu.envs import envs as tpu_envs

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang_tpu.compilation.direct_compile import LoweredTrace

WIRE_WIDTH = 128
COL = "col"
ROW = "row"
TILE_ROWS = 8
# Hex digits of a table's compiler field (compiler_tag) and of a libtpu
# fingerprint.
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


def libtpu_digest(path: str) -> str:
    """The SHA-256 of the file at ``path``, hashed once per (path, size,
    mtime); OSError if it can't be read."""
    stat = os.stat(path)
    return _file_digest(path, stat.st_size, stat.st_mtime_ns)


def libtpu_fingerprint(path: str) -> str:
    """The first FINGERPRINT_HEX hex digits of ``libtpu_digest``."""
    return libtpu_digest(path)[:FINGERPRINT_HEX]


@functools.cache
def _file_digest(path: str, size: int, mtime_ns: int) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_flags(
    env: Mapping[str, str | None], *, names: tuple[str, ...] | None = None
) -> dict[str, str]:
    """``names`` (COMPILER_TAG_ENV_VARS by default) as ``env`` sets them, in
    that order; unset and empty are the same flag value ("")."""
    if names is None:
        names = COMPILER_TAG_ENV_VARS
    return {name: env.get(name) or "" for name in names}


def compiler_tag(
    libtpu_sha256: str, env: Mapping[str, str | None], *, chip: str, torch_tpu: str
) -> str:
    """A table's ``compiler`` field: the first FINGERPRINT_HEX hex digits of the
    SHA-256 of the libtpu's SHA-256, the chip kind, the torch_tpu release and
    the COMPILER_TAG_ENV_VARS values in ``env`` (empty when unset),
    JSON-encoded in that order. Serving computes it from its own process
    (``process_libtpu``), derive_pp_wire_tiles from the capture's sidecar."""
    encoded = json.dumps(
        [
            libtpu_sha256,
            chip,
            torch_tpu,
            [list(item) for item in normalized_flags(env).items()],
        ]
    )
    return hashlib.sha256(encoded.encode()).hexdigest()[:FINGERPRINT_HEX]


class ProcessLibtpu(NamedTuple):
    """The libtpu this process loads, resolved once (``process_libtpu``)."""

    path: str | None
    # libtpu_fingerprint: the library alone.
    fingerprint: str | None
    # compiler_tag: the library, chip kind, torch_tpu release and flags.
    tag: str | None
    # Why the tag is unknown: no library, it can't be read, or no chip kind
    # or torch_tpu release.
    error: str | None


@functools.cache
def process_libtpu_path() -> str | None:
    """The libtpu this process loads, resolved on first call and kept for the
    process. TPU workers call it right after importing torch_tpu, so the path
    is the one the runtime settled on; every later reader sees it even if
    TPU_LIBRARY_PATH changes."""
    return libtpu_library_path()


@functools.cache
def process_chip() -> str | None:
    """This host's TPU device kind as jax spells it (``serving_chip_kind``),
    resolved once; None when torch_tpu reports none. The compiler tag and the
    capture's sidecar both read it here."""
    try:
        kind = serving_chip_kind()
    except (ImportError, RuntimeError):
        return None
    # get_torch_tpu_device_kind's answer when the device has no properties.
    return None if kind == "TPU" else kind


@functools.cache
def process_torch_tpu() -> str | None:
    """The installed torch_tpu release, resolved once; None without one. The
    compiler tag and the capture's sidecar both read it here."""
    return _distribution_version("torch_tpu")


@functools.cache
def process_libtpu() -> ProcessLibtpu:
    """This process's libtpu (``process_libtpu_path``), its fingerprint and
    its compiler tag (with ``process_chip``, ``process_torch_tpu`` and
    ``compiler_flag_snapshot``), resolved on first use and kept, so every
    reader (the forwards' trace, the hand-off, the compile-cache key, the
    capture) sees the same compiler."""
    path = process_libtpu_path()
    if path is None:
        return ProcessLibtpu(
            None, None, None, "no libtpu (TPU_LIBRARY_PATH unset, no libtpu package)"
        )
    try:
        digest = libtpu_digest(path)
    except OSError as exc:
        return ProcessLibtpu(path, None, None, f"cannot read its libtpu {path} ({exc})")
    fingerprint = digest[:FINGERPRINT_HEX]
    chip, torch_tpu = process_chip(), process_torch_tpu()
    if chip is None:
        return ProcessLibtpu(path, fingerprint, None, "no TPU chip kind from torch_tpu")
    if torch_tpu is None:
        return ProcessLibtpu(path, fingerprint, None, "no installed torch_tpu release")
    tag = compiler_tag(digest, compiler_flag_snapshot(), chip=chip, torch_tpu=torch_tpu)
    return ProcessLibtpu(path, fingerprint, tag, None)


def snapshot_compiler_inputs(*, import_jax: bool) -> None:
    """Fix this process's libtpu (``process_libtpu_path``) and compiler flags
    (``compiler_flag_snapshot``), once torch_tpu is imported and before the
    compile-cache key. With ``import_jax`` (a worker that imports JAX anyway,
    before TorchTPU creates its PJRT client), JAX is imported first: its Cloud
    TPU init can append a flag to LIBTPU_INIT_ARGS, which that client then
    reads, so the snapshot must follow it. A worker whose PJRT client already
    exists, or that imports JAX only lazily, snapshots without it."""
    if import_jax:
        _import_jax()
    process_libtpu_path()
    compiler_flag_snapshot()


def _import_jax() -> None:
    import jax  # noqa: F401


@functools.cache
def compiler_flag_snapshot() -> Mapping[str, str | None]:
    """COMPILER_TAG_ENV_VARS as this process first reads them (None when
    unset), kept for the process, read-only. TPU workers take it right after
    importing torch_tpu, after the environment setup that writes these flags
    and before the compile-cache key; the key, the compiler tag and the
    capture's sidecar all use this one snapshot, so a later edit (a late
    import appending a flag to LIBTPU_INIT_ARGS) cannot split them."""
    return types.MappingProxyType(
        {name: os.environ.get(name) for name in COMPILER_TAG_ENV_VARS}
    )


def _compiler_off_reason(tag: str) -> str | None:
    """Why a table derived for compiler ``tag`` is off in this process, or None
    when this process loads that compiler."""
    flags = ", ".join(COMPILER_TAG_ENV_VARS)
    advice = (
        "the tile-ordered wire is off. Re-derive the table for this libtpu, "
        "chip, torch_tpu and these flags (python -m "
        "sglang_tpu.tools.derive_pp_wire_tiles)"
    )
    libtpu = process_libtpu()
    if libtpu.tag == tag:
        return None
    if libtpu.tag is None:
        return (
            f"SGLANG_TPU_PP_WIRE_TILES was derived for compiler {tag}, but this "
            f"process finds {libtpu.error}: {advice}"
        )
    return (
        f"SGLANG_TPU_PP_WIRE_TILES was derived for compiler {tag}, but this "
        f"process's compiler is {libtpu.tag} (libtpu {libtpu.fingerprint} at "
        f"{libtpu.path}, chip {process_chip()}, torch_tpu {process_torch_tpu()}, "
        f"with {flags} as set here): the library, chip, torch_tpu release or "
        f"those flags differ from the derivation's; {advice}"
    )


class _WireTable(NamedTuple):
    """The table in force in this process."""

    entries: dict[int, str | None]
    default: str | None
    # Why a well-formed table is off here (its compiler field does not match).
    off_reason: str | None


@functools.cache
def _effective_table(spec: str) -> _WireTable:
    # Cached for the process, like process_libtpu: compiled forwards bake in
    # the order, so the decision must not change after the first trace.
    fields, entries, default = _parse_table(spec)
    tag = fields.get(_COMPILER)
    off_reason = None if tag is None else _compiler_off_reason(tag)
    if off_reason is not None:
        return _WireTable({}, None, off_reason)
    return _WireTable(entries, default, None)


def _wire_table() -> _WireTable:
    return _effective_table(tpu_envs.SGLANG_TPU_PP_WIRE_TILES.get())


def wire_tiles_cache_key() -> str:
    """The table compiled forwards bake in, for compile-cache keys: the one in
    force after the compiler check. The raw table string is not enough, since a
    table with a compiler field compiles tiled or plain by this process's
    compiler tag (libtpu, chip, torch_tpu release and flags)."""
    try:
        table = _wire_table()
    except ValueError:
        # Refused at start-up; warmup traces the plain wire meanwhile.
        return "malformed"
    return repr((sorted(table.entries.items()), table.default))


def wire_tiles_configured() -> bool:
    """Whether SGLANG_TPU_PP_WIRE_TILES names any order, whatever its compiler."""
    _, table, default = _parse_table(tpu_envs.SGLANG_TPU_PP_WIRE_TILES.get())
    return default is not None or any(v is not None for v in table.values())


def wire_tiles_off_reason() -> str | None:
    """Why the configured table is off in this process (its compiler field names
    another libtpu, or this process's libtpu can't be read), or None."""
    return _wire_table().off_reason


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
    table, default, _ = _wire_table()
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


def tiles_fit(order: str, rows: int, width: int) -> bool:
    """Whether a [rows, width] activation tiles evenly in ``order``: col tiles
    hold 128 tokens, row tiles 8, and both 128 columns."""
    return width % WIRE_WIDTH == 0 and _rows_fit(order, rows)


# Opted-in models call this inside their compiled forward. Dynamo ignores
# functools.cache and would trace into the compiler check, which reads the
# libtpu file; it calls this on the host instead and keeps the answer, which
# is fixed per process (``_effective_table``) and keys the compile cache
# (``wire_tiles_cache_key``). The direct tracer runs it as Python anyway.
@torch.compiler.assume_constant_result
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
    (never, under a malformed table: see proxy_wire_shape)."""
    shape = proxy_wire_shape(rows, width)
    return shape is not None and tuple(x.shape) == shape


def capture_table_conflict() -> str | None:
    """Why this process cannot capture although SGLANG_TPU_PP_WIRE_TILES_CAPTURE
    is set: the table names an order (the capture must see the forwards' own
    layouts) or cannot be parsed; else None."""
    if not tpu_envs.SGLANG_TPU_PP_WIRE_TILES_CAPTURE.get():
        return None
    try:
        configured = wire_tiles_configured()
    except ValueError as exc:
        return f"SGLANG_TPU_PP_WIRE_TILES_CAPTURE needs SGLANG_TPU_PP_WIRE_TILES off: {exc}"
    if configured:
        return (
            "SGLANG_TPU_PP_WIRE_TILES_CAPTURE needs SGLANG_TPU_PP_WIRE_TILES off: "
            "a tile-ordered wire changes the layouts the capture reads"
        )
    return None


def capture_dir() -> str | None:
    """SGLANG_TPU_PP_WIRE_TILES_CAPTURE: the directory stage forwards write their
    StableHLO modules to for derive_pp_wire_tiles, or None. None as well while
    the table conflicts (``capture_table_conflict``): the table may be set on
    some hosts only, so the conflict is not raised here, where peers would go
    on to the hand-off build and wait; the build raises it on every rank
    (``capture_launch_state``)."""
    directory = tpu_envs.SGLANG_TPU_PP_WIRE_TILES_CAPTURE.get()
    if not directory or capture_table_conflict() is not None:
        return None
    return directory


def model_hands_on_wire_tiles(model: Any) -> bool:
    """Whether ``model`` hands on and takes the tile-ordered wire in its forward.
    ``pp_wire_tiles`` is a class attribute only opted-in models declare; there is
    no common model base class to carry its False default."""
    return bool(getattr(model, "pp_wire_tiles", False))


# Flags libtpu reads when it compiles; derive_pp_wire_tiles must compile with
# the values the capture ran with.
COMPILER_FLAG_ENV_VARS = ("LIBTPU_INIT_ARGS", "XLA_FLAGS")


def _paths_at(
    index_by_path: dict[str, int],
    tensors: tuple[torch.Tensor, ...],
    *,
    key: str,
    width: int,
) -> list[int]:
    """Positions among ``tensors`` of the [rows, width] tensors at ``key``."""
    return sorted(
        index
        for path, index in index_by_path.items()
        if path.endswith(f"[{key!r}]")
        and tensors[index].dim() == 2
        and int(tensors[index].shape[1]) == width
    )


def _activation_index(
    index_by_path: dict[str, int], tensors: tuple[torch.Tensor, ...], *, width: int
) -> int | None:
    """The position of the pipeline activation, the [rows, width] tensor at a
    ``hidden_states`` key, among ``tensors``; None if absent."""
    found = _paths_at(index_by_path, tensors, key="hidden_states", width=width)
    if len(found) > 1:
        raise ValueError(f"several pipeline activations at {sorted(index_by_path)}")
    return found[0] if found else None


# The launch record each stage writes once every rank's writer is known.
LAUNCH_RECORD = "launch.json"


@functools.cache
def capture_writer() -> str:
    """This process's random capture writer id, recorded in each sidecar it
    writes; one launch's ids are gathered at the stage hand-off build."""
    return uuid.uuid4().hex[:FINGERPRINT_HEX]


def _directory_writers(directory: Path) -> frozenset[str]:
    """The writer ids of the sidecars in the capture ``directory`` (every
    stage); "" for one without an id. This launch's writers are told apart at
    the hand-off build (``record_capture_launch``). Raises ValueError for a
    sidecar that cannot be read or is not a JSON object."""
    writers = set()
    for path in sorted(directory.glob("stage*/rows*.json")):
        try:
            sidecar = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            raise ValueError(f"cannot read {path} ({exc})") from exc
        if not isinstance(sidecar, dict):
            raise ValueError(f"{path} is not a JSON object")
        writers.add(str(sidecar.get("writer") or ""))
    return frozenset(writers)


# The first error this process's capture met while writing (WireCapture),
# reported at the hand-off build so every rank fails together.
_capture_errors: list[str] = []


def capture_launch_state() -> tuple[str, list[str], str | None] | None:
    """What this rank adds to the hand-off build's all-gather: its writer id,
    the writers of the sidecars in the capture directory and why its capture
    failed (the table conflicts, a write failed or the directory cannot be
    scanned), or None when it does not capture. Never raises: a rank that
    raised here would leave its peers waiting in the gather."""
    if not capture_active():
        return None
    conflict = capture_table_conflict()
    if conflict is not None:
        return capture_writer(), [], conflict
    errors = _capture_errors[:1]
    writers: list[str] = []
    try:
        writers = sorted(
            _directory_writers(Path(tpu_envs.SGLANG_TPU_PP_WIRE_TILES_CAPTURE.get()))
        )
    except Exception as exc:
        errors.append(f"cannot scan the capture directory: {exc}")
    return capture_writer(), writers, "; ".join(errors) or None


def record_capture_launch(
    states: Sequence[tuple[str, list[str], str | None] | None],
) -> str | None:
    """After the hand-off build's all-gather of ``capture_launch_state``:
    raise, on every rank alike, when any rank found captured modules no
    writer of this launch wrote (an earlier launch's, or another server's);
    else write this stage's launch record, which derive_pp_wire_tiles
    requires, so modules of different launches cannot make one table. Why
    this rank could not write the record, or None: the caller gathers it, so
    no rank goes on to the hand-off probe alone."""
    captured = [state for state in states if state is not None]
    if not captured:
        return None
    errors = [error for _, _, error in captured if error]
    if errors:
        raise RuntimeError(
            f"SGLANG_TPU_PP_WIRE_TILES_CAPTURE: the capture failed ({'; '.join(errors)})"
        )
    writers = [writer for writer, _, _ in captured]
    foreign = sorted({w for _, seen, _ in captured for w in seen} - set(writers))
    if foreign:
        raise RuntimeError(
            "SGLANG_TPU_PP_WIRE_TILES_CAPTURE: the capture directory already "
            f"holds modules from another launch or server (writers {foreign}); "
            "capture each launch into a fresh directory"
        )
    directory = capture_dir() if capture_active() else None
    if directory is None:
        return None
    stage_dir = Path(directory) / f"stage{get_parallel().pp_rank}"
    record = {"launch": writers[0], "writers": sorted(set(writers))}
    try:
        stage_dir.mkdir(parents=True, exist_ok=True)
        _write_atomic(stage_dir / LAUNCH_RECORD, json.dumps(record))
    except OSError as exc:
        return f"cannot write {stage_dir / LAUNCH_RECORD} ({exc})"
    return None


def passthrough_results(
    graph_inputs: Sequence[torch.Tensor],
    result_tensors: Sequence[torch.Tensor],
    *,
    donated_inputs: Sequence[int],
    rng_output: torch.Tensor | None,
) -> tuple[int, ...]:
    """The results that are an argument itself, not donated: torch_tpu pins
    such a result to that argument's layout, which the replay does not
    reproduce. The RNG state output is left out: it is not on the
    activation's path."""
    argument_index = {id(tensor): i for i, tensor in enumerate(graph_inputs)}
    return tuple(
        i
        for i, tensor in enumerate(result_tensors)
        if tensor is not rng_output
        and argument_index.get(id(tensor), -1) not in (-1, *donated_inputs)
    )


def _write_atomic(path: Path, text: str) -> None:
    # Ranks of one stage, on one host or several sharing the directory, may
    # write the same file at once: each writes its own unique temporary file.
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as tmp:
        tmp.write(text)
    # NamedTemporaryFile creates the file 0600; the capture is read by the
    # derive tool, maybe as another user.
    os.chmod(tmp.name, 0o644)
    os.replace(tmp.name, path)


# Server arguments that name this host or launch (addresses, ports, ranks, local
# paths, seeds, logging, metrics, secrets): hosts and reruns of one server
# differ in them while their traced forwards do not, so the capture's config
# digest leaves them out. Every other server argument joins it.
_LAUNCH_ARGS = frozenset(
    {
        "host",
        "port",
        "nccl_port",
        "grpc_port",
        "gated_launch_port",
        "dist_init_addr",
        "dist_timeout",
        "nnodes",
        "node_rank",
        "random_seed",
        "served_model_name",
        "model_path",
        "tokenizer_path",
        "download_dir",
        "fastapi_root_path",
        "file_storage_path",
        "api_key",
        "admin_api_key",
        "ssl_keyfile",
        "ssl_certfile",
        "ssl_keyfile_password",
        "watermark_key",
        "watermark_key_b",
        "tpu_worker_hostnames",
        "torch_tpu_slicebuilder_addresses",
        "skip_server_warmup",
        "stat_loggers",
    }
)
# Name parts that mark more of them (log_level, export_metrics_to_file_dir,
# otlp_traces_endpoint, disaggregation_bootstrap_port, ...), and the names
# that match a part without being one (mamba_max_states_per_path is a count).
_LAUNCH_ARG_PARTS = re.compile(
    r"(^|_)(log|logs|logging|metrics|traces|port|ports|endpoint|endpoints|url"
    r"|urls|ip|addr|address|addresses|socket|dir|path|paths|file|seed)(_|$)"
)
_NOT_LAUNCH_ARGS = frozenset({"mamba_max_states_per_path"})
# Model config keys that name where this host loaded the model from, not what
# it is: hosts of one server may load it from different local paths.
_HOST_CONFIG_KEYS = frozenset({"_name_or_path", "name_or_path", "_commit_hash"})
# Compile options torch_tpu hands XLA; derive_pp_wire_tiles cannot replay them.
XLA_OPTIONS_ENV_VAR = "TORCH_TPU_INTERNAL_XLA_OPTIONS"
# What changes the layouts a libtpu picks without changing its bytes; the
# compiler tag covers these next to the library.
COMPILER_TAG_ENV_VARS = (*COMPILER_FLAG_ENV_VARS, XLA_OPTIONS_ENV_VAR)


def _without_host_keys(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: _without_host_keys(item)
            for key, item in value.items()
            if key not in _HOST_CONFIG_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_without_host_keys(item) for item in value]
    return value


def _plain_setting(value: Any) -> Any:
    """``value`` as JSON the same on every host: enums by value, records
    (msgspec structs, dataclasses) field by field, containers item by item, any
    other object by its type name (its repr may carry an address)."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, enum.Enum):
        return _plain_setting(value.value)
    if not isinstance(value, type) and is_record(value):
        return {
            field.name: _plain_setting(getattr(value, field.name, None))
            for field in record_fields(type(value))
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [_plain_setting(item) for item in value]
        return sorted(items, key=repr) if isinstance(value, (set, frozenset)) else items
    if isinstance(value, dict):
        return {str(key): _plain_setting(item) for key, item in value.items()}
    return type(value).__qualname__


def _field_names(value: Any) -> list[str]:
    """A record's field names, else an object's attributes."""
    names = [field.name for field in record_fields(type(value))]
    return names or list(vars(value))


def _is_launch_arg(name: str) -> bool:
    if name.startswith("_") or name in _LAUNCH_ARGS:
        return True
    return name not in _NOT_LAUNCH_ARGS and bool(_LAUNCH_ARG_PARTS.search(name))


def _lora_adapter_names(lora_paths: Any) -> list[str]:
    """The LoRA adapters' names (not their local paths): a resolved LoRA
    reference, a {name: path} mapping, or a "name=path" / bare path string."""
    if not lora_paths:
        return []
    if isinstance(lora_paths, dict):
        return sorted(str(name) for name in lora_paths)
    names = []
    for entry in lora_paths:
        if isinstance(entry, str):
            name = entry.split("=", 1)[0] if "=" in entry else Path(entry).name
        elif isinstance(entry, dict):
            name = entry.get("lora_name") or Path(str(entry.get("lora_path"))).name
        else:
            name = (
                getattr(entry, "lora_name", None)
                or Path(str(getattr(entry, "lora_path", ""))).name
            )
        names.append(str(name))
    return sorted(names)


def serving_settings(server_args: Any) -> dict[str, Any]:
    """Every server argument that can change a traced stage forward, as
    resolution decided it (``resolution_result``: the declared override, not
    the operator's raw "auto" or None): all of them but the host- and
    launch-specific ones (``_LAUNCH_ARGS``, names with a ``_LAUNCH_ARG_PARTS``
    part unless ``_NOT_LAUNCH_ARGS`` names them) and private bookkeeping.
    LoRA adapters join by name: their paths are local, but they turn LoRA on."""
    settings = {
        name: _plain_setting(resolution_result(server_args, name))
        for name in sorted(_field_names(server_args))
        if not _is_launch_arg(name)
    }
    settings["lora_adapters"] = _lora_adapter_names(
        resolution_result(server_args, "lora_paths")
    )
    return settings


def spec_aux_settings(config: Any) -> dict[str, Any] | None:
    """What sizes the stage hand-off's speculative aux slots
    (pp_wave.num_relayed_aux_slots): every field of the runner's aux
    hidden-state config, with the draft model's config in place of its loaded
    object. The draft's local path is a launch argument; this is what it
    holds."""
    if config is None:
        return None
    settings = {
        name: _plain_setting(getattr(config, name, None))
        for name in sorted(_field_names(config))
        if name != "draft_model_config" and not name.startswith("_")
    }
    hf_config = getattr(getattr(config, "draft_model_config", None), "hf_config", None)
    settings["draft_model"] = (
        hf_config.to_dict() if hasattr(hf_config, "to_dict") else None
    )
    return settings


def _distribution_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def layer_partition(num_layers: int, pp_size: int) -> dict[str, Any]:
    """Every stage's [start, end) layers as get_pp_indices computes them for
    ``num_layers``, and the SGLANG_PP_LAYER_PARTITION it reads (a model that
    partitions another layer count still differs by it)."""
    from sglang.srt.distributed.utils import get_pp_indices

    try:
        stages: Any = [
            list(get_pp_indices(num_layers, rank, pp_size)) for rank in range(pp_size)
        ]
    except ValueError as exc:
        stages = f"invalid: {exc}"
    return {"env": os.environ.get("SGLANG_PP_LAYER_PARTITION"), "stages": stages}


def torch_tpu_num_partitions() -> int:
    """The partition count torch_tpu compiles each forward for: its default
    device assignment uses the WORLD_SIZE it starts with (1 when unset)."""
    return int(os.environ.get("WORLD_SIZE") or 1)


def handoff_mode() -> str:
    """The stage hand-off this process builds (pp_scheduler):
    "buffered" with SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF, else "lockstep",
    which refuses a wire table."""
    if tpu_envs.SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF.get():
        return "buffered"
    return "lockstep"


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


def capture_config_digest(config: dict[str, Any]) -> str:
    """A digest of what fixes a stage forward (model config, PP and TP sizes,
    widths, dtypes, server arguments (``serving_settings``) and compile
    buckets), the same on every rank of one server; derive_pp_wire_tiles
    refuses a capture that mixes digests, so stages a rerun with other
    settings wrote are not read together. Host-specific model config keys
    (the local model path) are left out."""
    encoded = json.dumps(_without_host_keys(config), sort_keys=True, default=str)
    return hashlib.sha256(encoded.encode()).hexdigest()[:FINGERPRINT_HEX]


def capture_active(*, is_draft: bool = False) -> bool:
    """Whether this worker writes a pipeline wire capture:
    SGLANG_TPU_PP_WIRE_TILES_CAPTURE is set, the server has more than one
    pipeline stage, and the worker is not a draft model's."""
    if is_draft or not tpu_envs.SGLANG_TPU_PP_WIRE_TILES_CAPTURE.get():
        return False
    return get_parallel().pp_size > 1


def serving_chip_kind() -> str:
    """This host's TPU device kind as jax spells it, which
    derive_pp_wire_tiles compares with its ``--topology`` chips. Read
    without filling the device-kind cache Pallas kernels use: the compiler
    tag resolves during platform start-up, and a fallback there must not
    stick for every kernel."""
    from sglang_tpu.pallas_export import read_pallas_tpu_device_kind

    return read_pallas_tpu_device_kind()


class WireCapture:
    """Writes the StableHLO module of each forward that takes or hands on the
    pipeline activation, with a JSON sidecar, as
    ``<dir>/stage<k>/rows<r>-<digest>.mlir`` and ``.json``. Several forwards can
    share a row count (batch-size buckets, decode), and one module can be bound
    with other argument layouts, so the digest covers the module text and its
    compile interface; ranks of one stage that trace the same module with the
    same interface write the same file. Forwards without the activation are
    skipped. Each launch needs a fresh directory: the hand-off build refuses
    to start when any rank found modules of another launch there
    (``record_capture_launch``), and each sidecar names its writer, which the
    stage's launch record must list. Data-parallel replicas are separate
    launches: capture with one, or give each its own directory.

    The sidecar carries what derive_pp_wire_tiles needs to compile the module
    as serving does (argument layouts, donated arguments, the libtpu
    fingerprint and compiler flags) or to tell that it cannot (serving's XLA
    options, the chip kind), to read it (the activation's argument and result
    index, the stream arguments, the width and dtype), the config digest and
    layer range that tie it to one server's stage partition, and whether the
    model opts in."""

    def __init__(
        self,
        directory: str,
        *,
        config_digest: str,
        stage: int,
        pp_size: int,
        tp_size: int,
        layers: tuple[int, int],
        width: int,
        model_opts_in: bool,
    ) -> None:
        self.stage_dir = Path(directory) / f"stage{stage}"
        self.width = width
        self.sidecar = {
            "config_digest": config_digest,
            "stage": stage,
            "pp_size": pp_size,
            "tp_size": tp_size,
            "layers": list(layers),
            "width": width,
            "pp_wire_tiles": model_opts_in,
            "libtpu": process_libtpu().fingerprint,
            # The snapshot the compiler tag and the cache key use.
            "compiler_flags": {
                name: compiler_flag_snapshot()[name] for name in COMPILER_FLAG_ENV_VARS
            },
            "xla_options": compiler_flag_snapshot()[XLA_OPTIONS_ENV_VAR] or "",
            # The chip and torch_tpu release the compiler tag covers; the
            # tool replays that release's compile options for that chip.
            "chip": process_chip(),
            "handoff": handoff_mode(),
            "torch_tpu": process_torch_tpu(),
            "num_partitions": torch_tpu_num_partitions(),
            "writer": capture_writer(),
        }

    def __call__(self, trace: "LoweredTrace") -> None:
        # A failure is kept, not raised: this rank still reaches the hand-off
        # build, where every rank raises together (record_capture_launch)
        # rather than its peers waiting there on it.
        if _capture_errors:
            return
        try:
            self._write(trace)
        except Exception as exc:
            _capture_errors.append(
                f"stage {self.sidecar['stage']}: {type(exc).__name__}: {exc}"
            )
            logger.error("SGLANG_TPU_PP_WIRE_TILES_CAPTURE: %s", _capture_errors[0])

    def _write(self, trace: "LoweredTrace") -> None:
        hidden_input = _activation_index(
            trace.input_index, trace.graph_inputs, width=self.width
        )
        hidden_output = _activation_index(
            trace.output_index, trace.result_tensors, width=self.width
        )
        residuals = _paths_at(
            trace.output_index, trace.result_tensors, key="residual", width=self.width
        )
        if len(residuals) > 1:
            raise ValueError(f"several residual outputs at {residuals}")
        found = [
            tensors[index]
            for tensors, index in (
                (trace.graph_inputs, hidden_input),
                (trace.result_tensors, hidden_output),
            )
            if index is not None
        ]
        if not found:
            return
        shapes = {(int(t.shape[0]), t.dtype) for t in found}
        if len(shapes) > 1:
            raise ValueError(f"a stage forward takes and hands on {sorted(shapes)}")
        ((count, dtype),) = shapes
        text = trace.stablehlo_text()
        argument_layouts = [list(layout) for layout in trace.argument_layouts]
        donated_inputs = list(trace.donated_inputs)
        module_sha256 = hashlib.sha256(text.encode()).hexdigest()
        name_digest = hashlib.sha256(
            json.dumps([module_sha256, argument_layouts, donated_inputs]).encode()
        ).hexdigest()
        stem = f"rows{count}-{name_digest[:FINGERPRINT_HEX]}"
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        # The module first: the tool reads a module once its sidecar exists.
        _write_atomic(self.stage_dir / f"{stem}.mlir", text)
        sidecar = {
            **self.sidecar,
            "rows": count,
            "dtype": str(dtype).removeprefix("torch."),
            "hidden_input": hidden_input,
            "hidden_output": hidden_output,
            # The residual handed on next to it (summed into the wire form
            # when the table is on).
            "residual_output": residuals[0] if residuals else None,
            # The received hidden state and residual.
            "stream_inputs": sorted(
                index
                for key in ("hidden_states", "residual")
                for index in _paths_at(
                    trace.input_index, trace.graph_inputs, key=key, width=self.width
                )
            ),
            "argument_layouts": argument_layouts,
            "donated_inputs": donated_inputs,
            "passthrough_results": list(trace.passthrough_results),
            "module_sha256": module_sha256,
        }
        _write_atomic(self.stage_dir / f"{stem}.json", json.dumps(sidecar, indent=1))
