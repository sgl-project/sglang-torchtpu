# SPDX-License-Identifier: Apache-2.0
"""Combine per-rank TPU ``.xplane.pb`` captures into a single XSpace file.

Supports both SGLang's per-rank sibling directories
(``<prefix>-<id>[-<STAGE>]-TP-<r>[-DP-<d>][-PP-<p>][-EP-<e>]/plugins/profile/<ts>/``)
and shared ``<phase>/plugins/profile/<ts>/`` directories. Device planes are
renumbered globally, ``/host:CPU`` planes receive distinct names, ``process_id``
stats, and line tags, and duplicate ``/host:metadata`` planes collapse into one
(unioning distinct HLO ``event_metadata`` entries across pipeline stages).

Usage::

    python -m sglang_tpu.tools.merge_xplane /tmp/tpu_profile
    python -m sglang_tpu.tools.merge_xplane /tmp/tpu_profile --dry-run
    python -m sglang_tpu.tools.merge_xplane rank0_dir rank1_dir -o /tmp/out.xplane.pb

Limitations:
    - **No cross-host timestamp rebasing:** Plane timestamps are kept verbatim
      rather than shifted using ``profile_start_time``, so multi-host captures
      with clock skew or staggered starts may appear offset.
    - **Sequential device numbering:** ``/device:TPU:*`` planes are renumbered
      densely (``0, 1, ...``) in sorted rank order rather than by physical chip
      coordinates; when a rank is missing, ``/host:CPU [r]`` and
      ``Task Environment [rank r]`` keep surviving rank IDs while
      ``/device:TPU:*`` stays contiguous.
    - **60 s sibling-directory window:** SGLang per-rank directories are grouped
      when capture timestamps fall within 60 s; if host start skew exceeds that
      window, pass explicit trace paths with ``-o``.
"""

from __future__ import annotations

import argparse
import itertools
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime

from google.protobuf.message import DecodeError

from sglang_tpu.tools import xplane_pb2

# `<prefix>:<id>` optionally followed by a trailing segment (e.g. ` SparseCore 0`).
_PREFIX_ID_RE = re.compile(r"^(\S+):(\d+)(\s+.*)?$")
_RANK_PREFIX_RE = re.compile(r"^rank(\d+)_")
_RANK_FILE_TP_RE = re.compile(r"-TP-(\d+)\.xplane\.pb$")
# Matches SchedulerProfilerManager._rank_parts(): `<stem>-TP-<tp>[-DP-...][-PP-...][-EP-...]`.
_SGLANG_RANK_DIR_RE = re.compile(
    r"^(?P<stem>.+)-TP-(?P<tp>\d+)"
    r"(?:-DP-(?P<dp>\d+))?"
    r"(?:-PP-(?P<pp>\d+))?"
    r"(?:-EP-(?P<ep>\d+))?$"
)

_TRACE_SUFFIX = ".xplane.pb"
_SESSION_TIMESTAMP_FMT = "%Y_%m_%d_%H_%M_%S"
_SESSION_TIMESTAMP_WINDOW_S = 60.0  # max start-time skew across sibling rank dirs

# XSpace repeated field numbers from xplane.proto (all length-delimited, wire type 2).
_XSPACE_PLANES_FIELD = 1
_XSPACE_ERRORS_FIELD = 2
_XSPACE_WARNINGS_FIELD = 3
_XSPACE_HOSTNAMES_FIELD = 4
_WIRE_TYPE_LENGTH_DELIMITED = 2

_METADATA_PLANE = "/host:metadata"
_HOST_CPU_PLANE = "/host:CPU"

# Parallelism coordinate tuple: (dp, pp, ep, tp), with None for inactive axes.
RankCoords = tuple[int | None, int | None, int | None, int]


def _norm(path: str) -> str:
    return os.path.normpath(os.path.abspath(path))


def _format_rank_tag(coords: RankCoords) -> str:
    dp, pp, ep, tp = coords
    return "-".join(
        f"{axis}-{val}"
        for axis, val in (("TP", tp), ("DP", dp), ("PP", pp), ("EP", ep))
        if val is not None
    )


@dataclass(frozen=True)
class Capture:
    """One worker's trace file and its assigned slot/tag within a session."""

    path: str
    rank: int | None
    slot: int  # unique per capture; drives `/host:CPU [slot]` and `process_id`
    tag: str | None = None
    coords: RankCoords | None = None

    @property
    def label(self) -> str:
        if self.tag is not None:
            return self.tag
        return f"rank {self.rank}" if self.rank is not None else f"file {self.slot}"


@dataclass(frozen=True)
class Session:
    """One capture session: every rank's trace from a single profile window."""

    label: str
    timestamp: str
    directory: str
    captures: tuple[Capture, ...]
    output_dir_override: str | None = None

    @property
    def output_name(self) -> str:
        stem = f"{self.label}_{self.timestamp}" if self.timestamp else self.label
        return f"{stem}{_TRACE_SUFFIX}"

    @property
    def default_output_dir(self) -> str:
        """Default destination above `plugins/` so XProf ignores merged outputs."""
        if self.output_dir_override is not None:
            return self.output_dir_override
        return _phase_dir(self.directory) or os.path.join(self.directory, "merged")

    @property
    def missing_ranks(self) -> list[int]:
        """Single-axis ranks absent from `0..max_rank`."""
        if any(c.tag is not None for c in self.captures):
            return []
        ranks = sorted(c.rank for c in self.captures if c.rank is not None)
        return [r for r in range(ranks[-1]) if r not in set(ranks)] if ranks else []

    @property
    def missing_tags(self) -> list[str]:
        """Multi-axis tags absent from the active `(DP, PP, EP, TP)` grid."""
        coords = [c.coords for c in self.captures if c.coords is not None]
        if not coords or len(coords) != len(self.captures):
            return []
        mask = tuple(v is not None for v in coords[0])
        if any(tuple(v is not None for v in c) != mask for c in coords):
            return []
        ranges = [
            range(max(c[i] for c in coords if c[i] is not None) + 1)
            if mask[i]
            else (None,)
            for i in range(4)
        ]
        seen = set(coords)
        return [
            _format_rank_tag(coord)
            for coord in itertools.product(*ranges)
            if coord not in seen
        ]


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        chunk, value = value & 0x7F, value >> 7
        out.append(chunk | 0x80 if value else chunk)
        if not value:
            return bytes(out)


def _delimited(field_number: int, payload: bytes) -> bytes:
    """Encode one length-delimited protobuf field for streaming XSpace writes."""
    tag = _varint((field_number << 3) | _WIRE_TYPE_LENGTH_DELIMITED)
    return tag + _varint(len(payload)) + payload


def _rank_of_filename(path: str) -> int | None:
    base = os.path.basename(path)
    match = _RANK_PREFIX_RE.match(base) or _RANK_FILE_TP_RE.search(base)
    return int(match.group(1)) if match else None


@dataclass(frozen=True)
class _RankEntry:
    sort_key: tuple[int, int, int, int]
    rank: int | None
    tag: str | None
    coords: RankCoords | None
    path: str
    timestamp: str = ""


@dataclass(frozen=True)
class _ParsedRankDir:
    parent_dir: str
    stem: str
    sort_key: tuple[int, int, int, int]
    single_axis_rank: int | None
    multi_axis_tag: str | None
    coords: RankCoords | None

    def to_entry(self, path: str, timestamp: str = "") -> _RankEntry:
        return _RankEntry(
            sort_key=self.sort_key,
            rank=self.single_axis_rank,
            tag=self.multi_axis_tag,
            coords=self.coords,
            path=path,
            timestamp=timestamp,
        )


def _parse_sglang_rank_dir(phase_dir: str) -> _ParsedRankDir | None:
    match = _SGLANG_RANK_DIR_RE.match(os.path.basename(phase_dir))
    if not match:
        return None
    tp = int(match.group("tp"))
    dp = int(match.group("dp")) if match.group("dp") is not None else None
    pp = int(match.group("pp")) if match.group("pp") is not None else None
    ep = int(match.group("ep")) if match.group("ep") is not None else None
    coords: RankCoords = (dp, pp, ep, tp)
    sort_key = tuple(-1 if v is None else v for v in coords)
    multi = dp is not None or pp is not None or ep is not None
    return _ParsedRankDir(
        parent_dir=os.path.dirname(phase_dir),
        stem=match.group("stem"),
        sort_key=sort_key,
        single_axis_rank=None if multi else tp,
        multi_axis_tag=_format_rank_tag(coords) if multi else None,
        coords=coords if multi else None,
    )


def _phase_dir(session_dir: str) -> str | None:
    """Return `<phase>` for `<phase>/plugins/profile/<ts>/`, else None."""
    profile_dir = os.path.dirname(session_dir)
    plugins_dir = os.path.dirname(profile_dir)
    if (
        os.path.basename(profile_dir) == "profile"
        and os.path.basename(plugins_dir) == "plugins"
    ):
        return os.path.dirname(plugins_dir)
    return None


def _parse_timestamp(ts: str) -> datetime | None:
    try:
        return datetime.strptime(ts, _SESSION_TIMESTAMP_FMT)
    except ValueError:
        return None


def _build_captures(entries: list[_RankEntry]) -> tuple[Capture, ...]:
    """Sort entries numerically and assign collision-free slots."""
    ordered = sorted(
        entries,
        key=lambda e: (
            e.rank is None and e.tag is None,
            e.sort_key,
            os.path.basename(e.path),
            e.path,
        ),
    )
    single_axis = all(e.tag is None for e in ordered)
    reserved = {e.rank for e in ordered if single_axis and e.rank is not None}
    used_slots: set[int] = set()
    used_tags: set[str] = set()
    next_free = 0
    captures: list[Capture] = []

    for entry in ordered:
        if single_axis and entry.rank is not None and entry.rank not in used_slots:
            used_slots.add(entry.rank)
            captures.append(Capture(path=entry.path, rank=entry.rank, slot=entry.rank))
            continue

        while next_free in reserved or next_free in used_slots:
            next_free += 1
        slot = next_free
        used_slots.add(slot)

        if entry.tag is not None:
            tag = f"{entry.tag} ({slot})" if entry.tag in used_tags else entry.tag
            used_tags.add(tag)
            captures.append(
                Capture(
                    path=entry.path, rank=None, slot=slot, tag=tag, coords=entry.coords
                )
            )
        else:
            # Drop duplicate single-axis rank so `file <slot>` stays distinct.
            captures.append(Capture(path=entry.path, rank=None, slot=slot))
    return tuple(captures)


def _make_session(directory: str, paths: list[str]) -> Session:
    entries: list[_RankEntry] = []
    for path in paths:
        file_rank = _rank_of_filename(path)
        if file_rank is not None:
            entries.append(
                _RankEntry((-1, -1, -1, file_rank), file_rank, None, None, path)
            )
            continue
        phase_dir = _phase_dir(os.path.dirname(path))
        parsed = _parse_sglang_rank_dir(phase_dir) if phase_dir else None
        if parsed is not None:
            entries.append(parsed.to_entry(path))
        else:
            entries.append(_RankEntry((1, 1, 1, 0), None, None, None, path))

    directory = _norm(directory)
    phase_dir = _phase_dir(directory)
    base = os.path.basename(directory)
    label, timestamp = (
        (os.path.basename(phase_dir) or base, base) if phase_dir else (base, "")
    )
    return Session(label, timestamp, directory, _build_captures(entries))


def _cluster_sglang_entries(entries: list[_RankEntry]) -> list[list[_RankEntry]]:
    """Cluster sibling rank captures by timestamp window (max 1 per rank key)."""
    timed: list[tuple[datetime, _RankEntry]] = []
    untimed: dict[str, list[_RankEntry]] = {}
    for entry in entries:
        dt = _parse_timestamp(entry.timestamp)
        if dt is not None:
            timed.append((dt, entry))
        else:
            untimed.setdefault(entry.timestamp, []).append(entry)

    active: list[tuple[datetime, set[tuple[int, int, int, int]], list[_RankEntry]]] = []
    for dt, entry in sorted(timed, key=lambda p: (p[0], p[1].sort_key, p[1].path)):
        candidates = [
            (abs((dt - anchor).total_seconds()), seen, group)
            for anchor, seen, group in active
            if entry.sort_key not in seen
            and abs((dt - anchor).total_seconds()) <= _SESSION_TIMESTAMP_WINDOW_S
        ]
        if candidates:
            _, seen, group = min(candidates, key=lambda c: c[0])
            seen.add(entry.sort_key)
            group.append(entry)
        else:
            active.append((dt, {entry.sort_key}, [entry]))

    return [g for _, _, g in active] + [g for _, g in sorted(untimed.items())]


def _make_sglang_ranked_session(
    parent_dir: str, stem: str, entries: list[_RankEntry]
) -> Session:
    captures = _build_captures(entries)
    timestamps = sorted(e.timestamp for e in entries if e.timestamp)
    return Session(
        label=stem,
        timestamp=timestamps[0] if timestamps else "",
        directory=os.path.dirname(captures[0].path),
        captures=captures,
        output_dir_override=_norm(parent_dir),
    )


def _make_explicit_session(paths: list[str]) -> Session:
    """Build a session from explicit files, anchoring sibling SGLang dirs at their parent."""
    parsed_entries: list[_RankEntry] = []
    shared_key: tuple[str, str] | None = None
    for path in paths:
        session_dir = os.path.dirname(path)
        phase_dir = _phase_dir(session_dir)
        parsed = _parse_sglang_rank_dir(phase_dir) if phase_dir else None
        key = (parsed.parent_dir, parsed.stem) if parsed else None
        if parsed is None or (shared_key is not None and key != shared_key):
            return _make_session(os.path.dirname(paths[0]), paths)
        shared_key = key
        parsed_entries.append(parsed.to_entry(path, os.path.basename(session_dir)))
    assert shared_key is not None
    return _make_sglang_ranked_session(shared_key[0], shared_key[1], parsed_entries)


def _is_within(path: str, ancestor: str) -> bool:
    path, ancestor = _norm(path), _norm(ancestor)
    return path == ancestor or path.startswith(ancestor + os.sep)


def discover_sessions(
    paths: list[str],
    *,
    skip: tuple[str, ...] = (),
    skip_exact_dirs: tuple[str, ...] = (),
) -> list[Session]:
    """Group trace files under `paths` into SGLang per-rank and shared sessions.

    `skip` excludes entire subtrees or file paths; `skip_exact_dirs` ignores
    files directly inside those directories without pruning subdirectories.
    """
    norm_exact = {_norm(d) for d in skip_exact_dirs}
    by_dir: dict[str, set[str]] = {}
    explicit: list[str] = []
    seen_explicit: set[str] = set()

    for path in paths:
        if os.path.isfile(path):
            norm_path = _norm(path)
            if norm_path not in seen_explicit and not any(
                _is_within(norm_path, s) for s in skip
            ):
                seen_explicit.add(norm_path)
                explicit.append(norm_path)
        elif os.path.isdir(path):
            for root, _, filenames in os.walk(path):
                norm_root = _norm(root)
                if norm_root in norm_exact or any(
                    _is_within(norm_root, s) for s in skip
                ):
                    continue
                found = [
                    _norm(os.path.join(norm_root, f))
                    for f in filenames
                    if f.endswith(_TRACE_SUFFIX)
                    and not any(_is_within(os.path.join(norm_root, f), s) for s in skip)
                ]
                if found:
                    by_dir.setdefault(norm_root, set()).update(found)
        else:
            raise FileNotFoundError(path)

    sglang_by_stem: dict[tuple[str, str], list[_RankEntry]] = {}
    flat_sessions: list[Session] = []
    for directory, files in sorted(by_dir.items()):
        phase_dir = _phase_dir(directory)
        parsed = _parse_sglang_rank_dir(phase_dir) if phase_dir else None
        if parsed is None:
            flat_sessions.append(_make_session(directory, sorted(files)))
            continue
        ts = os.path.basename(directory)
        bucket = sglang_by_stem.setdefault((parsed.parent_dir, parsed.stem), [])
        bucket.extend(parsed.to_entry(f, ts) for f in sorted(files))

    sessions = [
        _make_sglang_ranked_session(parent, stem, cluster)
        for (parent, stem), entries in sorted(sglang_by_stem.items())
        for cluster in _cluster_sglang_entries(entries)
    ] + flat_sessions
    if explicit:
        sessions.insert(0, _make_explicit_session(explicit))

    # Drop bare directories that hold a real session's default output so re-runs
    # never merge previous outputs back in.
    output_dirs = {
        _norm(s.default_output_dir)
        for s in sessions
        if s.output_dir_override is not None or _phase_dir(s.directory)
    }
    return [
        s
        for s in sessions
        if s.output_dir_override is not None
        or _phase_dir(s.directory)
        or _norm(s.directory) not in output_dirs
    ]


def _next_stat_metadata_id(plane) -> int:
    # Keys need not be dense, so take max + 1 rather than len + 1.
    return max(plane.stat_metadata, default=0) + 1


def _merge_metadata_plane(target, source) -> None:
    """Union distinct HLO `event_metadata` entries from `source` into `target`."""
    stat_id_by_name = {
        meta.name: key for key, meta in target.stat_metadata.items() if meta.name
    }
    next_stat_id = _next_stat_metadata_id(target)

    def _remap_stat_id(src_id: int) -> int:
        nonlocal next_stat_id
        src_meta = source.stat_metadata.get(src_id)
        if src_meta is None:
            return src_id
        if src_meta.name in stat_id_by_name:
            return stat_id_by_name[src_meta.name]
        new_id = next_stat_id
        next_stat_id += 1
        dst_meta = target.stat_metadata[new_id]
        dst_meta.CopyFrom(src_meta)
        dst_meta.id = new_id
        if src_meta.name:
            stat_id_by_name[src_meta.name] = new_id
        return new_id

    for event_id, src_event in source.event_metadata.items():
        if event_id in target.event_metadata:
            continue
        dst_event = target.event_metadata[event_id]
        dst_event.CopyFrom(src_event)
        for stat in dst_event.stats:
            stat.metadata_id = _remap_stat_id(stat.metadata_id)
            if stat.WhichOneof("value") == "ref_value":
                stat.ref_value = _remap_stat_id(stat.ref_value)


def _tag_host_cpu_plane(plane, capture: Capture) -> None:
    """Give each rank's `/host:CPU` plane a distinct name, `process_id`, and line tags."""
    slot = capture.slot
    if slot:
        plane.name = f"{_HOST_CPU_PLANE} [{slot}]"

    stat_id = next(
        (k for k, m in plane.stat_metadata.items() if m.name == "process_id"), None
    )
    if stat_id is None:
        stat_id = _next_stat_metadata_id(plane)
        plane.stat_metadata[stat_id].id = stat_id
        plane.stat_metadata[stat_id].name = "process_id"

    stat = next((s for s in plane.stats if s.metadata_id == stat_id), None)
    if stat is None:
        stat = plane.stats.add(metadata_id=stat_id)
    stat.int64_value = slot

    for line in plane.lines:
        if not line.events:
            continue
        original = line.display_name or line.name or ""
        subsystem, _, thread = original.rpartition("/")
        thread = thread or str(line.id)
        if "pjrt-tpu-tasks" in original.lower():
            tagged = f"pjrt-tpu-tasks [{capture.label}]/{thread}"
        elif subsystem:
            tagged = f"{subsystem} {thread} [{capture.label}]"
        else:
            tagged = f"{thread} [{capture.label}]"
        line.name = tagged
        if line.display_name:
            line.display_name = tagged


def _rewrite_plane_name(
    plane,
    capture: Capture,
    local_to_global: dict[tuple[str, int], int],
    next_id_per_prefix: dict[str, int],
) -> None:
    match = _PREFIX_ID_RE.match(plane.name)
    if match:
        prefix, local_id, trailing = (
            match.group(1),
            int(match.group(2)),
            match.group(3) or "",
        )
        key = (prefix, local_id)
        if key not in local_to_global:
            local_to_global[key] = next_id_per_prefix.get(prefix, 0)
            next_id_per_prefix[prefix] = local_to_global[key] + 1
        plane.name = f"{prefix}:{local_to_global[key]}{trailing}"
    elif plane.name == _HOST_CPU_PLANE:
        _tag_host_cpu_plane(plane, capture)
    else:
        plane.name = f"{plane.name} [{capture.label}]"


@dataclass(frozen=True)
class MergeResult:
    path: str
    size: int
    planes: int
    planes_read: int
    deduplicated: int


def merge_session(session: Session, output_path: str) -> MergeResult:
    """Stream-merge `session` into `output_path` one rank at a time."""
    out_dir = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(out_dir, exist_ok=True)

    next_id_per_prefix: dict[str, int] = {}
    hostnames: list[str] = []
    plane_count = planes_read = deduplicated = 0
    merged_metadata = None
    plane_id = 1

    fd, tmp_path = tempfile.mkstemp(
        dir=out_dir, prefix=f".{os.path.basename(output_path)}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "wb") as out:
            for capture in session.captures:
                space = xplane_pb2.XSpace()
                with open(capture.path, "rb") as handle:
                    try:
                        space.ParseFromString(handle.read())
                    except DecodeError as exc:
                        raise ValueError(
                            f"Failed to parse protobuf trace {capture.path}: {exc}"
                        ) from exc

                for hostname in space.hostnames:
                    if hostname not in hostnames:
                        hostnames.append(hostname)

                local_to_global: dict[tuple[str, int], int] = {}
                for plane in space.planes:
                    planes_read += 1
                    if plane.name == _METADATA_PLANE:
                        if merged_metadata is None:
                            merged_metadata = xplane_pb2.XPlane()
                            merged_metadata.CopyFrom(plane)
                        else:
                            deduplicated += 1
                            _merge_metadata_plane(merged_metadata, plane)
                        continue
                    _rewrite_plane_name(
                        plane, capture, local_to_global, next_id_per_prefix
                    )
                    plane.id = plane_id
                    plane_id += 1
                    plane_count += 1
                    out.write(
                        _delimited(_XSPACE_PLANES_FIELD, plane.SerializeToString())
                    )

                for err in space.errors:
                    out.write(_delimited(_XSPACE_ERRORS_FIELD, err.encode()))
                for warn in space.warnings:
                    out.write(_delimited(_XSPACE_WARNINGS_FIELD, warn.encode()))
                del space

            if merged_metadata is not None:
                merged_metadata.id = plane_id
                plane_count += 1
                out.write(
                    _delimited(
                        _XSPACE_PLANES_FIELD, merged_metadata.SerializeToString()
                    )
                )
            for hostname in hostnames:
                out.write(_delimited(_XSPACE_HOSTNAMES_FIELD, hostname.encode()))

        os.replace(tmp_path, output_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    return MergeResult(
        output_path,
        os.path.getsize(output_path),
        plane_count,
        planes_read,
        deduplicated,
    )


def _is_inside_session_dir(directory: str) -> bool:
    return f"{os.sep}plugins{os.sep}profile{os.sep}" in f"{_norm(directory)}{os.sep}"


def _format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.0f} KB"
    return f"{num_bytes / (1024 * 1024):.0f} MB"


def _fail(message: str) -> int:
    print(message, file=sys.stderr)
    return 2


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m sglang_tpu.tools.merge_xplane",
        description=__doc__.splitlines()[0],
    )
    parser.add_argument(
        "inputs", nargs="+", help="Trace files or directories to search."
    )
    dest = parser.add_mutually_exclusive_group()
    dest.add_argument("-o", "--output", help="Exact output path (single session only).")
    dest.add_argument(
        "-d",
        "--output-dir",
        help="Directory for merged <label>_<timestamp>.xplane.pb files.",
    )
    parser.add_argument(
        "-n", "--dry-run", action="store_true", help="Report sessions without writing."
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    explicit_dir = (
        os.path.dirname(os.path.abspath(args.output))
        if args.output
        else args.output_dir
    )
    if explicit_dir and _is_inside_session_dir(explicit_dir):
        return _fail(
            f"Refusing to write into {explicit_dir}: XProf would load the merged "
            "file as an extra host, double-counting every rank. Choose a directory "
            "outside plugins/profile/."
        )

    skip: tuple[str, ...] = ()
    skip_exact_dirs: tuple[str, ...] = ()
    if args.output:
        skip = (os.path.abspath(args.output),)
    elif explicit_dir:
        if any(_is_within(p, explicit_dir) for p in args.inputs):
            skip_exact_dirs = (explicit_dir,)
        else:
            skip = (explicit_dir,)
    else:
        skip = tuple(os.path.join(p, "merged") for p in args.inputs if os.path.isdir(p))

    try:
        sessions = discover_sessions(
            args.inputs, skip=skip, skip_exact_dirs=skip_exact_dirs
        )
    except FileNotFoundError as exc:
        return _fail(f"Path not found: {exc}")

    if not sessions:
        if skip_exact_dirs and any(
            os.path.isdir(d) and any(f.endswith(_TRACE_SUFFIX) for f in os.listdir(d))
            for d in skip_exact_dirs
        ):
            return _fail(
                f"No nested capture sessions found under {explicit_dir}; refusing to "
                "write merged output into the same flat directory as the input traces. "
                "Choose a different --output-dir (or omit it to write to merged/)."
            )
        return _fail(f"No {_TRACE_SUFFIX} files found in: {' '.join(args.inputs)}")

    if args.output and len(sessions) > 1:
        return _fail(
            f"--output takes a single file but {len(sessions)} capture sessions were "
            "found. Use --output-dir, or name one session directory."
        )

    planned = [
        (
            s,
            args.output
            or os.path.join(explicit_dir or s.default_output_dir, s.output_name),
        )
        for s in sessions
    ]
    seen_dest: dict[str, Session] = {}
    for session, destination in planned:
        norm_dest = _norm(destination)
        if norm_dest in seen_dest:
            return _fail(
                f"Output path collision at {destination}: sessions from "
                f"{seen_dest[norm_dest].directory} and {session.directory} resolve to "
                "the same filename. Merge them separately or omit --output-dir."
            )
        seen_dest[norm_dest] = session

    noun = "session" if len(sessions) == 1 else "sessions"
    print(f"Found {len(sessions)} capture {noun}")
    total_in = total_out = 0
    written: list[str] = []

    for session, destination in planned:
        source_bytes = sum(os.path.getsize(c.path) for c in session.captures)
        total_in += source_bytes
        count = len(session.captures)
        ranks = [c.rank for c in session.captures if c.rank is not None]
        rank_note = f" (ranks {min(ranks)}-{max(ranks)})" if len(ranks) > 1 else ""
        print(f"\n  {session.label}  {session.timestamp}")
        print(
            f"    input   {count} {'capture' if count == 1 else 'captures'}"
            f"{rank_note}, {_format_size(source_bytes)}"
        )

        gaps = [str(r) for r in session.missing_ranks] or session.missing_tags
        if gaps:
            print(
                f"    WARNING: no trace for rank(s) {', '.join(gaps)}. "
                "The merged file will describe only part of the slice."
            )

        written.append(destination)
        if args.dry_run:
            print(f"    would write {destination}")
            continue

        try:
            result = merge_session(session, destination)
        except (ValueError, OSError) as exc:
            return _fail(f"Error: {exc}")

        total_out += result.size
        dropped = (
            f" ({result.deduplicated} duplicate {_METADATA_PLANE} dropped)"
            if result.deduplicated
            else ""
        )
        print(
            f"    planes  {result.planes_read} read -> {result.planes} written{dropped}"
        )
        print(f"    output  {_format_size(result.size)}\n    -> {result.path}")

    print("\nSummary")
    if args.dry_run:
        print(
            f"  {len(sessions)} {noun} to merge, {_format_size(total_in)} of captures"
        )
    else:
        pct = 100 * abs(total_out - total_in) // total_in if total_in else 0
        delta = (
            f", {pct}% {'smaller' if total_out < total_in else 'larger'}"
            if total_in and total_out != total_in
            else ""
        )
        print(
            f"  {len(sessions)} {noun} merged, {_format_size(total_in)} -> "
            f"{_format_size(total_out)}{delta}"
        )
    for path in written:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
