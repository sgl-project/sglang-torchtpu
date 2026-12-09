# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the offline per-rank .xplane.pb merge tool."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path

from sglang.test.test_utils import CustomTestCase, enter_scope
from sglang_tpu.tools import merge_xplane, xplane_pb2

# Planes present in a real multi-chip TPU capture; every rank names its own
# chip `/device:TPU:0` and ships a copy of `/host:metadata`.
_REAL_PLANES = (
    "/device:TPU:0",
    "/device:TPU:0 SparseCore 0",
    "/host:metadata",
    "/device:CUSTOM:Megascale Trace",
    "Task Environment",
    "/host:CPU",
)


def _write_trace(
    session_dir: Path,
    rank: int | None,
    *,
    host: str = "host-0",
    planes: tuple[str, ...] = _REAL_PLANES,
    line_names: tuple[str, ...] = ("",),
    errors: tuple[str, ...] = (),
    warnings: tuple[str, ...] = (),
) -> Path:
    """Write one rank's capture. `rank=None` omits the rank filename prefix."""
    session_dir.mkdir(parents=True, exist_ok=True)
    space = xplane_pb2.XSpace()
    space.hostnames.append(host)
    space.errors.extend(errors)
    space.warnings.extend(warnings)
    for name in planes:
        plane = space.planes.add(id=1, name=name)
        if name == "/host:CPU":
            # Sparse, non-zero-based keys: `len(stat_metadata) + 1` would
            # collide with an existing key when injecting `process_id`.
            for key in (2, 3):
                plane.stat_metadata[key].id = key
                plane.stat_metadata[key].name = f"existing_{key}"
        for idx, line_name in enumerate(line_names):
            line = plane.lines.add(
                id=100 + (rank or 0) + idx * 10,
                name=line_name,
                display_name=line_name,
            )
            line.events.add(metadata_id=1, offset_ps=1, duration_ps=10)
    prefix = "" if rank is None else f"rank{rank}_"
    path = session_dir / f"{prefix}{host}.xplane.pb"
    path.write_bytes(space.SerializeToString())
    return path


def _load(path: Path) -> xplane_pb2.XSpace:
    space = xplane_pb2.XSpace()
    space.ParseFromString(path.read_bytes())
    return space


def _session_dir(
    root: Path, phase: str = "decode_only", timestamp: str = "2026_12_09_10_00_00"
) -> Path:
    return root / phase / "plugins" / "profile" / timestamp


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = merge_xplane.main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


class TestMergeXplane(CustomTestCase):
    def _tmp_dir(self) -> Path:
        return Path(enter_scope(self, tempfile.TemporaryDirectory()))

    def _merge_single(self, root: Path):
        sessions = merge_xplane.discover_sessions([str(root)])
        self.assertEqual(len(sessions), 1)
        out = root.parent / f"{root.name}-merged.xplane.pb"
        self.addCleanup(lambda: out.unlink(missing_ok=True))
        result = merge_xplane.merge_session(sessions[0], str(out))
        return _load(out), result, sessions[0]

    def test_merge_contract_planes_events_and_diagnostics(self):
        """3 ranks across 2 hosts: global TPU + SparseCore renumbering,
        `/host:metadata` dedup, `/host:CPU` slot/process_id/line tagging,
        event conservation, and hostname/error/warning preservation.
        """
        tmp = self._tmp_dir()
        for rank in range(3):
            _write_trace(
                _session_dir(tmp),
                rank,
                host=f"host-{rank // 2}",
                line_names=("", "pjrt-tpu-tasks/worker-0", "host/main"),
                errors=(f"err-{rank}",),
                warnings=(f"warn-{rank}",),
            )

        merged, result, _ = self._merge_single(tmp)
        names = [p.name for p in merged.planes]

        # 3 ranks x 6 planes, less 2 duplicate `/host:metadata` planes.
        self.assertEqual(
            (result.planes_read, result.planes, result.deduplicated), (18, 16, 2)
        )
        self.assertEqual([p.id for p in merged.planes], list(range(1, 17)))
        self.assertEqual(
            [n for n in names if n.startswith("/device:TPU")],
            [f"/device:TPU:{r}{s}" for r in range(3) for s in ("", " SparseCore 0")],
        )
        self.assertEqual(names.count("/host:metadata"), 1)
        self.assertIn("/device:CUSTOM:Megascale Trace [rank 2]", names)
        self.assertIn("Task Environment [rank 2]", names)
        self.assertEqual(
            [n for n in names if n.startswith("/host:CPU")],
            ["/host:CPU", "/host:CPU [1]", "/host:CPU [2]"],
        )

        for rank, plane in enumerate(
            p for p in merged.planes if p.name.startswith("/host:CPU")
        ):
            (stat_id,) = [
                k for k, m in plane.stat_metadata.items() if m.name == "process_id"
            ]
            self.assertEqual(
                [s.int64_value for s in plane.stats if s.metadata_id == stat_id],
                [rank],
            )
            self.assertEqual(plane.stat_metadata[2].name, "existing_2")
            expected_lines = [
                f"{100 + rank} [rank {rank}]",
                f"pjrt-tpu-tasks [rank {rank}]/worker-0",
                f"host main [rank {rank}]",
            ]
            self.assertEqual([line.name for line in plane.lines], expected_lines)
            self.assertEqual(
                [line.display_name for line in plane.lines],
                ["", *expected_lines[1:]],
            )

        # Every surviving plane keeps all 3 line events (only duplicate metadata dropped).
        total_events = sum(len(line.events) for p in merged.planes for line in p.lines)
        self.assertEqual(total_events, 16 * 3)
        self.assertEqual(list(merged.hostnames), ["host-0", "host-1"])
        self.assertEqual(list(merged.errors), ["err-0", "err-1", "err-2"])
        self.assertEqual(list(merged.warnings), ["warn-0", "warn-1", "warn-2"])
        # Vendored schema must use a private package to avoid descriptor-pool collisions.
        self.assertTrue(
            xplane_pb2.XSpace.DESCRIPTOR.full_name.startswith("sglang_tpu.")
        )

    def test_slot_assignment_numeric_sort_gaps_duplicates_and_unranked(self):
        """Numeric rank order (`10` after `3`), surviving rank labels across
        gaps, and collision-free slots for duplicate and unranked captures.
        """
        tmp = self._tmp_dir()
        session_dir = _session_dir(tmp)
        planes = ("/host:CPU", "Task Environment")
        for rank, host in (
            (0, "a"),
            (0, "b"),
            (1, "c"),
            (3, "d"),
            (10, "e"),
            (None, "other"),
        ):
            _write_trace(session_dir, rank, host=host, planes=planes)

        merged, _, session = self._merge_single(tmp)
        self.assertEqual(session.missing_ranks, [2, 4, 5, 6, 7, 8, 9])
        self.assertEqual(
            [p.name for p in merged.planes if p.name.startswith("/host:CPU")],
            [f"/host:CPU{s}" for s in ("", " [2]", " [1]", " [3]", " [10]", " [4]")],
        )
        self.assertEqual(
            [p.name for p in merged.planes if p.name.startswith("Task Environment")],
            [
                f"Task Environment [{tag}]"
                for tag in ("rank 0", "file 2", "rank 1", "rank 3", "rank 10", "file 4")
            ],
        )

    def test_metadata_plane_unions_distinct_hlo_event_metadata(self):
        """Heterogeneous PP stages keep one `/host:metadata` plane while
        unioning distinct HLO `event_metadata` and remapping `stat_metadata`.
        """
        tmp = self._tmp_dir()
        for pp, prog_ids, hlo_stat_id, extra_stat in (
            (0, ((101, "stage0_hlo"),), 2, None),
            (1, ((101, "stage0_hlo"), (202, "stage1_hlo")), 7, (9, "stage_tag")),
        ):
            d = _session_dir(tmp, f"profile-1-DECODE-TP-0-PP-{pp}")
            d.mkdir(parents=True, exist_ok=True)
            space = xplane_pb2.XSpace()
            meta = space.planes.add(id=1, name="/host:metadata")
            meta.stat_metadata[hlo_stat_id].id = hlo_stat_id
            meta.stat_metadata[hlo_stat_id].name = "hlo_proto"
            if extra_stat is not None:
                meta.stat_metadata[extra_stat[0]].id = extra_stat[0]
                meta.stat_metadata[extra_stat[0]].name = extra_stat[1]
                # Two distinct unnamed stats must not collapse onto `""`.
                for uid in (11, 12):
                    meta.stat_metadata[uid].id = uid
            for pid, pname in prog_ids:
                ev = meta.event_metadata[pid]
                ev.id, ev.name = pid, pname
                ev.stats.add(metadata_id=hlo_stat_id, str_value=f"proto:{pname}")
                if extra_stat is not None and pid == 202:
                    ev.stats.add(metadata_id=extra_stat[0], str_value="pp1")
                    ev.stats.add(metadata_id=11, str_value="anon-a")
                    ev.stats.add(metadata_id=12, str_value="anon-b")
            (d / "host.xplane.pb").write_bytes(space.SerializeToString())

        merged, result, _ = self._merge_single(tmp)
        self.assertEqual((result.planes, result.deduplicated), (1, 1))
        meta = merged.planes[0]
        self.assertEqual(set(meta.event_metadata), {101, 202})
        named_stats = {
            meta.stat_metadata[s.metadata_id].name: s.str_value
            for s in meta.event_metadata[202].stats
            if meta.stat_metadata[s.metadata_id].name
        }
        anon_ids = [
            s.metadata_id
            for s in meta.event_metadata[202].stats
            if not meta.stat_metadata[s.metadata_id].name
        ]
        self.assertEqual(
            named_stats, {"hlo_proto": "proto:stage1_hlo", "stage_tag": "pp1"}
        )
        self.assertEqual(len(set(anon_ids)), 2)

    def test_sglang_discovery_dry_run_explicit_output_and_ancestor_dir(self):
        """SGLang sibling dirs (`<stem>-TP-<r>/plugins/profile/<ts>/`): stage
        separation, 1 s skew grouping, numeric sort, `--dry-run`, explicit file
        `-o` rank inference, and idempotent default / ancestor `--output-dir`.
        """
        tmp = self._tmp_dir()
        planes = ("/device:TPU:0", "/host:metadata", "/host:CPU")
        ext_files = [
            _write_trace(
                _session_dir(tmp, f"profile-1-EXTEND-TP-{r}", ts), None, planes=planes
            )
            for r, ts in (
                (0, "2026_12_09_10_00_00"),
                (2, "2026_12_09_10_00_01"),
                (10, "2026_12_09_10_00_01"),
            )
        ]
        for r, ts in ((0, "2026_12_09_10_00_10"), (1, "2026_12_09_10_00_11")):
            _write_trace(
                _session_dir(tmp, f"profile-1-DECODE-TP-{r}", ts), None, planes=planes
            )

        sessions = merge_xplane.discover_sessions([str(tmp)])
        self.assertEqual(
            [(s.label, [c.rank for c in s.captures]) for s in sessions],
            [("profile-1-DECODE", [0, 1]), ("profile-1-EXTEND", [0, 2, 10])],
        )

        # --dry-run reports destinations and rank gaps without writing files.
        code, stdout, stderr = _run_cli([str(tmp), "--dry-run"])
        self.assertEqual(code, 0, stderr)
        self.assertIn("rank(s) 1", stdout)
        self.assertIn(
            str(tmp / "profile-1-DECODE_2026_12_09_10_00_10.xplane.pb"), stdout
        )
        self.assertEqual(list(tmp.glob("*.xplane.pb")), [])

        # Explicit SGLang file args infer parent-dir ranks and default to the
        # shared parent dir without `-o`; `-o` overrides the destination.
        code, stdout, stderr = _run_cli([str(ext_files[0]), str(ext_files[1])])
        self.assertEqual(code, 0, stderr)
        self.assertIn("rank(s) 1", stdout)
        default_ext = tmp / "profile-1-EXTEND_2026_12_09_10_00_00.xplane.pb"
        self.assertEqual(
            [
                p.name
                for p in _load(default_ext).planes
                if p.name.startswith("/host:CPU")
            ],
            ["/host:CPU", "/host:CPU [2]"],
        )
        default_ext.unlink()

        explicit = tmp / "explicit.xplane.pb"
        code, _, stderr = _run_cli(
            [str(ext_files[0]), str(ext_files[1]), "-o", str(explicit)]
        )
        self.assertEqual(code, 0, stderr)
        self.assertTrue(explicit.exists())
        explicit.unlink()

        # Ancestor `-d tmp` must not prune rank subdirs; re-runs stay idempotent.
        expected = [
            "profile-1-DECODE_2026_12_09_10_00_10.xplane.pb",
            "profile-1-EXTEND_2026_12_09_10_00_00.xplane.pb",
        ]
        for argv in (
            [str(tmp), "-d", str(tmp)],
            [str(tmp)],
            [str(tmp), "-d", str(tmp)],
        ):
            code, _, stderr = _run_cli(argv)
            self.assertEqual(code, 0, stderr)
            self.assertEqual(sorted(p.name for p in tmp.glob("*.xplane.pb")), expected)

    def test_sglang_timestamp_window_separates_unrelated_captures(self):
        """A dropped capture on rank 0 neither pairs across the 60 s window nor
        attaches to an earlier within-window cluster when a closer one exists.
        """
        tmp = self._tmp_dir()
        for rank, ts in (
            (1, "2026_12_09_10_00_00"),
            (1, "2026_12_09_10_05_00"),
            (1, "2026_12_09_10_05_30"),
            (0, "2026_12_09_10_05_31"),
        ):
            _write_trace(
                _session_dir(tmp, f"profile-DECODE-TP-{rank}", ts),
                None,
                planes=("/device:TPU:0",),
            )

        sessions = merge_xplane.discover_sessions([str(tmp)])
        self.assertEqual(
            [(s.timestamp, [c.rank for c in s.captures]) for s in sessions],
            [
                ("2026_12_09_10_00_00", [1]),
                ("2026_12_09_10_05_00", [1]),
                ("2026_12_09_10_05_30", [0, 1]),
            ],
        )

    def test_sglang_multidim_grid_labels_and_missing_tag_warning(self):
        """Multi-axis TPxPP dirs assign distinct slots/tags, warn on grid gaps
        via `missing_tags` (not `missing_ranks`), and clear once complete.
        """
        tmp = self._tmp_dir()
        planes = ("/device:TPU:0", "/host:CPU", "Task Environment")
        for tp, pp in ((0, 0), (1, 0), (0, 1)):
            _write_trace(
                _session_dir(tmp, f"profile-1-DECODE-TP-{tp}-PP-{pp}"),
                None,
                planes=planes,
            )

        merged, _, session = self._merge_single(tmp)
        self.assertEqual(session.missing_ranks, [])
        self.assertEqual(session.missing_tags, ["TP-1-PP-1"])
        self.assertEqual(
            [c.label for c in session.captures],
            ["TP-0-PP-0", "TP-1-PP-0", "TP-0-PP-1"],
        )
        self.assertEqual(
            [p.name for p in merged.planes if p.name.startswith("/host:CPU")],
            ["/host:CPU", "/host:CPU [1]", "/host:CPU [2]"],
        )
        self.assertIn("Task Environment [TP-0-PP-1]", [p.name for p in merged.planes])

        code, stdout, stderr = _run_cli([str(tmp), "--dry-run"])
        self.assertEqual(code, 0, stderr)
        self.assertIn("WARNING: no trace for rank(s) TP-1-PP-1", stdout)

        _write_trace(
            _session_dir(tmp, "profile-1-DECODE-TP-1-PP-1"), None, planes=planes
        )
        self.assertEqual(merge_xplane.discover_sessions([str(tmp)])[0].missing_tags, [])

    def test_shared_phase_destinations_and_idempotency(self):
        """Shared-directory phases stay separate, land above `plugins/` even
        when invoked from inside the session dir, and ignore previous outputs.
        """
        tmp = self._tmp_dir()
        for phase in ("decode_only", "prefill_only"):
            for rank in range(2):
                _write_trace(_session_dir(tmp, phase), rank, planes=("/device:TPU:0",))

        expected = [
            "decode_only/decode_only_2026_12_09_10_00_00.xplane.pb",
            "prefill_only/prefill_only_2026_12_09_10_00_00.xplane.pb",
        ]
        for _ in range(2):
            code, _, stderr = _run_cli([str(tmp)])
            self.assertEqual(code, 0, stderr)
            self.assertEqual(
                [str(p.relative_to(tmp)) for p in sorted(tmp.glob("*/*.xplane.pb"))],
                expected,
            )

        # Invoking `.` from inside `<phase>/plugins/profile/<ts>` targets the same path.
        decode_out = tmp / expected[0]
        decode_out.unlink()
        orig_cwd = os.getcwd()
        self.addCleanup(os.chdir, orig_cwd)
        os.chdir(_session_dir(tmp, "decode_only"))
        code, _, stderr = _run_cli(["."])
        os.chdir(orig_cwd)
        self.assertEqual(code, 0, stderr)
        self.assertTrue(decode_out.exists())

    def test_cli_rejects_invalid_inputs_and_destinations(self):
        """Error paths exit with code 2 and a clear message on stderr."""
        tmp = self._tmp_dir()
        s_decode = _session_dir(tmp, "profile-1-DECODE-TP-0")
        _write_trace(s_decode, None, planes=("/device:TPU:0",))
        _write_trace(
            _session_dir(tmp, "profile-1-EXTEND-TP-0"), None, planes=("/device:TPU:0",)
        )
        bad_file = tmp / "corrupt.xplane.pb"
        bad_file.write_bytes(b"\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff")
        flat_dir = tmp / "flat"
        _write_trace(flat_dir, 0, planes=("/device:TPU:0",))
        collide = tmp / "collide"
        _write_trace(_session_dir(collide / "run_a"), 0, planes=("/device:TPU:0",))
        _write_trace(_session_dir(collide / "run_b"), 0, planes=("/device:TPU:0",))

        cases = (
            ("inside_session_dir", [str(tmp), "-d", str(s_decode)], "double-counting"),
            (
                "multi_session_output",
                [str(tmp), "-o", str(tmp / "bad.xplane.pb")],
                "--output takes a single file",
            ),
            ("missing_path", [str(tmp / "does-not-exist")], "Path not found"),
            (
                "corrupt_protobuf",
                [str(bad_file), "-o", str(tmp / "out.xplane.pb")],
                "Failed to parse protobuf trace",
            ),
            (
                "flat_same_output_dir",
                [str(flat_dir), "-d", str(flat_dir)],
                "same flat directory",
            ),
            (
                "output_collision",
                [str(collide), "-d", str(tmp / "merged_out")],
                "Output path collision",
            ),
        )
        for name, argv, expected_err in cases:
            with self.subTest(case=name):
                code, _, stderr = _run_cli(argv)
                self.assertEqual(code, 2)
                self.assertIn(expected_err, stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
