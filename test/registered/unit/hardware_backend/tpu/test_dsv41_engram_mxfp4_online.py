# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for online MXFP4 Engram tables (engram_embed_quant = "mxfp4"
with the checkpoint's own FP8 tables, no ENGRAM_TABLE_DIR).

Guards that the checkpoint's FP8 Engram rows become exactly the offline export's
MXFP4 rows (engram_mxfp4_convert.fp8_to_mxfp4, ocp) on both read paths: the
shared-host-table child process (packed rows and new scales written into the
memfd, rows outside this rank's range untouched, read in many chunks on several
threads) and the per-rank serial blocks; that an already-converted (U8) table is
copied as it is; that a weight without its scale is refused; and when the loader
quantizes online (MXFP4 layout, no ENGRAM_TABLE_DIR).
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import importlib.util
import mmap
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import types
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from safetensors.torch import save_file

from sglang.srt.environ import envs as _core_envs  # noqa: F401 (env registry import)
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import engram_row_reader as reader
from sglang_tpu.models.deepseek_v41.engram_mxfp4_convert import fp8_to_mxfp4
from sglang_tpu.models.deepseek_v41.loader import engram_quantize_online

ROWS, DIM = 48, 256
LO, HI = 10, 41  # this rank's rows; deliberately not a multiple of any block size
NAMES = ("layers.1.engram.embed.weight", "layers.1.engram.embed.scale")


def _fp8_table(seed=0):
    """Random e4m3 bytes (both signs, a few NaN and zero blocks) + E8M0 scales."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randint(0, 0x7E, (ROWS, DIM), dtype=torch.uint8, generator=g)
    w |= torch.randint(0, 2, (ROWS, DIM), dtype=torch.uint8, generator=g) << 7
    w[12, :32] = 0  # a zero block
    w[13, 5] = 0x7F  # a NaN value
    s = torch.randint(100, 140, (ROWS, DIM // 32), dtype=torch.uint8, generator=g)
    s[14, 0] = 254  # clamps (new byte must stay below 255)
    s[15, 1] = 255  # an E8M0 NaN scale
    return w, s


class _Shard(CustomTestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.path = os.path.join(self.dir, "model-00047.safetensors")
        self.w, self.s = _fp8_table()
        save_file(
            {
                NAMES[0]: self.w.view(torch.float8_e4m3fn),
                NAMES[1]: self.s.view(torch.float8_e8m0fnu),
            },
            self.path,
        )
        self.shard_of = dict.fromkeys(NAMES, self.path)
        self.ranges = dict.fromkeys(NAMES, (LO, HI))
        packed, s_new, _ = fp8_to_mxfp4(self.w[LO:HI], self.s[LO:HI], "ocp")
        self.want_w, self.want_s = packed, s_new
        self.want_full_w, self.want_full_s, _ = fp8_to_mxfp4(self.w, self.s, "ocp")


class TestSharedTableOnline(_Shard):
    """The child process writes packed rows and new scales into the memfd."""

    def _table(self):
        # A per_node MXFP4 host table: packed weight rows, then scale rows.
        fd = os.memfd_create("test_engram_mxfp4", 0)
        w_bytes = ROWS * DIM // 2
        nbytes = w_bytes + ROWS * DIM // 32
        os.ftruncate(fd, nbytes)
        self.addCleanup(os.close, fd)
        raw = torch.frombuffer(
            mmap.mmap(fd, nbytes, flags=mmap.MAP_SHARED), dtype=torch.uint8
        )
        raw.fill_(0xFF)  # unowned rows keep the staging marker
        weight = raw[:w_bytes].view(ROWS, DIM // 2)
        scale = raw[w_bytes:].view(ROWS, DIM // 32)
        shared = {
            name: reader.SharedRows(
                fd=fd,
                dest_offset=t[LO:HI].data_ptr() - raw.data_ptr(),
                dest_row_bytes=t.stride(0),
                marker=t[LO:LO],
            )
            for name, t in zip(NAMES, (weight, scale))
        }
        return weight, scale, shared

    def _check(self, threads, chunk_rows):
        weight, scale, shared = self._table()
        # Many chunks (whole rows each) on several workers.
        with mock.patch.object(reader, "_READ_CHUNK_BYTES", chunk_rows * DIM):
            got = list(
                reader.iter_row_tables(
                    shard_of=self.shard_of,
                    ranges=self.ranges,
                    shared=shared,
                    mxfp4_online=True,
                    mxfp4_threads=threads,
                )
            )
        self.assertTrue(torch.equal(weight[LO:HI], self.want_w))
        self.assertTrue(torch.equal(scale[LO:HI], self.want_s))
        # Rows outside this rank's range are never written.
        for t in (weight, scale):
            self.assertTrue(bool((t[:LO] == 0xFF).all() and (t[HI:] == 0xFF).all()))
        self.assertEqual(sorted(n for n, _ in got), sorted(NAMES))
        for _, block in got:
            self.assertEqual(block.shape[0], 0)
            self.assertEqual(getattr(block, reader.ROW_START_ATTR), LO)

    def test_equals_offline_export_single_thread(self):
        self._check(threads=1, chunk_rows=64)

    def test_equals_offline_export_many_chunks_threads(self):
        self._check(threads=4, chunk_rows=3)

    def test_converted_table_is_copied_as_is(self):
        packed = os.path.join(self.dir, "model-00048.safetensors")
        save_file(
            {
                NAMES[0]: self.want_full_w,
                NAMES[1]: self.want_full_s.view(torch.float8_e8m0fnu),
            },
            packed,
        )
        weight, scale, shared = self._table()
        list(
            reader.iter_row_tables(
                shard_of=dict.fromkeys(NAMES, packed),
                ranges=self.ranges,
                shared=shared,
                mxfp4_online=True,
            )
        )
        self.assertTrue(torch.equal(weight[LO:HI], self.want_w))
        self.assertTrue(torch.equal(scale[LO:HI], self.want_s))


class TestSerialOnline(_Shard):
    """Per-rank shards: packed weight blocks then new scale blocks, tagged."""

    def test_blocks_equal_offline_export(self):
        with (
            mock.patch.object(reader, "_ROW_BLOCK_BYTES", 7 * DIM),
            mock.patch.object(reader, "_read_range", _local_read_range),
        ):
            blocks = list(
                reader.iter_row_tables(
                    shard_of=self.shard_of,
                    ranges=self.ranges,
                    mxfp4_online=True,
                    mxfp4_threads=3,
                )
            )
        got_w = torch.zeros(ROWS, DIM // 2, dtype=torch.uint8)
        got_s = torch.zeros(ROWS, DIM // 32, dtype=torch.uint8)
        for name, block in blocks:
            first = getattr(block, reader.ROW_START_ATTR)
            dst = got_w if name.endswith("weight") else got_s
            if name.endswith("scale"):
                self.assertEqual(block.dtype, torch.float8_e8m0fnu)
            else:
                self.assertEqual(block.dtype, torch.uint8)
            dst[first : first + block.shape[0]] = block.view(torch.uint8)
        self.assertTrue(torch.equal(got_w[LO:HI], self.want_w))
        self.assertTrue(torch.equal(got_s[LO:HI], self.want_s))
        self.assertGreater(len(blocks), 2)  # several blocks per table

    def test_converted_table_is_copied_as_is(self):
        packed = os.path.join(self.dir, "model-00048.safetensors")
        save_file(
            {
                NAMES[0]: self.want_full_w,
                NAMES[1]: self.want_full_s.view(torch.float8_e8m0fnu),
            },
            packed,
        )
        with mock.patch.object(reader, "_read_range", _local_read_range):
            blocks = list(
                reader.iter_row_tables(
                    shard_of=dict.fromkeys(NAMES, packed),
                    ranges=self.ranges,
                    mxfp4_online=True,
                )
            )
        got = {n: b for n, b in blocks}
        self.assertTrue(torch.equal(got[NAMES[0]], self.want_full_w[LO:HI]))
        self.assertTrue(
            torch.equal(got[NAMES[1]].view(torch.uint8), self.want_full_s[LO:HI])
        )

    def test_refuses_weight_without_its_scale(self):
        with self.assertRaisesRegex(ValueError, "same rows"):
            reader.iter_row_tables(
                shard_of=self.shard_of,
                ranges={NAMES[0]: (LO, HI), NAMES[1]: (LO, HI - 1)},
                mxfp4_online=True,
            )


class _FakeRunAI:
    """runai_model_streamer.file_streamer over local files, for "gs://" paths:
    yields each stream's chunks in a shuffled order out of one reused buffer
    (as Run:AI does) and records the streams; ``short`` truncates one chunk."""

    def __init__(self, root, short=None):
        self.root, self.streams, self.open, self.short = root, [], 0, short
        fake = self

        class FileChunks:
            def __init__(self, id, path, offsets, sizes):
                self.id, self.path, self.offsets, self.sizes = id, path, offsets, sizes

            def max_chunk_size(self):
                return max(self.sizes)

        class FileStreamer:
            def __enter__(self):
                fake.open += 1
                # Run:AI 0.17 loses GCS responses with two streamers at once.
                assert fake.open == 1, "two Run:AI streamers open at once"
                return self

            def __exit__(self, *exc):
                fake.open -= 1

            def stream_files(self, requests, memory_limit):
                fake.streams.append(([r.path for r in requests], memory_limit))
                self.pieces = [
                    (r.id, i, r.path, off, size)
                    for r in requests
                    for i, (off, size) in enumerate(zip(r.offsets, r.sizes))
                ]
                random.Random(len(fake.streams)).shuffle(self.pieces)

            def get_chunks(self):
                buf = bytearray(max([p[4] for p in self.pieces], default=0))
                for id, i, path, off, size in self.pieces:
                    if (id, i) == fake.short:
                        size -= 1
                    with open(
                        os.path.join(fake.root, os.path.basename(path)), "rb"
                    ) as f:
                        buf[:size] = os.pread(f.fileno(), size, off)
                    yield id, i, torch.frombuffer(buf, dtype=torch.uint8)[:size]
                    buf[:] = b"\xa5" * len(buf)  # the next read reuses the buffer

        self.module = SimpleNamespace(FileChunks=FileChunks, FileStreamer=FileStreamer)


class TestChildTablesShareOneStream(CustomTestCase):
    """Object storage: the weight rows of every table stream together through
    one Run:AI stream (same in-flight bound), chunks interleaved in any order,
    and each table still equals the offline export."""

    def _setup(self, chunk_rows):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root, True)
        layers = (1, 14)
        tables, want = {}, {}
        for seed, layer in enumerate(layers):
            w, s = _fp8_table(seed)
            names = (
                f"layers.{layer}.engram.embed.weight",
                f"layers.{layer}.engram.embed.scale",
            )
            tables[names[0]], tables[names[1]] = (
                w.view(torch.float8_e4m3fn),
                s.view(torch.float8_e8m0fnu),
            )
            want[names[0]], want[names[1]], _ = fp8_to_mxfp4(w[LO:HI], s[LO:HI], "ocp")
        save_file(tables, os.path.join(root, "model-00047.safetensors"))
        fd = os.memfd_create("test_engram_two", 0)
        self.addCleanup(os.close, fd)
        offsets, at = {}, 0
        for name, t in want.items():
            offsets[name] = at
            at += t.numel()
        os.ftruncate(fd, at)
        spec = {
            "parent_pid": os.getpid(),
            "tables": [
                {
                    "name": name,
                    "path": "gs://b/model-00047.safetensors",
                    "lo": LO,
                    "hi": HI,
                    "fd": fd,
                    "dest_offset": offsets[name],
                    "dest_row_bytes": t.shape[1],
                }
                for name, t in want.items()
            ],
            "chunk_bytes": chunk_rows * DIM,
            "in_flight_chunks": 4,
            "deadline_s": 600.0,
            "threads": 3,
            "convert_module": str(reader._CONVERT_SCRIPT),
        }
        return root, fd, want, offsets, spec

    def _run(self, root, spec, deadline_s, child=None, short=None):
        child = child or _load_child()
        # The child pins torch to one intra-op thread; restore it for later tests.
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        fake = _FakeRunAI(root, short)
        file_streamer = types.ModuleType("runai_model_streamer.file_streamer")
        file_streamer.__dict__.update(vars(fake.module))
        with mock.patch.dict(
            sys.modules,
            {
                "runai_model_streamer": types.ModuleType("runai_model_streamer"),
                "runai_model_streamer.file_streamer": file_streamer,
            },
        ):
            headers = {
                spec["tables"][0]["path"]: child._read_header(spec["tables"][0]["path"])
            }
            done = child._main_mxfp4(spec, headers, time.monotonic() + deadline_s)
        return fake, done

    def test_two_tables_interleaved(self):
        root, fd, want, offsets, spec = self._setup(chunk_rows=3)
        fake, done = self._run(root, spec, 600)
        for d in done:
            self.assertEqual(d["written"], d["nbytes"], d)
        for name, t in want.items():
            got = os.pread(fd, t.numel(), offsets[name])
            self.assertEqual(got, t.contiguous().numpy().tobytes(), name)
        weight_streams = [s for s in fake.streams if len(s[0]) == 2]
        self.assertEqual(len(weight_streams), 1)  # both weight tables in one stream
        self.assertEqual(weight_streams[0][1], 3 * DIM * 4)  # chunk x in-flight bound

    def test_late_conversion_misses_the_deadline(self):
        # 4 chunks, all queued before any is retired: only the drain sees the
        # deadline (3 s: wide enough for the setup on a busy runner).
        root, _, _, _, spec = self._setup(chunk_rows=16)
        child = _load_child()
        convert = child._Mxfp4Writer.__call__

        def slow(writer, start, data):
            time.sleep(4.0)
            return convert(writer, start, data)

        with (
            mock.patch.object(child._Mxfp4Writer, "__call__", slow),
            self.assertRaisesRegex(TimeoutError, "not converted"),
        ):
            self._run(root, spec, 3.0, child)

    def test_short_chunk_is_refused(self):
        root, _, _, _, spec = self._setup(chunk_rows=3)
        with self.assertRaisesRegex(EOFError, "chunk 2 came back with"):
            self._run(root, spec, 600, short=(0, 2))


def _load_child():
    spec = importlib.util.spec_from_file_location(
        "_test_engram_row_child", reader._CHILD_SCRIPT
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _local_read_range(path, offset, out):
    with open(path, "rb") as f:
        data = os.pread(f.fileno(), out.numel(), offset)
    out.copy_(torch.frombuffer(bytearray(data), dtype=torch.uint8))


class TestSwitch(CustomTestCase):
    MXFP4 = SimpleNamespace(quantization_config={"engram_embed_quant": "mxfp4"})
    FP8 = SimpleNamespace(quantization_config={"quant_method": "fp8"})

    def test_mxfp4_layout_reads_checkpoint_online(self):
        with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR.override(""):
            self.assertTrue(engram_quantize_online(self.MXFP4))

    def test_table_dir_reads_converted_tables(self):
        with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR.override("gs://b/t"):
            self.assertFalse(engram_quantize_online(self.MXFP4))

    def test_fp8_layout_keeps_fp8(self):
        with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR.override(""):
            self.assertFalse(engram_quantize_online(self.FP8))


class TestChildImports(CustomTestCase):
    def test_converter_loads_without_sglang(self):
        """The row child (python -I) loads fp8_to_mxfp4 by path; that must not pull
        in sglang / sglang_tpu (and with them a TPU runtime) on 8 ranks."""
        child = reader._CHILD_SCRIPT
        code = (
            "import runpy, sys; m = runpy.run_path(%r, run_name='child'); "
            "m['_load_converter'](%r); "
            "bad = [k for k in sys.modules if k.split('.')[0] in ('sglang', 'sglang_tpu')]; "
            "print(bad); sys.exit(1 if bad else 0)"
        ) % (str(child), str(reader._CONVERT_SCRIPT))
        out = subprocess.run(
            [sys.executable, "-I", "-c", code],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)


class TestLoaderWiring(CustomTestCase):
    """_split_kept hands the row reader mxfp4_online exactly when it should."""

    def _online_arg(self, config, table_dir=""):
        from sglang_tpu.models.deepseek_v41 import loader

        fake = SimpleNamespace(_hf_config=config, _model=None)
        shard_of = dict.fromkeys(NAMES, "/ckpt/model-00047.safetensors")
        with (
            tpu_envs.SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR.override(table_dir),
            mock.patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(tp_rank=0, tp_size=1),
            ),
            mock.patch.object(
                loader, "engram_row_ranges", return_value=dict.fromkeys(NAMES, (0, 4))
            ),
            mock.patch.object(loader, "iter_row_tables") as rows,
        ):
            loader.DSV41RunaiModelStreamerLoader._split_kept(
                fake, kept=frozenset(NAMES), shard_of=shard_of
            )
        return rows.call_args.kwargs["mxfp4_online"]

    def test_mxfp4_layout_without_table_dir(self):
        self.assertTrue(self._online_arg(TestSwitch.MXFP4))

    def test_table_dir_or_fp8_layout(self):
        self.assertFalse(self._online_arg(TestSwitch.MXFP4, table_dir="gs://b/t"))
        self.assertFalse(self._online_arg(TestSwitch.FP8))


class TestWholeTableRefused(CustomTestCase):
    def test_fp8_table_into_mxfp4_param_names_the_fix(self):
        param = torch.nn.Parameter(
            torch.zeros(4, DIM // 2, dtype=torch.uint8), requires_grad=False
        )
        full = torch.zeros(4, DIM, dtype=torch.uint8).view(torch.float8_e4m3fn)
        with self.assertRaisesRegex(ValueError, "runai_streamer"):
            reader.load_local_rows(mock.Mock(), mock.Mock(), param, full)


if __name__ == "__main__":
    unittest.main()
