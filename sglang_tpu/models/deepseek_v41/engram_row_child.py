# SPDX-License-Identifier: Apache-2.0
"""Child process that writes this rank's DeepSeek-V4.1 Engram rows straight into
the shared host tables (``engram_row_reader.start_row_child``).

Run as ``python -I engram_row_child.py SPEC_JSON``. It imports only Run:AI,
NumPy and torch: never ``sglang``/``sglang_tpu`` or a TPU runtime. Run:AI 0.17's
GCS backend loses responses when two streamers run at once in one process, so
these reads live in their own process, next to the rank's main stream.

The parent's tables are memfds (``_HostTable``, replication per_node). The child
opens each one through ``/proc/<parent>/fd/<fd>`` and ``pwrite``s the checkpoint
bytes of rows ``[lo, hi)`` at the parent-given offset: no staging copy, so the
tables stay one resident copy per host. On success it writes ``done.json`` with
the bytes written per table; on failure ``error`` with the traceback. It dies
with its parent (PR_SET_PDEATHSIG) and stops at the spec's deadline.
"""

import ctypes
import json
import os
import shutil
import signal
import sys
import time
import traceback

PR_SET_PDEATHSIG = 1


def _die_with_parent(parent_pid: int) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_PDEATHSIG)")
    # The parent may have died before prctl took effect.
    if os.getppid() != parent_pid:
        sys.exit(3)


def _read_header(path: str) -> tuple[int, dict]:
    """(header length, header) of a local or object-storage safetensors shard."""
    if "://" not in path:
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            return n, json.loads(f.read(n))
    from runai_model_streamer.file_streamer import FileChunks, FileStreamer

    def read(offset: int, size: int) -> bytes:
        out = bytearray()
        with FileStreamer() as fs:
            fs.stream_files([FileChunks(0, path, [offset], [size])], memory_limit=size)
            for _, _, chunk in fs.get_chunks():
                out += chunk.numpy().tobytes()
        return bytes(out)

    n = int.from_bytes(read(0, 8), "little")
    return n, json.loads(read(8, n))


def _pwrite_all(fd: int, data: memoryview, offset: int) -> int:
    written = 0
    while data:
        n = os.pwrite(fd, data, offset)
        data, offset, written = data[n:], offset + n, written + n
    return written


def _copy_local(plan: dict, path: str, src: int, deadline: float) -> None:
    """Local or mounted shard: plain preads, no Run:AI."""
    with open(path, "rb") as f:
        for start in plan["starts"]:
            if time.monotonic() > deadline:
                raise TimeoutError("Engram rows not read within the deadline")
            size = min(plan["chunk_bytes"], plan["nbytes"] - start)
            data = os.pread(f.fileno(), size, src + start)
            if len(data) != size:
                raise EOFError(f"{path}: short read at {src + start}")
            plan["written"] += _pwrite_all(
                plan["fd"], memoryview(data), plan["dest"] + start
            )
    plan["seconds"] = time.monotonic() - plan["t0"]


def _load_converter(path: str):
    """``fp8_to_mxfp4`` from engram_mxfp4_convert.py, loaded by file path (this
    process never imports sglang / sglang_tpu; the module needs only NumPy/torch).
    One intra-op thread per worker; the lookup tables are built once here."""
    import importlib.util

    import torch

    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location("_dsv41_engram_mxfp4", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)
    module._luts()
    return module.fp8_to_mxfp4


class _Mxfp4Writer:
    """Requantizes one FP8 weight chunk (whole rows) to MXFP4 with its rows of
    the checkpoint's scales (a private copy, ``scales``) and writes the packed
    rows and new E8M0 scales into the shared tables: each destination byte is
    written once, and the shared table never holds an FP8-era scale."""

    def __init__(self, convert, weight: dict, scale: dict, src_row_bytes: int, scales):
        self.convert = convert
        self.w, self.s = weight, scale
        self.src_row_bytes = src_row_bytes
        self.blocks = scale["row_bytes"]
        self.scales = scales  # uint8 [rows, blocks], rows [lo, hi) of the table

    def __call__(self, start: int, data) -> int:
        import numpy as np
        import torch

        rows = len(data) // self.src_row_bytes
        first = start // self.src_row_bytes
        w = torch.from_numpy(np.frombuffer(data, dtype=np.uint8).reshape(rows, -1))
        s = self.scales[first : first + rows]
        packed, s_new, _ = self.convert(w, s, "ocp")
        n = _pwrite_all(
            self.w["fd"],
            memoryview(packed.numpy()).cast("B"),
            self.w["dest"] + first * self.w["row_bytes"],
        )
        _pwrite_all(
            self.s["fd"],
            memoryview(s_new.numpy()).cast("B"),
            self.s["dest"] + first * self.blocks,
        )
        return n


def _table_meta(headers: dict, t: dict) -> tuple[dict, int, int, int]:
    """(safetensors entry, rows, source offset of row lo, row bytes) of table ``t``."""
    header_len, header = headers[t["path"]]
    meta = header[t["name"]]
    num_rows = meta["shape"][0]
    start, end = meta["data_offsets"]
    row_bytes = (end - start) // num_rows
    if not 0 <= t["lo"] <= t["hi"] <= num_rows:
        raise ValueError(
            f"{t['name']} has {num_rows} rows; asked for [{t['lo']}, {t['hi']})"
        )
    return meta, num_rows, 8 + header_len + start + t["lo"] * row_bytes, row_bytes


def _read_rows(t: dict, headers: dict, spec: dict, deadline: float):
    """Rows ``[lo, hi)`` of table ``t`` as a private uint8 [rows, row_bytes]."""
    import numpy as np
    import torch

    _, _, src, row_bytes = _table_meta(headers, t)
    nbytes = (t["hi"] - t["lo"]) * row_bytes
    out = np.empty(nbytes, dtype=np.uint8)
    got = 0
    for off, data in _iter_chunks(
        t["path"], src, nbytes, spec["chunk_bytes"], spec, deadline
    ):
        out[off : off + len(data)] = np.frombuffer(data, dtype=np.uint8)
        got += len(data)
    if got != nbytes:
        raise EOFError(f"{t['name']}: read {got} of {nbytes} scale bytes")
    return torch.from_numpy(out).view(t["hi"] - t["lo"], row_bytes)


def _check_mxfp4_pair(t: dict, s: dict, headers: dict) -> int:
    """The FP8 source row bytes of weight table ``t``; raises unless ``t`` is
    F8_E4M3 rows of 2 x the MXFP4 row with block-32 E8M0 scales ``s`` over the
    same rows."""
    meta, num_rows, _, src_row_bytes = _table_meta(headers, t)
    s_meta, s_rows, _, s_row_bytes = _table_meta(headers, s)
    if (
        meta["dtype"] != "F8_E4M3"
        or s_meta["dtype"] not in ("F8_E8M0", "U8")
        or src_row_bytes != 2 * t["dest_row_bytes"]
        or src_row_bytes % 32
        or s_row_bytes != src_row_bytes // 32
        or s_row_bytes != s["dest_row_bytes"]
        or s_rows != num_rows
        or (s["lo"], s["hi"]) != (t["lo"], t["hi"])
    ):
        raise ValueError(
            f"{t['name']}: online MXFP4 needs an F8_E4M3 table of 2 x "
            f"{t['dest_row_bytes']} B rows with block-32 E8M0 scales over the "
            f"same rows; got {meta['dtype']} {src_row_bytes} B x {num_rows}, "
            f"scale {s_meta['dtype']} {s_row_bytes} B x {s_rows}, rows "
            f"[{t['lo']}, {t['hi']}) / [{s['lo']}, {s['hi']})"
        )
    return src_row_bytes


def _main_mxfp4(spec: dict, headers: dict, deadline: float) -> list[dict]:
    """Online MXFP4: the checkpoint's scale rows of every table are read into
    private buffers, then the FP8 weight rows of all tables stream together (one
    read, the same in-flight bound as a copy) in whole-row chunks, and their
    MXFP4 version and new scales are written on ``threads`` workers. A table
    already MXFP4 (U8) is copied as it is. Returns done entries."""
    from concurrent.futures import ThreadPoolExecutor

    convert = _load_converter(spec["convert_module"])
    by_name = {t["name"]: t for t in spec["tables"]}
    weights = [t for t in spec["tables"] if t["name"].endswith(".weight")]
    others = [
        t for t in spec["tables"] if not t["name"].endswith((".weight", ".scale"))
    ]
    if (
        others
        or 2 * len(weights) != len(spec["tables"])
        or any(t["name"][: -len("weight")] + "scale" not in by_name for t in weights)
    ):
        raise ValueError("online MXFP4 needs each Engram weight with its scale only")
    pairs = [(t, by_name[t["name"][: -len("weight")] + "scale"]) for t in weights]
    raw = [p for p in pairs if _table_meta(headers, p[0])[0]["dtype"] == "U8"]
    pairs = [p for p in pairs if p not in raw]
    done = {}
    if raw:
        tables = [x for p in raw for x in p]
        for d in _copy_tables(spec, tables, headers, deadline):
            done[d["name"]] = d
    src_row_bytes = [_check_mxfp4_pair(t, s, headers) for t, s in pairs]
    workers = max(1, int(spec.get("threads", 4)))
    t0 = time.monotonic()
    fds, jobs = [], []
    try:
        for (t, s), row_bytes in zip(pairs, src_row_bytes):
            # Staging holds every table's private scale rows at once: rows x row/32 B per
            # table, summed over the tables (DSV4.1: 2 x 0.38 GB per rank), not chunk-bounded.
            scales = _read_rows(s, headers, spec, deadline)
            fd_w = os.open(f"/proc/{spec['parent_pid']}/fd/{t['fd']}", os.O_RDWR)
            fds.append(fd_w)
            fd_s = os.open(f"/proc/{spec['parent_pid']}/fd/{s['fd']}", os.O_RDWR)
            fds.append(fd_s)
            writer = _Mxfp4Writer(
                convert,
                {
                    "fd": fd_w,
                    "dest": t["dest_offset"],
                    "row_bytes": t["dest_row_bytes"],
                },
                {
                    "fd": fd_s,
                    "dest": s["dest_offset"],
                    "row_bytes": s["dest_row_bytes"],
                },
                row_bytes,
                scales,
            )
            jobs.append(
                {
                    "path": t["path"],
                    "src": _table_meta(headers, t)[2],
                    "nbytes": (t["hi"] - t["lo"]) * row_bytes,
                    # Whole rows per chunk, so a chunk converts on its own.
                    "chunk": max(
                        row_bytes, spec["chunk_bytes"] // row_bytes * row_bytes
                    ),
                    "writer": writer,
                    "written": 0,
                    "seconds": 0.0,
                }
            )
        scales = writer = None  # each table's scale rows live in its writer only
        with ThreadPoolExecutor(workers) as pool:
            pending = []

            def retire():
                job, f = pending[0]
                try:
                    n = f.result(timeout=max(0.0, deadline - time.monotonic()))
                except TimeoutError:  # concurrent.futures' (an alias since 3.11)
                    n = None
                if n is None or time.monotonic() > deadline:
                    raise TimeoutError(
                        f"Engram rows not converted within {spec['deadline_s']} s"
                    )
                pending.pop(0)
                job["written"] += n
                if job["written"] == job["nbytes"] // 2:
                    # Seconds from the start of the read to this table's last chunk.
                    job["seconds"] = time.monotonic() - t0
                    job["writer"].scales = None  # its private scale rows

            try:
                for i, off, data in _iter_table_chunks(jobs, spec, deadline):
                    pending.append((jobs[i], pool.submit(jobs[i]["writer"], off, data)))
                    # Chunks queue in the Run:AI buffer; two spare keep workers fed.
                    if len(pending) >= workers + 2:
                        retire()
                while pending:
                    retire()
            finally:
                # No worker may still hold the descriptors when they close.
                for _, f in pending:
                    f.cancel()
                for _, f in pending:
                    if not f.cancelled():
                        try:
                            f.result()
                        except BaseException:
                            pass
    finally:
        for fd in fds:
            os.close(fd)
    if time.monotonic() > deadline:
        raise TimeoutError(f"Engram rows not written within {spec['deadline_s']} s")
    for (t, s), job in zip(pairs, jobs):
        n_rows = t["hi"] - t["lo"]
        # The parent checks written == nbytes for both tensors.
        done[t["name"]] = {
            "name": t["name"],
            "written": job["written"],
            "nbytes": n_rows * t["dest_row_bytes"],
            "seconds": job["seconds"],
        }
        done[s["name"]] = {
            "name": s["name"],
            "written": n_rows * s["dest_row_bytes"]
            if job["written"] == n_rows * t["dest_row_bytes"]
            else 0,
            "nbytes": n_rows * s["dest_row_bytes"],
            "seconds": job["seconds"],
        }
    return [done[t["name"]] for t in spec["tables"]]


def _iter_table_chunks(jobs: list, spec: dict, deadline: float):
    """(job index, offset, bytes) of every job's ``path[src : src + nbytes]`` in
    its ``chunk``-byte pieces, in any order. Object storage: one Run:AI stream
    over all jobs (two streamers in one process lose GCS responses); local
    shards: preads, job by job."""
    remote = [i for i, j in enumerate(jobs) if "://" in j["path"]]
    for i, j in enumerate(jobs):
        if i not in remote:
            for off, data in _iter_chunks(
                j["path"], j["src"], j["nbytes"], j["chunk"], spec, deadline
            ):
                yield i, off, data
    requests, starts = [], {}
    for i in remote:
        j = jobs[i]
        starts[i] = list(range(0, j["nbytes"], j["chunk"]))
        if starts[i]:
            sizes = [min(j["chunk"], j["nbytes"] - s) for s in starts[i]]
            requests.append((i, j["path"], [j["src"] + s for s in starts[i]], sizes))
    if not requests:
        return
    from runai_model_streamer.file_streamer import FileChunks, FileStreamer

    requests = [FileChunks(*r) for r in requests]
    biggest = max(r.max_chunk_size() for r in requests)
    total = sum(len(r.sizes) for r in requests)
    with FileStreamer() as fs:
        fs.stream_files(
            requests, memory_limit=biggest * min(total, spec["in_flight_chunks"])
        )
        seen = set()
        for i, index, piece in fs.get_chunks():
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"Engram rows not read within {spec['deadline_s']} s"
                )
            data = bytearray(piece.numpy().tobytes())
            want = min(jobs[i]["chunk"], jobs[i]["nbytes"] - starts[i][index])
            if (i, index) in seen or len(data) != want:
                raise EOFError(
                    f"{jobs[i]['path']}: chunk {index} came back with {len(data)} B "
                    f"(want {want}){' again' if (i, index) in seen else ''}"
                )
            seen.add((i, index))
            yield i, starts[i][index], data
        if len(seen) != total:
            raise EOFError(f"Run:AI stream ended after {len(seen)} of {total} chunks")


def _iter_chunks(path, src, nbytes, chunk, spec, deadline):
    """(offset, bytes) of ``path[src : src + nbytes]`` in ``chunk``-byte pieces,
    in any order: preads for a local shard, Run:AI ranges for object storage.
    Each piece is an owned copy (the Run:AI buffer is reused)."""
    starts = list(range(0, nbytes, chunk))
    sizes = [min(chunk, nbytes - s) for s in starts]
    if "://" not in path:
        with open(path, "rb") as f:
            for s, size in zip(starts, sizes):
                if time.monotonic() > deadline:
                    raise TimeoutError("Engram rows not read within the deadline")
                data = os.pread(f.fileno(), size, src + s)
                if len(data) != size:
                    raise EOFError(f"{path}: short read at {src + s}")
                yield s, bytearray(data)
        return
    if not sizes:
        return
    from runai_model_streamer.file_streamer import FileChunks, FileStreamer

    with FileStreamer() as fs:
        fs.stream_files(
            [FileChunks(0, path, [src + s for s in starts], sizes)],
            memory_limit=max(sizes) * min(len(sizes), spec["in_flight_chunks"]),
        )
        for _, index, piece in fs.get_chunks():
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"Engram rows not read within {spec['deadline_s']} s"
                )
            yield starts[index], bytearray(piece.numpy().tobytes())


def main(spec_path: str) -> None:
    spec = json.load(open(spec_path))
    out_dir = os.path.dirname(spec_path)
    _die_with_parent(spec["parent_pid"])
    # Parent death (PDEATHSIG) or a kill: drop the status dir; the tables die with the parent.
    signal.signal(
        signal.SIGTERM,
        lambda *_: (shutil.rmtree(out_dir, ignore_errors=True), os._exit(4)),
    )
    deadline = time.monotonic() + spec["deadline_s"]

    headers = {}
    for t in spec["tables"]:
        if t["path"] not in headers:
            headers[t["path"]] = _read_header(t["path"])

    if spec.get("mxfp4_online"):
        done = _main_mxfp4(spec, headers, deadline)
    else:
        done = _copy_tables(spec, spec["tables"], headers, deadline)
    tmp = os.path.join(out_dir, "done.json.tmp")
    with open(tmp, "w") as f:
        json.dump(done, f)
    os.replace(tmp, os.path.join(out_dir, "done.json"))


def _copy_tables(
    spec: dict, tables: list, headers: dict, deadline: float
) -> list[dict]:
    """Copies rows ``[lo, hi)`` of each table byte for byte; returns done entries."""
    chunk_bytes, in_flight = spec["chunk_bytes"], spec["in_flight_chunks"]
    if any("://" in t["path"] for t in tables):
        from runai_model_streamer.file_streamer import FileChunks, FileStreamer

    requests, plans = [], []
    for i, t in enumerate(tables):
        header_len, header = headers[t["path"]]
        meta = header[t["name"]]
        num_rows = meta["shape"][0]
        start, end = meta["data_offsets"]
        row_bytes = (end - start) // num_rows
        if row_bytes != t["dest_row_bytes"] or t["hi"] > num_rows:
            raise ValueError(
                f"{t['name']}: checkpoint rows are {row_bytes} B x {num_rows}, the "
                f"table expects {t['dest_row_bytes']} B and rows [{t['lo']}, {t['hi']})"
            )
        nbytes = (t["hi"] - t["lo"]) * row_bytes
        src = 8 + header_len + start + t["lo"] * row_bytes
        starts = list(range(0, nbytes, chunk_bytes))
        sizes = [min(chunk_bytes, nbytes - s) for s in starts]
        fd = os.open(f"/proc/{spec['parent_pid']}/fd/{t['fd']}", os.O_RDWR)
        plan = {
            "fd": fd,
            "dest": t["dest_offset"],
            "starts": starts,
            "chunk_bytes": chunk_bytes,
            "nbytes": nbytes,
            "written": 0,
            "t0": time.monotonic(),
            "seconds": None,
        }
        plans.append(plan)
        if "://" not in t["path"]:
            _copy_local(plan, t["path"], src, deadline)
        elif sizes:
            requests.append(FileChunks(i, t["path"], [src + s for s in starts], sizes))

    if requests:
        biggest = max(r.max_chunk_size() for r in requests)
        total = sum(len(r.sizes) for r in requests)
        with FileStreamer() as fs:
            fs.stream_files(requests, memory_limit=biggest * min(total, in_flight))
            for index, chunk_index, chunk in fs.get_chunks():
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"Engram rows not read within {spec['deadline_s']} s"
                    )
                p = plans[index]
                data = memoryview(chunk.numpy()).cast("B")
                p["written"] += _pwrite_all(
                    p["fd"], data, p["dest"] + p["starts"][chunk_index]
                )
                if p["written"] == p["nbytes"]:
                    p["seconds"] = time.monotonic() - p["t0"]
    for p in plans:
        os.close(p["fd"])
    return [
        {
            "name": t["name"],
            "written": p["written"],
            "nbytes": p["nbytes"],
            "seconds": p["seconds"] if p["seconds"] is not None else 0.0,
        }
        for t, p in zip(tables, plans)
    ]


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except BaseException:
        err = traceback.format_exc()
        try:
            with open(os.path.join(os.path.dirname(sys.argv[1]), "error"), "w") as f:
                f.write(err)
        finally:
            sys.stderr.write(err)
        sys.exit(1)
