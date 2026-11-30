# SPDX-License-Identifier: Apache-2.0
"""Requantize DeepSeek-V4.1 Engram tables from FP8 (e4m3 + E8M0, block 32) to
MXFP4 (E2M1 pairs + E8M0, block 32), streaming in row chunks.

Each table ``layers.<L>.engram.embed.weight`` F8_E4M3 [rows, 256] with
``.scale`` F8_E8M0 [rows, 8] becomes U8 [rows, 128] (two E2M1 values per byte,
the even column in the low nibble, as core's ``unpack_mxfp4_rows`` reads them)
with a new F8_E8M0 [rows, 8]. Serving it needs
``quantization_config.engram_embed_quant = "mxfp4"`` in the model config.

Block rule (per 32 values, in the FP8 source's own block):
  ocp  OCP MX: shared exponent ``floor(log2(amax)) - 2``, values divided by it,
       saturated to +-6 and rounded to the nearest E2M1 value (ties to even).
  mse  the better of exponents e and e + 1 (e from ocp) by squared error.

Sources are local paths or ``gs://`` URIs (read by ranged ``gcloud storage
cat``, no bulk download); outputs are local files (upload them with
``gcloud storage cp``). Memory stays at a few chunks per worker.

Modes:
  --dry-run   print the plan (tensors, bytes, an estimate) and exit.
  --verify    compare N random source rows with their MXFP4 version (from
              --output if given, else requantized on the fly): per-row relative
              RMS and cosine for both rules; --wkv also projects synthetic
              tokens through the layer's wkv and compares key/value/gate.
  default     convert. --layout engram-only writes one shard per table pair
              with only the two Engram tensors; --layout replace-shard also
              copies the shard's other tensors, so the file replaces the source
              shard under the same name and the checkpoint index is unchanged.

Usage:
  python engram_mxfp4_convert.py --source gs://.../model-00047-of-00048.safetensors \
      --output /scratch/model-00047-of-00048.safetensors --layout replace-shard
  python engram_mxfp4_convert.py --source SHARD --verify --rows 100000 --wkv
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

BLOCK = 32
_TABLE = re.compile(r"^layers\.(\d+)\.engram\.embed\.weight$")
# E2M1 magnitudes by code; the code is a sum of threshold tests, with ties
# going to the even code (0.25 -> 0, 0.75 -> 1.0, 1.25 -> 1.0, 1.75 -> 2.0,
# 2.5 -> 2.0, 3.5 -> 4.0, 5.0 -> 4.0); anything above 5 becomes 6 (saturation).
E2M1_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_THRESHOLDS = (
    (0.25, False),
    (0.75, True),
    (1.25, False),
    (1.75, True),
    (2.5, False),
    (3.5, True),
    (5.0, False),
)  # (value, inclusive)
_GCLOUD_TIMEOUT_S = 600


# --------------------------------------------------------------------------
# Quantization
# --------------------------------------------------------------------------


def e8m0_power(scale_u8: torch.Tensor) -> torch.Tensor:
    """2 ** (byte - 127) as fp32, exact (byte 0 -> 2 ** -127, a denormal)."""
    s = scale_u8.to(torch.int32)
    bits = (s << 23).view(torch.float32)
    return torch.where(s == 0, torch.tensor(2.0**-127), bits)


def decode_fp8(weight_u8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    """[R, D] e4m3 bytes, [R, D/32] E8M0 -> [R, D] fp32."""
    x = weight_u8.view(torch.float8_e4m3fn).float()
    x = x.unflatten(-1, (-1, BLOCK)) * e8m0_power(scale_u8).unsqueeze(-1)
    return x.flatten(-2)


def decode_mxfp4(packed_u8: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    """[R, D/2] E2M1 pairs (even column low nibble), [R, D/32] E8M0 -> [R, D] fp32."""
    grid = torch.tensor(E2M1_GRID, dtype=torch.float32)
    p = packed_u8.to(torch.int64)
    nib = torch.stack([p & 0xF, p >> 4], dim=-1).flatten(-2)
    mag = grid[nib & 0x7]
    x = torch.where((nib & 0x8) != 0, -mag, mag)
    x = x.unflatten(-1, (-1, BLOCK)) * e8m0_power(scale_u8).unsqueeze(-1)
    return x.flatten(-2)


def _e2m1_codes(a: torch.Tensor) -> torch.Tensor:
    """|y| (fp32) -> E2M1 magnitude code 0..7, round to nearest, ties to even,
    saturating at 6."""
    code = torch.zeros(a.shape, dtype=torch.uint8)
    for value, inclusive in _THRESHOLDS:
        code += (a >= value) if inclusive else (a > value)
    return code


@dataclass
class QuantStats:
    blocks: int = 0
    zero_blocks: int = 0
    plus_one_blocks: int = 0  # mse rule picked e + 1
    clamped_blocks: int = 0  # new exponent clamped into [0, 254]
    nan_values: int = 0
    nan_scales: int = 0

    def add(self, other: QuantStats) -> None:
        for k in self.__dataclass_fields__:
            setattr(self, k, getattr(self, k) + getattr(other, k))


# For a block exponent k, every pair of e4m3 bytes (one little-endian uint16)
# quantizes to one fixed packed byte: lookup tables over k in [_KMIN, _KMAX] and
# the 65536 pairs. A block's k = floor(log2(amax)) - 2 (or + 1) lies in
# [-12, 7] for e4m3 amax in [2**-9, 448], and clamping the new exponent byte into
# [0, 254] only moves k toward 0.
_KMIN, _KMAX = -12, 11


@functools.cache
def _luts() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(packed byte [K * 65536] uint8 and squared error [K, 65536] float64 (in
    the FP8 block's scale) of each byte pair at each k, and the k of a block
    whose largest magnitude byte (byte & 0x7F) is m [128] int16). NaN bytes
    (0x7F, 0xFF) are written as 0."""
    b = torch.arange(256, dtype=torch.int32)
    v = b.to(torch.uint8).view(torch.float8_e4m3fn).float()
    v = torch.where(torch.isnan(v), 0.0, v)
    ks = torch.arange(_KMIN, _KMAX + 1)
    y = v[None, :] * torch.exp2(-ks.float())[:, None]
    code = _e2m1_codes(y.abs())
    nib = code | (((y < 0) & (code > 0)).to(torch.uint8) << 3)  # [K, 256]
    grid = torch.tensor(E2M1_GRID, dtype=torch.float64)
    err = grid[code.long()] * torch.exp2(ks.double())[:, None] - v.abs().double()
    err = err.square()
    lo, hi = (
        b[None, :].repeat(256, 1).reshape(-1),
        b[:, None].repeat(1, 256).reshape(-1),
    )
    pair = nib[:, lo] | (nib[:, hi] << 4)
    pair_err = err[:, lo] + err[:, hi]
    # frexp: amax = m * 2**E, m in [0.5, 1) -> floor(log2(amax)) = E - 1.
    mag = v[:128]
    _, e = torch.frexp(torch.where(mag == 0, 1.0, mag))
    return (
        pair.reshape(-1).numpy(),
        pair_err.numpy(),
        (e - 3).numpy().astype(np.int16),
    )


def fp8_to_mxfp4(
    weight_u8: torch.Tensor, scale_u8: torch.Tensor, rule: str = "ocp"
) -> tuple[torch.Tensor, torch.Tensor, QuantStats]:
    """[R, D] e4m3 bytes + [R, D/32] E8M0 -> ([R, D/2] packed E2M1, [R, D/32]
    E8M0, stats). Works in the FP8 block's own scale: new exponent byte = old
    byte + k, with k = floor(log2(amax(|e4m3|))) - 2 (ocp) or the better of k
    and k + 1 by squared error (mse); the bytes come from exact lookup tables."""
    if rule not in ("ocp", "mse"):
        raise ValueError(f"unknown rule {rule!r}")
    pair_lut, err_lut, k_of_amax = _luts()
    rows, dim = weight_u8.shape
    blocks = dim // BLOCK
    stats = QuantStats(blocks=rows * blocks)
    w = np.ascontiguousarray(weight_u8.view(torch.uint8).numpy())
    w = w.reshape(rows, blocks, BLOCK)
    amax = (w & 0x7F).max(-1)
    nan = amax == 0x7F
    if nan.any():
        # NaN bytes: written as 0, and not counted in the block's amax.
        mag = w & 0x7F
        stats.nan_values = int((mag == 0x7F).sum())
        amax = np.where(mag == 0x7F, 0, mag).max(-1)
    s_old = scale_u8.view(torch.uint8).numpy().astype(np.int16)
    if (s_old == 255).any():
        stats.nan_scales = int((s_old == 255).sum())
        s_old = np.where(s_old == 255, 0, s_old).astype(np.int16)
    stats.zero_blocks = int((amax == 0).sum())
    k = k_of_amax[amax]
    pairs = w.view(np.uint16)  # [R, B, 16], the even column in the low byte

    def clamp(k):
        # Keep the new byte in [0, 254]: 255 is E8M0 NaN (and the TPU staging
        # marker for unowned rows).
        return np.clip(k, -s_old, 254 - s_old)

    kc = clamp(k)
    stats.clamped_blocks = int((kc != k).sum())
    if rule == "mse":
        k1 = clamp(k + 1)
        better = err_lut[(k1 - _KMIN)[..., None], pairs].sum(-1) < err_lut[
            (kc - _KMIN)[..., None], pairs
        ].sum(-1)
        stats.plus_one_blocks = int(better.sum())
        kc = np.where(better, k1, kc)
    idx = ((kc - _KMIN).astype(np.int32) << 16)[..., None] | pairs
    packed = pair_lut[idx].reshape(rows, dim // 2)
    s_new = (s_old + kc).astype(np.uint8)
    return torch.from_numpy(packed), torch.from_numpy(s_new), stats


def row_errors(ref: torch.Tensor, got: torch.Tensor) -> dict[str, float]:
    """Per-row relative RMS and cosine of got vs ref ([R, D] fp32)."""
    diff = (got - ref).double()
    refd = ref.double()
    norm = refd.norm(dim=-1)
    ok = norm > 0
    rel = (diff.norm(dim=-1)[ok] / norm[ok]).numpy()
    cos = torch.nn.functional.cosine_similarity(refd[ok], got.double()[ok], dim=-1)
    cos = cos.numpy()
    total = float(diff.norm() / refd.norm())
    return {
        "rows": int(ok.sum()),
        "zero_rows": int((~ok).sum()),
        "global_rel_rms": total,
        "rel_rms_mean": float(rel.mean()),
        "rel_rms_p50": float(np.percentile(rel, 50)),
        "rel_rms_p90": float(np.percentile(rel, 90)),
        "rel_rms_p99": float(np.percentile(rel, 99)),
        "rel_rms_max": float(rel.max()),
        "cos_mean": float(cos.mean()),
        "cos_p1": float(np.percentile(cos, 1)),
        "cos_min": float(cos.min()),
    }


# --------------------------------------------------------------------------
# I/O: local files or gs:// via gcloud storage cat -r
# --------------------------------------------------------------------------


def _is_gs(path: str) -> bool:
    return path.startswith("gs://")


def read_range(path: str, offset: int, size: int) -> bytes:
    if size == 0:
        return b""
    if not _is_gs(path):
        with open(path, "rb") as f:
            data = os.pread(f.fileno(), size, offset)
    else:
        out = subprocess.run(
            ["gcloud", "storage", "cat", "-r", f"{offset}-{offset + size - 1}", path],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=_GCLOUD_TIMEOUT_S,
            check=True,
        )
        data = out.stdout
    if len(data) != size:
        raise IOError(f"{path}[{offset}:+{size}] returned {len(data)} bytes")
    return data


class RangeStream:
    """Sequential reader of ``path[offset:offset + size]`` in exact pieces; a
    gs:// source is one ``gcloud storage cat -r`` pipe, killed if a piece takes
    longer than ``stall_s``."""

    def __init__(self, path: str, offset: int, size: int, stall_s: float = 300.0):
        self.path, self.offset, self.left = path, offset, size
        self.stall_s = stall_s
        self.proc = None
        self.file = None
        if size == 0:
            return
        if _is_gs(path):
            self.proc = subprocess.Popen(
                [
                    "gcloud",
                    "storage",
                    "cat",
                    "-r",
                    f"{offset}-{offset + size - 1}",
                    path,
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
            self.file = self.proc.stdout
        else:
            self.file = open(path, "rb")
            self.file.seek(offset)

    def read(self, n: int) -> bytearray:
        if n > self.left:
            raise ValueError("read past the end of the range")
        buf = bytearray(n)
        view = memoryview(buf)
        timer = None
        if self.proc is not None:
            timer = threading.Timer(self.stall_s, self.proc.kill)
            timer.start()
        try:
            got = 0
            while got < n:
                k = self.file.readinto(view[got:])
                if not k:
                    raise IOError(f"{self.path}: stream ended {n - got} bytes early")
                got += k
        finally:
            if timer is not None:
                timer.cancel()
        self.left -= n
        return buf

    def close(self) -> None:
        if self.file is not None:
            self.file.close()
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc.wait(timeout=60)


def read_whole(path: str) -> bytes:
    if not _is_gs(path):
        with open(path, "rb") as f:
            return f.read()
    return subprocess.run(
        ["gcloud", "storage", "cat", path],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=_GCLOUD_TIMEOUT_S,
        check=True,
    ).stdout


def write_config(source: str, out: str) -> None:
    """The source checkpoint's config.json with engram_embed_quant = "mxfp4"."""
    src = source.rsplit("/", 1)[0] + "/config.json"
    config = json.loads(read_whole(src))
    config.setdefault("quantization_config", {})["engram_embed_quant"] = "mxfp4"
    with open(out, "w") as f:
        json.dump(config, f, indent=2)
        f.write("\n")
    print(f"wrote {out} (from {src})", flush=True)


def read_header(path: str) -> tuple[int, dict]:
    """(data base offset, header dict) of a safetensors file."""
    n = int.from_bytes(read_range(path, 0, 8), "little")
    return 8 + n, json.loads(read_range(path, 8, n))


@dataclass
class Table:
    layer: int
    weight: str
    scale: str
    rows: int
    dim: int
    w_off: int  # absolute file offsets
    s_off: int


def find_tables(path: str) -> tuple[int, dict, list[Table]]:
    base, header = read_header(path)
    tables = []
    for name, meta in header.items():
        m = _TABLE.fullmatch(name)
        if not m:
            continue
        sname = name[: -len("weight")] + "scale"
        smeta = header[sname]
        if meta["dtype"] != "F8_E4M3" or smeta["dtype"] != "F8_E8M0":
            raise ValueError(
                f"{name}: expected F8_E4M3 + F8_E8M0, got "
                f"{meta['dtype']} + {smeta['dtype']}"
            )
        rows, dim = meta["shape"]
        if smeta["shape"] != [rows, dim // BLOCK]:
            raise ValueError(f"{sname}: shape {smeta['shape']}")
        tables.append(
            Table(
                int(m.group(1)),
                name,
                sname,
                rows,
                dim,
                base + meta["data_offsets"][0],
                base + smeta["data_offsets"][0],
            )
        )
    return base, header, sorted(tables, key=lambda t: t.layer)


def output_header(header: dict, tables: list[Table], layout: str) -> tuple[bytes, dict]:
    """(serialized header with 8-byte length prefix, name -> (start, end)) of the
    output: the MXFP4 tables first, then (replace-shard) the other tensors in
    their source order."""
    out, pos = {}, 0
    for t in tables:
        out[t.weight] = {
            "dtype": "U8",
            "shape": [t.rows, t.dim // 2],
            "data_offsets": [pos, pos + t.rows * t.dim // 2],
        }
        pos += t.rows * t.dim // 2
        out[t.scale] = {
            "dtype": "F8_E8M0",
            "shape": [t.rows, t.dim // BLOCK],
            "data_offsets": [pos, pos + t.rows * t.dim // BLOCK],
        }
        pos += t.rows * t.dim // BLOCK
    engram = {n for t in tables for n in (t.weight, t.scale)}
    if layout == "replace-shard":
        rest = sorted(
            (k for k in header if k != "__metadata__" and k not in engram),
            key=lambda k: header[k]["data_offsets"][0],
        )
        for name in rest:
            meta = header[name]
            size = meta["data_offsets"][1] - meta["data_offsets"][0]
            out[name] = {
                "dtype": meta["dtype"],
                "shape": meta["shape"],
                "data_offsets": [pos, pos + size],
            }
            pos += size
    # The source's __metadata__ only: some header parsers (Run:AI's among the
    # readers of this checkpoint) were not checked against a new one.
    if "__metadata__" in header:
        out = {"__metadata__": header["__metadata__"], **out}
    raw = json.dumps(out, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return len(raw).to_bytes(8, "little") + raw, out


# --------------------------------------------------------------------------
# Convert
# --------------------------------------------------------------------------


def _convert_range(src, t, lo, hi, chunk_rows, rule, fd, w_dst, s_dst, progress):
    dim, sdim = t.dim, t.dim // BLOCK
    ws = RangeStream(src, t.w_off + lo * dim, (hi - lo) * dim)
    ss = RangeStream(src, t.s_off + lo * sdim, (hi - lo) * sdim)
    stats = QuantStats()
    try:
        for r in range(lo, hi, chunk_rows):
            n = min(chunk_rows, hi - r)
            w = torch.frombuffer(ws.read(n * dim), dtype=torch.uint8).view(n, dim)
            s = torch.frombuffer(ss.read(n * sdim), dtype=torch.uint8).view(n, sdim)
            packed, s_new, st = fp8_to_mxfp4(w, s, rule)
            stats.add(st)
            os.pwrite(fd, packed.numpy().tobytes(), w_dst + r * (dim // 2))
            os.pwrite(fd, s_new.numpy().tobytes(), s_dst + r * sdim)
            progress(n)
    finally:
        ws.close()
        ss.close()
    return stats


def _retrying(retries, fn, *args):
    for attempt in range(retries + 1):
        try:
            return fn(*args)
        except (IOError, OSError, subprocess.SubprocessError) as exc:
            if attempt == retries:
                raise
            print(f"  retry {attempt + 1}/{retries} after {exc!r}", flush=True)
            time.sleep(5 * (attempt + 1))


def convert(args) -> int:
    base, header, tables = find_tables(args.source)
    if not tables:
        raise SystemExit(f"{args.source}: no Engram tables")
    if args.max_rows is not None:
        for t in tables:
            t.rows = min(t.rows, args.max_rows)
    head, out = output_header(header, tables, args.layout)
    total = sum(t.rows for t in tables)
    out_bytes = len(head) + max(
        v["data_offsets"][1] for k, v in out.items() if k != "__metadata__"
    )
    print(
        f"writing {args.output}: {out_bytes / 1e9:.2f} GB, {total} rows, "
        f"rule={args.rule}, workers={args.workers}",
        flush=True,
    )
    tmp = args.output + ".partial"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    stats = QuantStats()
    try:
        os.ftruncate(fd, out_bytes)
        os.pwrite(fd, head, 0)
        data0 = len(head)
        done = [0]
        lock = threading.Lock()
        t0 = time.time()
        last = [t0]

        def progress(n):
            with lock:
                done[0] += n
                now = time.time()
                if now - last[0] > args.progress_s or done[0] == total:
                    last[0] = now
                    rate = done[0] / max(now - t0, 1e-9)
                    print(
                        f"  {done[0]}/{total} rows ({100 * done[0] / total:.1f}%), "
                        f"{rate / 1e3:.0f}k rows/s, eta "
                        f"{(total - done[0]) / max(rate, 1e-9) / 60:.1f} min",
                        flush=True,
                    )

        for t in tables:
            rows = t.rows
            w_dst = data0 + out[t.weight]["data_offsets"][0]
            s_dst = data0 + out[t.scale]["data_offsets"][0]
            # Tasks of --task-rows rows (one source stream each), retried on
            # failure; a task rewrites the same output bytes, so a retry is safe.
            step = min(args.task_rows, math.ceil(rows / args.workers))
            with ThreadPoolExecutor(args.workers) as pool:
                futs = [
                    pool.submit(
                        _retrying,
                        args.retries,
                        _convert_range,
                        args.source,
                        t,
                        lo,
                        min(lo + step, rows),
                        args.chunk_rows,
                        args.rule,
                        fd,
                        w_dst,
                        s_dst,
                        progress,
                    )
                    for lo in range(0, rows, step)
                ]
                for f in futs:
                    stats.add(f.result())
            if stats.clamped_blocks and not args.allow_clamp:
                # The fake-quant probe (engram_fake_fp4) leaves such blocks as
                # they were; a clamped block would ship bytes it never tested.
                raise RuntimeError(
                    f"{stats.clamped_blocks} blocks need an E8M0 exponent outside "
                    "[0, 254]; rerun with --allow-clamp to clamp them"
                )
        if args.layout == "replace-shard":
            for name, meta in out.items():
                if (
                    name == "__metadata__"
                    or _TABLE.fullmatch(name)
                    or name.endswith(".engram.embed.scale")
                ):
                    continue
                s0, s1 = header[name]["data_offsets"]
                stream = RangeStream(args.source, base + s0, s1 - s0)
                pos = data0 + meta["data_offsets"][0]
                try:
                    left = s1 - s0
                    while left:
                        n = min(left, 64 << 20)
                        os.pwrite(fd, bytes(stream.read(n)), pos)
                        pos += n
                        left -= n
                finally:
                    stream.close()
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, args.output)
    print(f"done: {stats}", flush=True)
    if stats.nan_values or stats.nan_scales:
        print("WARNING: NaN source values/scales were written as 0", flush=True)
    return 0


# --------------------------------------------------------------------------
# Dry run
# --------------------------------------------------------------------------


def quant_throughput(rule: str, rows: int = 1 << 16) -> float:
    """Rows/s of fp8_to_mxfp4 on random e4m3 rows, this process's threads."""
    g = torch.Generator().manual_seed(0)
    w = torch.randint(0, 0x7E, (rows, 256), dtype=torch.uint8, generator=g)
    w |= torch.randint(0, 2, (rows, 256), dtype=torch.uint8, generator=g) << 7
    s = torch.randint(110, 130, (rows, 8), dtype=torch.uint8, generator=g)
    fp8_to_mxfp4(w[:1024], s[:1024], rule)
    t0 = time.perf_counter()
    fp8_to_mxfp4(w, s, rule)
    return rows / (time.perf_counter() - t0)


def dry_run(args) -> int:
    base, header, tables = find_tables(args.source)
    head, out = output_header(header, tables, args.layout)
    src_bytes = sum(t.rows * (t.dim + t.dim // BLOCK) for t in tables)
    out_bytes = len(head) + max(
        v["data_offsets"][1] for k, v in out.items() if k != "__metadata__"
    )
    other = (
        out_bytes
        - len(head)
        - sum(t.rows * (t.dim // 2 + t.dim // BLOCK) for t in tables)
    )
    rows = sum(t.rows for t in tables)
    print(f"source {args.source}")
    for t in tables:
        print(
            f"  layer {t.layer}: {t.weight} [{t.rows}, {t.dim}] e4m3 + "
            f"[{t.rows}, {t.dim // BLOCK}] e8m0 -> U8 [{t.rows}, {t.dim // 2}]"
        )
    print(
        f"read {src_bytes / 1e9:.2f} GB Engram (+{other / 1e9:.3f} GB other "
        f"tensors copied for {args.layout}); write {out_bytes / 1e9:.2f} GB"
    )
    rate = quant_throughput(args.rule)
    print(
        f"quantize ({args.rule}, {torch.get_num_threads()} threads): "
        f"{rate / 1e6:.2f} M rows/s -> {rows / rate / 60:.1f} min of compute"
    )
    read_s = (src_bytes + other) / (args.assume_read_gbps * 1e9)
    print(
        f"read at {args.assume_read_gbps} GB/s: {read_s / 60:.1f} min; "
        f"estimated wall ~{max(read_s, rows / rate) / 60:.1f} min (overlapped)"
    )
    return 0


# --------------------------------------------------------------------------
# Verify / offline quality
# --------------------------------------------------------------------------


def sample_rows(args, t: Table, src: str, out_path: str | None, out_hdr):
    """Random runs of ``args.run_rows`` contiguous rows, ``args.rows`` in total:
    (fp8 weight bytes, fp8 scales, mxfp4 packed, mxfp4 scales or None)."""
    rng = np.random.default_rng(args.seed)
    runs = max(1, args.rows // args.run_rows)
    # --max-rows: only the first rows (a truncated test conversion).
    limit = t.rows if args.max_rows is None else min(t.rows, args.max_rows)
    starts = (
        np.sort(rng.choice(limit // args.run_rows, size=runs, replace=False))
        * args.run_rows
    )
    dim, sdim, n = t.dim, t.dim // BLOCK, args.run_rows

    def fetch(r0):
        r0 = int(r0)
        parts = [
            read_range(src, t.w_off + r0 * dim, n * dim),
            read_range(src, t.s_off + r0 * sdim, n * sdim),
        ]
        if out_path is not None:
            obase, oh = out_hdr
            ow = obase + oh[t.weight]["data_offsets"][0]
            os_ = obase + oh[t.scale]["data_offsets"][0]
            parts += [
                read_range(out_path, ow + r0 * dim // 2, n * dim // 2),
                read_range(out_path, os_ + r0 * sdim, n * sdim),
            ]
        return parts

    t0 = time.time()
    with ThreadPoolExecutor(args.fetch_workers) as pool:
        got = list(pool.map(fetch, starts))
    print(
        f"  layer {t.layer}: fetched {runs} runs x {n} rows in "
        f"{time.time() - t0:.1f} s",
        flush=True,
    )

    def cat(i, width):
        return torch.frombuffer(
            bytearray(b"".join(g[i] for g in got)), dtype=torch.uint8
        ).view(-1, width)

    w, s = cat(0, dim), cat(1, sdim)
    if out_path is None:
        return w, s, None, None
    return w, s, cat(2, dim // 2), cat(3, sdim)


def load_wkv(src: str, header_base: int, header: dict, layer: int):
    """(W [out, in] fp32, q_weight, k_weight) of the layer's Engram projection."""

    def tensor(name):
        meta = header[name]
        s0, s1 = meta["data_offsets"]
        raw = bytearray(read_range(src, header_base + s0, s1 - s0))
        return torch.frombuffer(raw, dtype=torch.uint8), meta

    p = f"layers.{layer}.engram."
    w, wm = tensor(p + "wkv.weight")
    s, sm = tensor(p + "wkv.scale")
    out_dim, in_dim = wm["shape"]
    bo, bi = out_dim // sm["shape"][0], in_dim // sm["shape"][1]
    wf = w.view(torch.float8_e4m3fn).float().view(out_dim // bo, bo, in_dim // bi, bi)
    pw = e8m0_power(s.view(sm["shape"]))
    wf = (wf * pw[:, None, :, None]).view(out_dim, in_dim)
    q, qm = tensor(p + "q_weight")
    k, km = tensor(p + "k_weight")
    q = q.view(torch.bfloat16).view(qm["shape"]).float()
    k = k.view(torch.bfloat16).view(km["shape"]).float()
    return wf, q, k


def gate_out(x, kv, q_weight, k_weight, eps, clamp=1e-6):
    """engram_gate's torch path (fp32)."""
    hc, d = x.shape[-2:]
    key, value = kv.split([hc * d, d], dim=-1)
    key = key.unflatten(-1, (hc, d))
    weight = q_weight * k_weight
    rstd = torch.rsqrt(x.square().mean(-1) + eps) * torch.rsqrt(
        key.square().mean(-1) + eps
    )
    dot = (x * weight * key).sum(-1) * rstd * d**-0.5
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(clamp).sqrt(), dot))
    return x + gate.unsqueeze(-1) * value.unsqueeze(-2), gate


def verify(args) -> int:
    base, header, tables = find_tables(args.source)
    out_hdr = read_header(args.output) if args.output else None
    report = {"source": args.source, "output": args.output, "layers": {}}
    for t in tables:
        w, s, pk, ps = sample_rows(args, t, args.source, args.output, out_hdr)
        ref = decode_fp8(w, s)
        nan_rows = torch.isnan(ref).any(-1)
        ref = torch.where(torch.isnan(ref), 0.0, ref)
        layer = {"sampled_rows": int(w.shape[0]), "nan_rows": int(nan_rows.sum())}
        recon = {}
        for rule in ("ocp", "mse"):
            p, sn, st = fp8_to_mxfp4(w, s, rule)
            recon[rule] = decode_mxfp4(p, sn)
            layer[rule] = row_errors(ref, recon[rule])
            layer[rule]["stats"] = st.__dict__
            if pk is not None:
                layer[rule]["output_bit_exact"] = bool(
                    torch.equal(p, pk) and torch.equal(sn, ps)
                )
        if pk is not None:
            recon["output"] = decode_mxfp4(pk, ps)
            layer["output"] = row_errors(ref, recon["output"])
        if args.wkv:
            layer["wkv"] = wkv_errors(args, t, base, header, ref, recon)
        report["layers"][t.layer] = layer
        print(json.dumps({t.layer: layer}, indent=1), flush=True)
    if args.report:
        with open(args.report, "w") as f:
            json.dump(report, f, indent=1)
    return 0


def wkv_errors(args, t, base, header, ref, recon):
    """Engram output error after wkv (+ gate on a synthetic x): tokens are
    groups of n_cols sampled rows, the lookup is rounded to bf16 as the model
    does, the projection is fp32."""
    wf, q, k = load_wkv(args.source, base, header, t.layer)
    n_cols = wf.shape[1] // t.dim
    tokens = ref.shape[0] // n_cols
    g = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(ref.shape[0], generator=g)[: tokens * n_cols]
    hc, d = q.shape

    def project(rows):
        emb = rows[perm].to(torch.bfloat16).float().view(tokens, n_cols * t.dim)
        return emb @ wf.T

    kv_ref = project(ref)
    # Synthetic residual: unit-RMS Gaussian per hc copy (the real hidden state
    # is not available offline; the gate depends on it).
    x = torch.randn(tokens, hc, d, generator=g)
    out_ref, gate_ref = gate_out(x, kv_ref, q, k, args.eps)
    res = {"tokens": tokens, "n_cols": n_cols}
    for name, rows in recon.items():
        kv = project(rows)
        out, gate = gate_out(x, kv, q, k, args.eps)
        key_r, val_r = kv_ref.split([hc * d, d], -1)
        key, val = kv.split([hc * d, d], -1)
        res[name] = {
            "value": row_errors(val_r, val),
            "key": row_errors(key_r.reshape(-1, d), key.reshape(-1, d)),
            "gate_abs_err_mean": float((gate - gate_ref).abs().mean()),
            "gate_abs_err_max": float((gate - gate_ref).abs().max()),
            "gate_mean": float(gate_ref.mean()),
            # Engram's contribution: out - x = gate * value.
            "delta": row_errors((out_ref - x).reshape(-1, d), (out - x).reshape(-1, d)),
        }
    return res


# --------------------------------------------------------------------------


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--source",
        required=True,
        help="FP8 shard holding Engram tables (path or gs://)",
    )
    ap.add_argument("--output", help="MXFP4 shard (local path) to write or verify")
    ap.add_argument(
        "--layout", choices=("engram-only", "replace-shard"), default="replace-shard"
    )
    ap.add_argument(
        "--rule",
        choices=("ocp", "mse"),
        default="ocp",
        help="ocp: floor(log2 amax) - 2; mse: best of e, e+1 per block",
    )
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk-rows", type=int, default=1 << 17)
    ap.add_argument(
        "--task-rows",
        type=int,
        default=1 << 22,
        help="rows per source stream (unit of retry)",
    )
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument(
        "--allow-clamp",
        action="store_true",
        help="clamp blocks whose new exponent leaves E8M0 instead of failing",
    )
    ap.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="convert only the first N rows per table (testing)",
    )
    ap.add_argument("--progress-s", type=float, default=30.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--assume-read-gbps", type=float, default=0.5)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--rows", type=int, default=100_000)
    ap.add_argument("--run-rows", type=int, default=1024)
    ap.add_argument("--fetch-workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--wkv",
        action="store_true",
        help="with --verify: error after the wkv projection and gate",
    )
    ap.add_argument("--eps", type=float, default=1e-20, help="rms_norm_eps")
    ap.add_argument("--report", help="with --verify: write the JSON report here")
    ap.add_argument(
        "--config-out",
        help="also write the source dir's config.json with "
        "quantization_config.engram_embed_quant = mxfp4 here",
    )
    args = ap.parse_args(argv)
    if args.config_out:
        write_config(args.source, args.config_out)
    if args.dry_run:
        return dry_run(args)
    if args.verify:
        return verify(args)
    if not args.output or _is_gs(args.output):
        ap.error("--output must be a local path (upload with gcloud storage cp)")
    if args.max_rows is not None and args.layout == "replace-shard":
        ap.error("--max-rows writes a truncated table; use --layout engram-only")
    return convert(args)


if __name__ == "__main__":
    sys.exit(main())
