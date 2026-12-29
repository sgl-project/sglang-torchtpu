# SPDX-License-Identifier: Apache-2.0
"""Lossless BF16-to-BF16 gap-byteplane + zstd wire codec (TBD1 v1).

Wire format matches the miles tpu-delta sender (TBD1 v1):
  - Fixed frame header (little-endian): magic(4s) msg_type(u8) stream_id(16s)
    base_version(u32) target_version(u32) payload_len(u64).
  - MSG_SHARD payload: meta_len(u32) + UTF-8 JSON meta + raw body bytes.
  - MSG_SYNC_DONE payload: sender_rank(u32) + shard_count(u32).
  - MSG_RELAY_SHARD payload: hops_left(u16) + MSG_SHARD payload (full syncs only).
  - MSG_RELAY_DONE payload: hops_left(u16) + MSG_SYNC_DONE payload (full syncs only).
  - GAP_BP_ZSTD1 body: zstd(<IB(count, gap_bytes) + LE gap byte planes + <u2 new values).
    Carries new BF16 bit patterns (not XOR), so shard applies are idempotent and
    receivers never need a separate XOR reference snapshot.

Performance notes:
  - Optional runtime-compiled C helper (gcc -O3 -march=native) accelerates single-pass
    gap packing and scatter apply with byte-identical wire output and pure-NumPy fallback.
  - Default zstd level is -5 (TPU_DELTA_ZSTD_LEVEL overrides, e.g. 1 for tighter WAN/DCN wire).
  - POSIX sendmsg() coalesces the tiny frame header+metadata and gathers body zero-copy.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import logging
import os
import socket
import struct
import subprocess
import threading
import uuid
import zlib
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

MAGIC = b"TBD1"
MSG_SHARD = 1
MSG_SYNC_DONE = 2
MSG_RELAY_SHARD = 3
MSG_RELAY_DONE = 4
FULL_BASE_VERSION = 0xFFFFFFFF

ENCODING_UNCHANGED = 0
ENCODING_FULL_RAW = 1
ENCODING_GAP_BP_ZSTD1 = 2

HEADER_STRUCT = struct.Struct("<4sB16sIIQ")
META_LEN_STRUCT = struct.Struct("<I")
SYNC_DONE_STRUCT = struct.Struct("<II")
RELAY_HOPS_STRUCT = struct.Struct("<H")
GAP_HEADER_STRUCT = struct.Struct("<IB")
_MAX_U32 = 0xFFFFFFFF
_MAX_META_BYTES = 1 << 20
DEFAULT_MAX_PAYLOAD_BYTES = 4 << 30
DEFAULT_ZSTD_LEVEL = int(os.environ.get("TPU_DELTA_ZSTD_LEVEL") or "-5")
_CACHE_MAX_ELEMS = 16 * 1024 * 1024  # Cap thread-local scratch cache (~192 MiB/thread).

_C_SRC = r"""
#include <stdint.h>
#include <stddef.h>
#include <string.h>

static inline size_t write_gap_bytes(
    uint8_t *out_bytes,
    uint32_t count,
    uint8_t gb,
    const uint32_t *out_gaps,
    const uint16_t *out_vals
) {
    out_bytes[0] = (uint8_t)(count & 0xffu);
    out_bytes[1] = (uint8_t)((count >> 8) & 0xffu);
    out_bytes[2] = (uint8_t)((count >> 16) & 0xffu);
    out_bytes[3] = (uint8_t)((count >> 24) & 0xffu);
    out_bytes[4] = gb;
    uint8_t *p0 = out_bytes + 5;
    if (gb == 1) {
        for (uint32_t k = 0; k < count; ++k) p0[k] = (uint8_t)out_gaps[k];
    } else if (gb == 2) {
        uint8_t *p1 = p0 + count;
        for (uint32_t k = 0; k < count; ++k) {
            uint32_t g = out_gaps[k];
            p0[k] = (uint8_t)g;
            p1[k] = (uint8_t)(g >> 8);
        }
    } else if (gb == 3) {
        uint8_t *p1 = p0 + count;
        uint8_t *p2 = p1 + count;
        for (uint32_t k = 0; k < count; ++k) {
            uint32_t g = out_gaps[k];
            p0[k] = (uint8_t)g;
            p1[k] = (uint8_t)(g >> 8);
            p2[k] = (uint8_t)(g >> 16);
        }
    } else {
        uint8_t *p1 = p0 + count;
        uint8_t *p2 = p1 + count;
        uint8_t *p3 = p2 + count;
        for (uint32_t k = 0; k < count; ++k) {
            uint32_t g = out_gaps[k];
            p0[k] = (uint8_t)g;
            p1[k] = (uint8_t)(g >> 8);
            p2[k] = (uint8_t)(g >> 16);
            p3[k] = (uint8_t)(g >> 24);
        }
    }
    memcpy(p0 + (size_t)count * gb, out_vals, (size_t)count * sizeof(uint16_t));
    return 5 + (size_t)count * ((size_t)gb + 2);
}

size_t pack_gap_bp_1pass(
    const uint8_t *old_u8,
    const uint8_t *new_u8,
    size_t n,
    uint32_t *out_gaps,
    uint16_t *out_vals,
    uint8_t *out_bytes,
    uint32_t *out_count,
    uint8_t *out_gap_bytes
) {
    uint32_t count = 0;
    uint32_t prev = 0;
    uint32_t max_gap = 0;
    for (size_t i = 0; i < n; ++i) {
        uint16_t o, nv;
        memcpy(&o, old_u8 + i * 2, 2);
        memcpy(&nv, new_u8 + i * 2, 2);
        if (nv != o) {
            uint32_t g = (count == 0) ? (uint32_t)i : ((uint32_t)i - prev);
            prev = (uint32_t)i;
            if (g > max_gap) max_gap = g;
            out_gaps[count] = g;
            out_vals[count] = nv;
            count++;
        }
    }
    *out_count = count;
    if (count == 0) {
        *out_gap_bytes = 0;
        return 0;
    }
    uint8_t gb = (max_gap < 256u) ? 1 : ((max_gap < 65536u) ? 2 : ((max_gap < (1u << 24)) ? 3 : 4));
    *out_gap_bytes = gb;
    return write_gap_bytes(out_bytes, count, gb, out_gaps, out_vals);
}

int64_t apply_gap_bp(uint8_t *dst_u8, size_t nelems, const uint8_t *raw, size_t raw_len) {
    if (raw_len < 5) return -1;
    uint32_t count = (uint32_t)raw[0] | ((uint32_t)raw[1] << 8) | ((uint32_t)raw[2] << 16) | ((uint32_t)raw[3] << 24);
    uint8_t gb = raw[4];
    if (count == 0 || gb < 1 || gb > 4) return -2;
    size_t expected = 5 + (size_t)count * ((size_t)gb + 2);
    if (raw_len != expected) return -3;
    const uint8_t *p0 = raw + 5;
    const uint8_t *vp = p0 + (size_t)count * gb;
    uint64_t pos = 0;
    if (gb == 1) {
        pos = p0[0];
        if (pos >= nelems) return -4;
        memcpy(dst_u8 + pos * 2, vp, 2);
        uint32_t k = 1;
        for (; k + 4 <= count; k += 4) {
            uint32_t g0 = p0[k], g1 = p0[k + 1], g2 = p0[k + 2], g3 = p0[k + 3];
            if ((g0 == 0) | (g1 == 0) | (g2 == 0) | (g3 == 0)) return -5;
            uint64_t q0 = pos + g0;
            uint64_t q1 = q0 + g1;
            uint64_t q2 = q1 + g2;
            uint64_t q3 = q2 + g3;
            if (q3 >= nelems) return -4;
            memcpy(dst_u8 + q0 * 2, vp + (size_t)k * 2, 2);
            memcpy(dst_u8 + q1 * 2, vp + (size_t)(k + 1) * 2, 2);
            memcpy(dst_u8 + q2 * 2, vp + (size_t)(k + 2) * 2, 2);
            memcpy(dst_u8 + q3 * 2, vp + (size_t)(k + 3) * 2, 2);
            pos = q3;
        }
        for (; k < count; ++k) {
            uint32_t g = p0[k];
            if (g == 0) return -5;
            pos += g;
            if (pos >= nelems) return -4;
            memcpy(dst_u8 + pos * 2, vp + (size_t)k * 2, 2);
        }
    } else if (gb == 2) {
        const uint8_t *p1 = p0 + count;
        pos = (uint32_t)p0[0] | ((uint32_t)p1[0] << 8);
        if (pos >= nelems) return -4;
        memcpy(dst_u8 + pos * 2, vp, 2);
        uint32_t k = 1;
        for (; k + 4 <= count; k += 4) {
            uint32_t g0 = (uint32_t)p0[k] | ((uint32_t)p1[k] << 8);
            uint32_t g1 = (uint32_t)p0[k + 1] | ((uint32_t)p1[k + 1] << 8);
            uint32_t g2 = (uint32_t)p0[k + 2] | ((uint32_t)p1[k + 2] << 8);
            uint32_t g3 = (uint32_t)p0[k + 3] | ((uint32_t)p1[k + 3] << 8);
            if ((g0 == 0) | (g1 == 0) | (g2 == 0) | (g3 == 0)) return -5;
            uint64_t q0 = pos + g0;
            uint64_t q1 = q0 + g1;
            uint64_t q2 = q1 + g2;
            uint64_t q3 = q2 + g3;
            if (q3 >= nelems) return -4;
            memcpy(dst_u8 + q0 * 2, vp + (size_t)k * 2, 2);
            memcpy(dst_u8 + q1 * 2, vp + (size_t)(k + 1) * 2, 2);
            memcpy(dst_u8 + q2 * 2, vp + (size_t)(k + 2) * 2, 2);
            memcpy(dst_u8 + q3 * 2, vp + (size_t)(k + 3) * 2, 2);
            pos = q3;
        }
        for (; k < count; ++k) {
            uint32_t g = (uint32_t)p0[k] | ((uint32_t)p1[k] << 8);
            if (g == 0) return -5;
            pos += g;
            if (pos >= nelems) return -4;
            memcpy(dst_u8 + pos * 2, vp + (size_t)k * 2, 2);
        }
    } else {
        for (uint32_t k = 0; k < count; ++k) {
            uint32_t g = 0;
            for (uint8_t b = 0; b < gb; ++b) g |= ((uint32_t)p0[(size_t)b * count + k] << (8 * b));
            if (k > 0 && g == 0) return -5;
            pos += g;
            if (pos >= nelems) return -4;
            memcpy(dst_u8 + pos * 2, vp + (size_t)k * 2, 2);
        }
    }
    return (int64_t)count;
}

int64_t apply_gap_bp_strided(
    uint8_t *dst_u8,
    size_t n_rows,
    size_t row_elems,
    size_t row_stride_bytes,
    const uint8_t *raw,
    size_t raw_len
) {
    if (n_rows == 0 || row_elems == 0) {
        if (raw_len < 5) return -1;
        uint32_t count = (uint32_t)raw[0] | ((uint32_t)raw[1] << 8) | ((uint32_t)raw[2] << 16) | ((uint32_t)raw[3] << 24);
        uint8_t gb = raw[4];
        if (count == 0 || gb < 1 || gb > 4) return -2;
        if (raw_len != 5 + (size_t)count * ((size_t)gb + 2)) return -3;
        return -4;
    }
    if (n_rows == 1 || row_stride_bytes == row_elems * 2) {
        return apply_gap_bp(dst_u8, n_rows * row_elems, raw, raw_len);
    }
    if (raw_len < 5) return -1;
    uint32_t count = (uint32_t)raw[0] | ((uint32_t)raw[1] << 8) | ((uint32_t)raw[2] << 16) | ((uint32_t)raw[3] << 24);
    uint8_t gb = raw[4];
    if (count == 0 || gb < 1 || gb > 4) return -2;
    size_t expected = 5 + (size_t)count * ((size_t)gb + 2);
    if (raw_len != expected) return -3;
    const uint8_t *p0 = raw + 5;
    const uint8_t *vp = p0 + (size_t)count * gb;
    uint64_t row = 0;
    size_t col = 0;
    uint8_t *row_ptr = dst_u8;
    size_t rem = row_elems;
    for (uint32_t k = 0; k < count; ++k) {
        uint32_t g;
        if (gb == 1) {
            g = p0[k];
        } else if (gb == 2) {
            g = (uint32_t)p0[k] | ((uint32_t)p0[count + k] << 8);
        } else if (gb == 3) {
            g = (uint32_t)p0[k] | ((uint32_t)p0[count + k] << 8) | ((uint32_t)p0[(size_t)2 * count + k] << 16);
        } else {
            g = (uint32_t)p0[k] | ((uint32_t)p0[count + k] << 8) | ((uint32_t)p0[(size_t)2 * count + k] << 16) | ((uint32_t)p0[(size_t)3 * count + k] << 24);
        }
        if (k > 0 && g == 0) return -5;
        uint64_t step = g;
        if (step < rem) {
            col += (size_t)step;
            rem -= (size_t)step;
        } else {
            step -= rem;
            row += 1 + step / row_elems;
            if (row >= n_rows) return -4;
            col = (size_t)(step % row_elems);
            rem = row_elems - col;
            row_ptr = dst_u8 + row * row_stride_bytes;
        }
        memcpy(row_ptr + col * 2, vp + (size_t)k * 2, 2);
    }
    return (int64_t)count;
}

int is_equal_bytes(const uint8_t *a, const uint8_t *b, size_t n) {
    return memcmp(a, b, n) == 0 ? 1 : 0;
}
"""

_LIB_LOCK = threading.Lock()
_LIB_LOADED = False
_LIB: Any = None


def _get_c_lib():
    global _LIB_LOADED, _LIB
    if os.environ.get("TPU_DELTA_DISABLE_C_CODEC", "0") == "1":
        return None
    if _LIB_LOADED:
        return _LIB
    with _LIB_LOCK:
        if _LIB_LOADED:
            return _LIB
        try:
            digest = hashlib.sha256(_C_SRC.encode("utf-8")).hexdigest()[:12]
            base_dir = "/dev/shm" if os.path.isdir("/dev/shm") else "/tmp"
            uid = os.getuid()
            so_dir = os.path.join(base_dir, f"tpu_delta_gap_uid{uid}")
            os.makedirs(so_dir, mode=0o700, exist_ok=True)
            st = os.lstat(so_dir)
            if (
                not os.path.isdir(so_dir)
                or os.path.islink(so_dir)
                or st.st_uid != uid
                or (st.st_mode & 0o077) != 0
            ):
                logger.warning(
                    "Refusing to load/compile C codec from insecure dir %s; falling back to NumPy",
                    so_dir,
                )
                _LIB_LOADED = True
                return None
            so_path = os.path.join(so_dir, f"tpu_delta_gap_{digest}.so")
            if not os.path.exists(so_path):
                tmp_c = os.path.join(so_dir, f"tpu_delta_gap_{digest}_{os.getpid()}.c")
                tmp_so = os.path.join(
                    so_dir, f"tpu_delta_gap_{digest}_{os.getpid()}.so"
                )
                with open(tmp_c, "w", encoding="utf-8") as f:
                    f.write(_C_SRC)
                try:
                    subprocess.check_call(
                        [
                            "gcc",
                            "-O3",
                            "-march=native",
                            "-shared",
                            "-fPIC",
                            tmp_c,
                            "-o",
                            tmp_so,
                        ],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                    )
                    os.replace(tmp_so, so_path)
                finally:
                    for p in (tmp_c, tmp_so):
                        try:
                            os.unlink(p)
                        except OSError:
                            pass
            lib = ctypes.CDLL(so_path)
            lib.pack_gap_bp_1pass.restype = ctypes.c_size_t
            lib.pack_gap_bp_1pass.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint8),
            ]
            lib.apply_gap_bp.restype = ctypes.c_int64
            lib.apply_gap_bp.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
            ]
            lib.apply_gap_bp_strided.restype = ctypes.c_int64
            lib.apply_gap_bp_strided.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
            ]
            lib.is_equal_bytes.restype = ctypes.c_int
            lib.is_equal_bytes.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
            ]
            _LIB = lib
            logger.info("[tpu-delta] loaded C gap codec %s", so_path)
        except Exception as exc:
            logger.warning(
                "[tpu-delta] C gap codec unavailable (%s); falling back to pure NumPy",
                exc,
            )
            _LIB = None
        _LIB_LOADED = True
        return _LIB


def prewarm_c_codec() -> bool:
    """Compile/load the optional C gap helper ahead of the first delta step."""
    return _get_c_lib() is not None


def stream_id_to_bytes(stream_id: str) -> bytes:
    return uuid.UUID(hex=stream_id).bytes


def stream_id_from_bytes(raw: bytes) -> str:
    return uuid.UUID(bytes=raw).hex


def adler32_u32(data: Any) -> int:
    return zlib.adler32(data) & _MAX_U32


class _ZstdContextCache(threading.local):
    def __init__(self) -> None:
        self.compressors: dict[int, Any] = {}
        self.decompressor: Any = None
        self.gaps: np.ndarray | None = None
        self.vals: np.ndarray | None = None
        self.raw: np.ndarray | None = None


# Reuse zstd C contexts and bounded scratch buffers per thread.
_TLS = _ZstdContextCache()


def _require_zstandard():
    import zstandard

    return zstandard


def _get_compressor(level: int):
    cctx = _TLS.compressors.get(level)
    if cctx is None:
        cctx = _require_zstandard().ZstdCompressor(level=level)
        _TLS.compressors[level] = cctx
    return cctx


def _get_decompressor():
    if _TLS.decompressor is None:
        _TLS.decompressor = _require_zstandard().ZstdDecompressor()
    return _TLS.decompressor


def _get_gap_scratch(nelems: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if nelems <= _CACHE_MAX_ELEMS:
        if _TLS.gaps is None or _TLS.gaps.size < nelems:
            cap = min(max(nelems, 1 << 20), _CACHE_MAX_ELEMS)
            _TLS.gaps = np.empty(cap, dtype=np.uint32)
            _TLS.vals = np.empty(cap, dtype=np.uint16)
            _TLS.raw = np.empty(5 + cap * 6, dtype=np.uint8)
        return _TLS.gaps, _TLS.vals, _TLS.raw
    return (
        np.empty(nelems, dtype=np.uint32),
        np.empty(nelems, dtype=np.uint16),
        np.empty(5 + nelems * 6, dtype=np.uint8),
    )


def _check_u8_1d_contiguous(arr: np.ndarray, label: str) -> None:
    if (
        not isinstance(arr, np.ndarray)
        or arr.dtype != np.uint8
        or arr.ndim != 1
        or not arr.flags.c_contiguous
    ):
        raise ValueError(f"{label} must be a 1D C-contiguous uint8 numpy array")


def is_equal_u8(old_u8: np.ndarray, new_u8: np.ndarray) -> bool:
    """Fast byte-equality check for two 1D C-contiguous uint8 arrays (C ``memcmp`` with NumPy fallback)."""
    _check_u8_1d_contiguous(old_u8, "old_u8")
    _check_u8_1d_contiguous(new_u8, "new_u8")
    if old_u8.size != new_u8.size:
        return False
    if old_u8.size == 0:
        return True
    lib = _get_c_lib()
    if lib is not None:
        return bool(
            lib.is_equal_bytes(old_u8.ctypes.data, new_u8.ctypes.data, old_u8.size)
        )
    return bool(np.array_equal(old_u8, new_u8))


def encode_gap_byteplane_zstd(
    old_u8: np.ndarray,
    new_u8: np.ndarray,
    *,
    dtype_name: str,
    zstd_level: int | None = None,
    allow_empty_raw: bool = False,
) -> tuple[int, bytes]:
    """Encode the diff from ``old_u8`` to ``new_u8``; returns ``(encoding, body)``.

    Falls back to ``ENCODING_FULL_RAW`` for non-BF16 tensors or when compressed delta
    is not smaller than the raw bytes.
    """
    _check_u8_1d_contiguous(old_u8, "old_u8")
    _check_u8_1d_contiguous(new_u8, "new_u8")
    if old_u8.size != new_u8.size:
        raise ValueError(
            f"Mismatched shard byte sizes: old={old_u8.size} new={new_u8.size}"
        )
    nbytes = new_u8.size
    norm_dtype = dtype_name.removeprefix("torch.")
    if norm_dtype != "bfloat16" or nbytes % 2 != 0:
        if np.array_equal(old_u8, new_u8):
            return ENCODING_UNCHANGED, b""
        return ENCODING_FULL_RAW, (b"" if allow_empty_raw else new_u8.tobytes())

    nelems = nbytes // 2
    if nelems > _MAX_U32:
        raise ValueError(
            f"Shard element count {nelems} exceeds uint32 gap limit {_MAX_U32}"
        )

    level = DEFAULT_ZSTD_LEVEL if zstd_level is None else zstd_level
    lib = _get_c_lib()
    if lib is not None:
        gaps, vals, raw = _get_gap_scratch(nelems)
        cnt_c = ctypes.c_uint32()
        gb_c = ctypes.c_uint8()
        sz = lib.pack_gap_bp_1pass(
            old_u8.ctypes.data,
            new_u8.ctypes.data,
            nelems,
            gaps.ctypes.data,
            vals.ctypes.data,
            raw.ctypes.data,
            ctypes.byref(cnt_c),
            ctypes.byref(gb_c),
        )
        if cnt_c.value == 0:
            return ENCODING_UNCHANGED, b""
        compressed = _get_compressor(level).compress(memoryview(raw)[:sz])
        if len(compressed) >= nbytes:
            return ENCODING_FULL_RAW, (b"" if allow_empty_raw else new_u8.tobytes())
        return ENCODING_GAP_BP_ZSTD1, compressed

    old_u16 = old_u8.view("<u2")
    new_u16 = new_u8.view("<u2")
    changed_mask = new_u16 != old_u16
    if not np.any(changed_mask):
        return ENCODING_UNCHANGED, b""

    pos = np.flatnonzero(changed_mask).astype(np.uint32)
    vals_u16 = new_u16[changed_mask]
    gaps_np = np.empty_like(pos)
    gaps_np[0] = pos[0]
    if pos.size > 1:
        gaps_np[1:] = pos[1:] - pos[:-1]

    max_gap = int(gaps_np.max())
    gap_bytes = (
        1
        if max_gap < 256
        else (2 if max_gap < 65536 else (3 if max_gap < (1 << 24) else 4))
    )
    raw_gap = gaps_np.astype("<u4").view(np.uint8).reshape(-1, 4)
    planes = np.concatenate([raw_gap[:, b] for b in range(gap_bytes)])
    packed = (
        GAP_HEADER_STRUCT.pack(int(pos.size), gap_bytes)
        + planes.tobytes()
        + vals_u16.astype("<u2").tobytes()
    )

    compressed = _get_compressor(level).compress(packed)
    if len(compressed) >= nbytes:
        return ENCODING_FULL_RAW, (b"" if allow_empty_raw else new_u8.tobytes())
    return ENCODING_GAP_BP_ZSTD1, compressed


def decompress_gap_byteplane_zstd(
    body: bytes | memoryview,
    expected_nbytes: int,
    dtype_name: str,
) -> tuple[bytes, int, int, int]:
    """Decompress and header-validate a ``GAP_BP_ZSTD1`` body without touching the destination tensor.

    Returns ``(raw, nelems, count, gap_bytes)`` so callers can run zstd decompression outside per-tensor locks.
    """
    norm_dtype = dtype_name.removeprefix("torch.")
    if norm_dtype != "bfloat16" or expected_nbytes % 2 != 0:
        raise ValueError(
            f"GAP_BP_ZSTD1 requires bfloat16 even-byte shard, got dtype={dtype_name!r} bytes={expected_nbytes}"
        )
    nelems = expected_nbytes // 2
    if nelems > _MAX_U32:
        raise ValueError(
            f"Shard element count {nelems} exceeds uint32 gap limit {_MAX_U32}"
        )

    max_output_size = GAP_HEADER_STRUCT.size + nelems * 6
    zstd = _require_zstandard()
    params = zstd.get_frame_parameters(body)
    # Require embedded content size so python-zstandard validates exact size, truncation, and trailing bytes.
    if params.content_size == zstd.CONTENTSIZE_UNKNOWN:
        raise ValueError("GAP_BP_ZSTD1 frame must embed content size")
    if params.content_size > max_output_size:
        raise ValueError(
            f"GAP_BP_ZSTD1 decompressed size {params.content_size} exceeds limit {max_output_size}"
        )
    raw = _get_decompressor().decompress(body, allow_extra_data=False)

    if len(raw) < GAP_HEADER_STRUCT.size:
        raise ValueError(f"Truncated GAP_BP_ZSTD1 header: {len(raw)} bytes")
    count, gap_bytes = GAP_HEADER_STRUCT.unpack_from(raw, 0)
    if count == 0 or not 1 <= gap_bytes <= 4:
        raise ValueError(
            f"Invalid GAP_BP_ZSTD1 header: count={count} gap_bytes={gap_bytes}"
        )
    expected_len = GAP_HEADER_STRUCT.size + count * (gap_bytes + 2)
    if len(raw) != expected_len:
        raise ValueError(
            f"GAP_BP_ZSTD1 length mismatch: got {len(raw)}, expected {expected_len}"
        )
    return raw, nelems, count, gap_bytes


def _raise_gap_apply_error(rc: int, raw_bytes: bytes, nelems: int) -> None:
    if rc == -1:
        raise ValueError(f"Truncated GAP_BP_ZSTD1 header: {len(raw_bytes)} bytes")
    if rc == -2:
        hdr_count, hdr_gap_bytes = GAP_HEADER_STRUCT.unpack_from(raw_bytes, 0)
        raise ValueError(
            f"Invalid GAP_BP_ZSTD1 header: count={hdr_count} gap_bytes={hdr_gap_bytes}"
        )
    if rc == -3:
        hdr_count, hdr_gap_bytes = GAP_HEADER_STRUCT.unpack_from(raw_bytes, 0)
        expected_len = GAP_HEADER_STRUCT.size + hdr_count * (hdr_gap_bytes + 2)
        raise ValueError(
            f"GAP_BP_ZSTD1 length mismatch: got {len(raw_bytes)}, expected {expected_len}"
        )
    if rc == -4:
        raise ValueError(f"GAP_BP_ZSTD1 index out of bounds for {nelems} elements")
    if rc == -5:
        raise ValueError("GAP_BP_ZSTD1 contains non-monotonic zero gap")
    raise ValueError(
        f"GAP_BP_ZSTD1 C apply failed with code {rc} (raw_len={len(raw_bytes)}, nelems={nelems})"
    )


def apply_gap_bp_raw_strided(
    base_ptr: int,
    n_rows: int,
    row_elems: int,
    row_stride_bytes: int,
    raw: bytes | bytearray | memoryview,
) -> int | None:
    """Apply an already-decompressed ``GAP_BP_ZSTD1`` buffer in-place into a row-strided BF16 buffer.

    Returns applied element count, or ``None`` if the C helper is unavailable.
    """
    nelems = n_rows * row_elems
    if nelems > _MAX_U32:
        raise ValueError(
            f"Shard element count {nelems} exceeds uint32 gap limit {_MAX_U32}"
        )
    if n_rows > 1 and row_stride_bytes < row_elems * 2:
        raise ValueError(
            f"Strided row_stride_bytes={row_stride_bytes} smaller than row bytes {row_elems * 2}"
        )
    lib = _get_c_lib()
    if lib is None:
        return None
    raw_bytes = raw if isinstance(raw, bytes) else memoryview(raw).tobytes()
    rc = int(
        lib.apply_gap_bp_strided(
            base_ptr, n_rows, row_elems, row_stride_bytes, raw_bytes, len(raw_bytes)
        )
    )
    if rc <= 0:
        _raise_gap_apply_error(rc, raw_bytes, nelems)
    return rc


def apply_gap_bp_raw(
    dst_u8: np.ndarray,
    raw: bytes | bytearray | memoryview,
    *,
    count: int | None = None,
    gap_bytes: int | None = None,
) -> int:
    """Apply an already-decompressed ``GAP_BP_ZSTD1`` buffer into ``dst_u8``."""
    _check_u8_1d_contiguous(dst_u8, "dst_u8")
    if dst_u8.size % 2 != 0:
        raise ValueError(
            f"GAP_BP_ZSTD1 requires even-byte shard, got bytes={dst_u8.size}"
        )
    nelems = dst_u8.size // 2
    if nelems > _MAX_U32:
        raise ValueError(
            f"Shard element count {nelems} exceeds uint32 gap limit {_MAX_U32}"
        )

    lib = _get_c_lib()
    if lib is not None:
        raw_bytes = raw if isinstance(raw, bytes) else memoryview(raw).tobytes()
        rc = int(
            lib.apply_gap_bp(dst_u8.ctypes.data, nelems, raw_bytes, len(raw_bytes))
        )
        if rc <= 0:
            _raise_gap_apply_error(rc, raw_bytes, nelems)
        return rc

    if count is None or gap_bytes is None:
        if len(raw) < GAP_HEADER_STRUCT.size:
            raise ValueError(f"Truncated GAP_BP_ZSTD1 header: {len(raw)} bytes")
        count, gap_bytes = GAP_HEADER_STRUCT.unpack_from(raw, 0)
        if count == 0 or not 1 <= gap_bytes <= 4:
            raise ValueError(
                f"Invalid GAP_BP_ZSTD1 header: count={count} gap_bytes={gap_bytes}"
            )
        expected_len = GAP_HEADER_STRUCT.size + count * (gap_bytes + 2)
        if len(raw) != expected_len:
            raise ValueError(
                f"GAP_BP_ZSTD1 length mismatch: got {len(raw)}, expected {expected_len}"
            )

    dst_u16 = dst_u8.view("<u2")
    planes_end = GAP_HEADER_STRUCT.size + count * gap_bytes
    planes = np.frombuffer(
        raw, dtype=np.uint8, count=count * gap_bytes, offset=GAP_HEADER_STRUCT.size
    ).reshape(gap_bytes, count)
    raw_gap = np.zeros((count, 4), dtype=np.uint8)
    for b in range(gap_bytes):
        raw_gap[:, b] = planes[b]
    gaps = raw_gap.view("<u4").reshape(-1)
    if count > 1 and np.any(gaps[1:] == 0):
        raise ValueError("GAP_BP_ZSTD1 contains non-monotonic zero gap")

    # Accumulate in uint64 to reject wrap-around corruption before indexing.
    pos = np.cumsum(gaps, dtype=np.uint64)
    if int(pos[-1]) >= nelems:
        raise ValueError(
            f"GAP_BP_ZSTD1 index {int(pos[-1])} out of bounds for {nelems} elements"
        )
    vals = np.frombuffer(raw, dtype="<u2", count=count, offset=planes_end)
    dst_u16[pos] = vals
    return count


def apply_gap_byteplane_zstd(
    dst_u8: np.ndarray,
    body: bytes | memoryview,
    *,
    dtype_name: str,
) -> int:
    """Decompress ``GAP_BP_ZSTD1`` body and overwrite changed BF16 elements in ``dst_u8``."""
    _check_u8_1d_contiguous(dst_u8, "dst_u8")
    raw, _nelems, count, gap_bytes = decompress_gap_byteplane_zstd(
        body, dst_u8.size, dtype_name
    )
    return apply_gap_bp_raw(dst_u8, raw, count=count, gap_bytes=gap_bytes)


def encode_shard_header(meta: dict[str, Any], *, prefix: bytes = b"") -> bytes:
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    return prefix + META_LEN_STRUCT.pack(len(meta_bytes)) + meta_bytes


def encode_shard_payload(
    meta: dict[str, Any], body: bytes, *, prefix: bytes = b""
) -> bytes:
    return encode_shard_header(meta, prefix=prefix) + body


def decode_shard_payload(
    payload: memoryview | bytes,
) -> tuple[dict[str, Any], memoryview]:
    view = memoryview(payload)
    if len(view) < META_LEN_STRUCT.size:
        raise ValueError(f"Truncated shard metadata length: {len(view)} bytes")
    (meta_len,) = META_LEN_STRUCT.unpack_from(view, 0)
    if meta_len > _MAX_META_BYTES or META_LEN_STRUCT.size + meta_len > len(view):
        raise ValueError(
            f"Invalid shard metadata length {meta_len} for payload of {len(view)} bytes"
        )
    meta_end = META_LEN_STRUCT.size + meta_len
    meta = json.loads(view[META_LEN_STRUCT.size : meta_end].tobytes().decode("utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(
            f"Shard metadata must be a JSON object, got {type(meta).__name__}"
        )
    return meta, view[meta_end:]


def _send_all_iov(sock: socket.socket, bufs: list[memoryview]) -> None:
    idx = 0
    while idx < len(bufs):
        n = sock.sendmsg(bufs[idx:])
        if n == 0:
            raise ConnectionError("socket connection broken during sendmsg")
        while idx < len(bufs) and n >= bufs[idx].nbytes:
            n -= bufs[idx].nbytes
            idx += 1
        if idx < len(bufs) and n > 0:
            bufs[idx] = bufs[idx][n:]


def pack_frame_prefix(
    *,
    msg_type: int,
    stream_id_bytes: bytes,
    base_version: int,
    target_version: int,
    payload: bytes | bytearray | memoryview,
    body_len: int = 0,
) -> tuple[bytes, memoryview | None]:
    """Prepack the TBD1 header (coalescing small payloads <= 4096 bytes) for multi-target fanout."""
    payload_len = payload.nbytes if isinstance(payload, memoryview) else len(payload)
    header = HEADER_STRUCT.pack(
        MAGIC,
        msg_type,
        stream_id_bytes,
        base_version,
        target_version,
        payload_len + body_len,
    )
    if payload_len and payload_len <= 4096:
        head_meta = header + (
            payload.tobytes() if isinstance(payload, memoryview) else bytes(payload)
        )
        return head_meta, None
    return header, (memoryview(payload) if payload_len else None)


def write_frame_prepacked(
    sock: socket.socket,
    head: bytes,
    payload_view: memoryview | None = None,
    body: bytes | bytearray | memoryview = b"",
) -> None:
    """Send a frame prepared by ``pack_frame_prefix`` without rebuilding header+meta per socket."""
    body_len = body.nbytes if isinstance(body, memoryview) else len(body)
    if hasattr(sock, "sendmsg"):
        bufs = [memoryview(head)]
        if payload_view is not None and payload_view.nbytes:
            bufs.append(payload_view)
        if body_len:
            bufs.append(memoryview(body))
        _send_all_iov(sock, bufs)
        return
    sock.sendall(head)
    if payload_view is not None and payload_view.nbytes:
        sock.sendall(payload_view)
    if body_len:
        sock.sendall(body)


def write_frame(
    sock: socket.socket,
    *,
    msg_type: int,
    stream_id_bytes: bytes,
    base_version: int,
    target_version: int,
    payload: bytes | bytearray | memoryview,
    body: bytes | bytearray | memoryview = b"",
) -> None:
    body_len = body.nbytes if isinstance(body, memoryview) else len(body)
    head, payload_view = pack_frame_prefix(
        msg_type=msg_type,
        stream_id_bytes=stream_id_bytes,
        base_version=base_version,
        target_version=target_version,
        payload=payload,
        body_len=body_len,
    )
    write_frame_prepacked(sock, head, payload_view, body)


def read_exact_into(sock: socket.socket, buf: bytearray) -> bool:
    """Read exactly ``len(buf)`` bytes into ``buf``. Returns False on clean EOF at offset 0."""
    view = memoryview(buf)
    offset = 0
    total = len(buf)
    while offset < total:
        n = sock.recv_into(view[offset:])
        if n == 0:
            if offset == 0:
                return False
            raise EOFError(f"Unexpected EOF after {offset}/{total} bytes")
        offset += n
    return True


def read_frame(
    sock: socket.socket,
    *,
    max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
) -> tuple[int, str, int, int, bytearray] | None:
    header_buf = bytearray(HEADER_STRUCT.size)
    if not read_exact_into(sock, header_buf):
        return None
    magic, msg_type, stream_raw, base_version, target_version, payload_len = (
        HEADER_STRUCT.unpack(header_buf)
    )
    if magic != MAGIC:
        raise ValueError(f"Bad frame magic {magic!r}, expected {MAGIC!r}")
    if payload_len > max_payload_bytes:
        raise ValueError(
            f"TBD1 frame payload_len {payload_len} exceeds max_payload_bytes {max_payload_bytes}"
        )
    payload = bytearray(payload_len)
    if payload_len and not read_exact_into(sock, payload):
        raise EOFError(f"Unexpected EOF reading payload of {payload_len} bytes")
    return (
        msg_type,
        stream_id_from_bytes(stream_raw),
        base_version,
        target_version,
        payload,
    )
