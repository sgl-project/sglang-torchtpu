# SPDX-License-Identifier: Apache-2.0
"""Host-mirror BF16-to-BF16 gap-byteplane delta weight receiver for sglang-torchtpu.

Each TP/EP rank keeps an exact HF/EP-sharded mirror of its received tensors in host DRAM,
runs a daemon TCP listener that decodes incoming TBD1 frames directly into that mirror,
verifies ``(stream_id, base_version)`` and per-slice Adler-32 checksums, and returns only
dirty tensors (H2D) to SGLang's existing online weight loader.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import math
import os
import queue
import re
import socket
import socketserver
import threading
import time
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from sglang_tpu.host_upload import get_batch_transfer
from sglang_tpu.rl.weight_sync.gap_byteplane import (
    _MAX_META_BYTES,
    _MAX_U32,
    ENCODING_FULL_RAW,
    ENCODING_GAP_BP_ZSTD1,
    FULL_BASE_VERSION,
    META_LEN_STRUCT,
    MSG_RELAY_DONE,
    MSG_RELAY_SHARD,
    MSG_SHARD,
    MSG_SYNC_DONE,
    RELAY_HOPS_STRUCT,
    SYNC_DONE_STRUCT,
    adler32_u32,
    apply_gap_bp_raw,
    apply_gap_bp_raw_strided,
    apply_gap_byteplane_zstd,
    decode_shard_payload,
    decompress_gap_byteplane_zstd,
    encode_shard_header,
    prewarm_c_codec,
    read_frame,
    stream_id_from_bytes,
    stream_id_to_bytes,
    write_frame,
)
from sglang_tpu.rl.weight_sync.tpu_sync_receiver import (
    DEFAULT_TRANSFER_TIMEOUT_S,
    ReceiveSpec,
    _accepts_grouped_expert_keys,
    agree_across_tp,
    build_receive_spec,
    unroll_grouped_expert,
)

logger = logging.getLogger(__name__)

# Cap transient HBM during install() independent of model size (matches layer boundaries when possible).
DEFAULT_H2D_CHUNK_BYTES = 4 << 30
_LAYER_INDEX_RE = re.compile(r"\.layers\.(\d+)\.")
_RELAY_CONNECT_TIMEOUT_S = 5.0


_RAW_ELIGIBLE_DTYPES = (
    torch.bfloat16,
    torch.float16,
    torch.float32,
    torch.float64,
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.int32,
    torch.int64,
)
_BIT_VIEW_DTYPE = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
_WS3D_ELIGIBLE_DTYPES = (torch.bfloat16, torch.float32)
# Keep small (<1 MiB) local tensors in separate ws3d chunks so small-only updates (e.g.
# grad_norm=0 with only norms/biases dirty) skip multi-GiB expert ws3d chunks completely.
_WS3D_SMALL_MAX_BYTES = 1 << 20
EXPERT_LAYOUT_ROW_MAJOR = "row_major"
EXPERT_LAYOUT_TILED = "tiled_8x128_2x1"
_EXPECTED_TILED_LAYOUT = ([2, 1, 0], [[8, 128], [2, 1]], 0)
_PRETILED_DMA_MAX_INFLIGHT_BYTES = 1 << 30
_PRETILED_DMA_CHUNK_BYTES = 64 << 20
_PACKED_SLAB_DTYPES = (torch.bfloat16, torch.float32)
# 64-byte offset alignment avoids cache-line false sharing between concurrent _TensorGate writers.
_PACKED_ALIGN_BYTES = 64
# Pad slab tail to 4 KiB (2048 BF16 / 1024 FP32 elems) for 1D raw_transfer tile compatibility.
_PACKED_RAW_PAD_BYTES = 4096


def _align_up(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


def _is_pretiled_expert_eligible(spec: ReceiveSpec) -> bool:
    """Return True if a grouped BF16 3D expert tensor matches unpadded T(8,128)(2,1) transfer."""
    return (
        spec.first_expert is not None
        and not spec.gather_on_tp
        and spec.dtype == torch.bfloat16
        and len(spec.local_shape) == 3
        and all(d > 0 for d in spec.local_shape)
        and spec.local_shape[1] % 128 == 0
        and spec.local_shape[2] % 128 == 0
    )


def _get_raw_transfer():
    from tpu_sync.api.torch import raw_transfer

    return raw_transfer


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0") == "1"


def _parse_raw_h2d_mode() -> int:
    raw = os.environ.get("TPU_DELTA_RAW_H2D", "0").strip() or "0"
    if raw not in ("0", "1", "2", "3"):
        raise ValueError(f"TPU_DELTA_RAW_H2D must be 0, 1, 2, or 3, got {raw!r}")
    return int(raw)


def _parse_ws_chunk_bytes() -> int:
    raw = os.environ.get("TPU_DELTA_WS_CHUNK_BYTES", "").strip()
    if not raw:
        return DEFAULT_H2D_CHUNK_BYTES
    val = int(raw)
    if val <= 0:
        raise ValueError(f"TPU_DELTA_WS_CHUNK_BYTES must be positive, got {raw!r}")
    return val


def _is_raw_eligible(spec: ReceiveSpec) -> bool:
    if spec.dtype not in _RAW_ELIGIBLE_DTYPES or not spec.local_shape:
        return False
    nbytes = int(torch.Size(spec.local_shape).numel()) * spec.dtype.itemsize
    return nbytes > 0 and nbytes % 4 == 0


def _is_ws3d_eligible(spec: ReceiveSpec) -> bool:
    """Return True if a local non-gathered tensor can use native 1D-3D WeightSynchronizer H2D."""
    if spec.gather_on_tp or spec.dtype not in _WS3D_ELIGIBLE_DTYPES:
        return False
    # UnpackTorchTensor requires dim >= 1 and size(0) > 0; keep 1D-3D native BF16/FP32 tensors.
    if not (1 <= len(spec.local_shape) <= 3):
        return False
    return all(d > 0 for d in spec.local_shape)


def _make_ws3d_probe_tensor(dtype: torch.dtype) -> torch.Tensor:
    """Create a deterministic finite 3D probe exercising non-tile-multiple padding."""
    shape = (3, 9, 130)
    numel = 3 * 9 * 130
    raw = torch.arange(numel, dtype=torch.int64) * 37 + 0x1234
    if dtype == torch.bfloat16:
        probe = ((raw & 0x7EFF) | 0x0080).to(torch.int16).view(torch.bfloat16)
    elif dtype == torch.float32:
        probe = ((raw & 0x7EFFFFFF) | 0x00800000).to(torch.int32).view(torch.float32)
    else:
        raise ValueError(f"Unsupported ws3d probe dtype: {dtype}")
    return probe.view(shape).contiguous()


@dataclass
class _WsChunk:
    ws: Any
    names: list[str]
    name_set: set[str]
    total_bytes: int


def _physical_words(tensor: torch.Tensor, layout_api: Any = None) -> int:
    """Return physical int32 word count for a materialized linear 1D TPU buffer."""
    if layout_api is None:
        layout_api = torch.tpu
    layout = layout_api.get_device_layout_if_materialized(tensor)
    if layout is None:
        raise RuntimeError("tpu-delta raw DMA requires a materialized int32 buffer")
    order, tiles, element_bits = layout
    if list(order) != [0] or element_bits not in (0, 32):
        raise NotImplementedError(f"Unsupported raw int32 layout: {layout}")
    words = int(tensor.numel())
    for tile in tiles:
        if len(tile) != 1 or tile[0] <= 0:
            raise NotImplementedError(f"Unsupported raw 1-D tile: {layout}")
        words = -(-words // tile[0]) * tile[0]
    return words


def _make_probe_tensor(
    dtype: torch.dtype, num_words: int = 1025
) -> tuple[torch.Tensor, int]:
    """Create a deterministic finite non-power-of-2 probe exercising padding."""
    if dtype.itemsize == 8 and num_words % 2 != 0:
        num_words += 1
    numel = (num_words * 4) // dtype.itemsize
    raw = torch.arange(numel, dtype=torch.int64) * 37 + 0x1234
    if dtype == torch.bfloat16:
        probe = ((raw & 0x7EFF) | 0x0080).to(torch.int16).view(torch.bfloat16)
        shape: tuple[int, ...] = (2, numel // 2) if numel % 2 == 0 else (numel,)
    elif dtype == torch.float16:
        probe = ((raw & 0x77FF) | 0x0400).to(torch.int16).view(torch.float16)
        shape = (2, numel // 2) if numel % 2 == 0 else (numel,)
    elif dtype == torch.float32:
        probe = ((raw & 0x7EFFFFFF) | 0x00800000).to(torch.int32).view(torch.float32)
        shape = (5, numel // 5) if numel % 5 == 0 else (numel,)
    elif dtype == torch.float64:
        probe = ((raw & 0x7FDFFFFFFFFFFFFF) | 0x0010000000000000).view(torch.float64)
        shape = (numel,)
    else:
        probe = raw.to(dtype)
        shape = (numel,)
    return probe.view(shape).contiguous(), num_words


def _parse_host_port(addr: str) -> tuple[str, int]:
    """Parse ``host:port`` or ``[ipv6]:port`` with strict decimal port bounds."""
    if not isinstance(addr, str) or ":" not in addr:
        raise ValueError(f"Invalid relay_next_addr={addr!r}")
    if addr.startswith("["):
        end_bracket = addr.find("]:")
        if end_bracket < 0:
            raise ValueError(f"Invalid relay_next_addr={addr!r}")
        host = addr[1:end_bracket]
        port_s = addr[end_bracket + 2 :]
    else:
        host, port_s = addr.rsplit(":", 1)
        if ":" in host:
            raise ValueError(f"Invalid relay_next_addr={addr!r}")
    if (
        not host
        or host.strip() != host
        or any(ch.isspace() or ch in "[]" for ch in host)
    ):
        raise ValueError(f"Invalid relay_next_addr host in {addr!r}")
    if not port_s.isascii() or not port_s.isdigit():
        raise ValueError(f"Invalid relay_next_addr port in {addr!r}")
    port = int(port_s)
    if not 1 <= port <= 65535:
        raise ValueError(f"Invalid relay_next_addr port in {addr!r}")
    return host, port


def _format_host_port(host: str, port: int) -> str:
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


def _canonical_host(host: str) -> str:
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        return host


def _tensor_nbytes(spec: ReceiveSpec) -> int:
    shape = spec.global_shape if spec.gather_on_tp else spec.local_shape
    return int(torch.Size(shape).numel()) * spec.dtype.itemsize


def _split_h2d_chunks(
    dirty_names: list[str],
    specs: Mapping[str, ReceiveSpec],
    max_chunk_bytes: int,
) -> list[list[str]]:
    """Group dirty tensors by layer index into chunks bounded by ``max_chunk_bytes``.

    Non-layer tensors (embeddings, lm_head, final norm) stay together first. If a single
    layer alone exceeds ``max_chunk_bytes``, split it along tensor boundaries so peak
    transient HBM stays bounded by ``max(max_chunk_bytes, max_single_tensor_bytes)``.
    """
    if not dirty_names:
        return []
    by_layer: dict[int, list[str]] = {}
    for name in dirty_names:
        match = _LAYER_INDEX_RE.search(name)
        layer_idx = int(match.group(1)) if match is not None else -1
        by_layer.setdefault(layer_idx, []).append(name)

    chunks: list[list[str]] = []
    current: list[str] = []
    current_bytes = 0
    for layer_idx in sorted(by_layer):
        unit = by_layer[layer_idx]
        unit_bytes = sum(_tensor_nbytes(specs[name]) for name in unit)
        if unit_bytes > max_chunk_bytes:
            if current:
                chunks.append(current)
                current, current_bytes = [], 0
            for name in unit:
                nbytes = _tensor_nbytes(specs[name])
                if current and current_bytes + nbytes > max_chunk_bytes:
                    chunks.append(current)
                    current, current_bytes = [], 0
                current.append(name)
                current_bytes += nbytes
            if current:
                chunks.append(current)
                current, current_bytes = [], 0
            continue
        if current and current_bytes + unit_bytes > max_chunk_bytes:
            chunks.append(current)
            current, current_bytes = [], 0
        current.extend(unit)
        current_bytes += unit_bytes
    if current:
        chunks.append(current)
    return chunks


class _SliceCoverage:
    """Tracks exact non-overlapping coverage of one tensor during a full re-anchor sync."""

    def __init__(self, shape: list[int]) -> None:
        self._shape = tuple(shape)
        self._total = int(torch.Size(shape).numel())
        self._full = False
        self._dim: int | None = None
        self._intervals: list[tuple[int, int]] = []

    def check_can_mark(self, dst_slice: tuple[int, int, int] | None) -> None:
        if dst_slice is None:
            if self._full or self._intervals:
                raise ValueError(
                    "Duplicate full/partial slice received during full sync"
                )
            return
        dim, start, length = dst_slice
        if self._full:
            raise ValueError("Received partial slice after full slice during full sync")
        if self._dim is not None and self._dim != dim:
            raise ValueError(
                f"Mixed shard dims ({self._dim} vs {dim}) received during full sync"
            )
        new_lo, new_hi = start, start + length
        for lo, hi in self._intervals:
            if new_lo < hi and lo < new_hi:
                raise ValueError(
                    f"Overlapping slice [{new_lo}, {new_hi}) conflicts with [{lo}, {hi}) during full sync"
                )

    def mark(self, dst_slice: tuple[int, int, int] | None) -> None:
        self.check_can_mark(dst_slice)
        if dst_slice is None:
            self._full = True
            return
        dim, start, length = dst_slice
        self._dim = dim
        self._intervals.append((start, start + length))

    def is_complete(self) -> bool:
        if self._total == 0 or self._full:
            return True
        if self._dim is None:
            return False
        dim_size = self._shape[self._dim]
        cursor = 0
        for lo, hi in sorted(self._intervals):
            if lo != cursor:
                return False
            cursor = hi
        return cursor == dim_size


@dataclass(frozen=True)
class _RelayShard:
    active: _ActiveSync
    next_hops: int
    name: str
    dst_slice: tuple[int, int, int] | None
    meta: dict[str, Any]


@dataclass(frozen=True)
class _RelayDone:
    active: _ActiveSync
    next_hops: int
    done_bytes: bytes


@dataclass
class _ActiveSync:
    stream_id: str
    stream_bytes: bytes
    base_version: int
    target_version: int
    is_full: bool
    expected_senders: set[int]
    done_senders: dict[int, int] = field(default_factory=dict)
    shards_received: int = 0
    dirty_names: set[str] = field(default_factory=set)
    coverage: dict[str, _SliceCoverage] = field(default_factory=dict)
    wire_bytes: int = 0
    decode_s: float = 0.0
    lock_wait_s: float = 0.0
    verify_s: float = 0.0
    mirror_mutated: bool = False
    prof: bool = False
    decode_unlock: bool = False
    relay_next_addr: str | None = None
    relay_mode: bool | None = None
    relay_pending: int = 0
    error: BaseException | None = None


class _TensorGate:
    """Per-tensor concurrency gate protected by ``TpuDeltaReceiver._cond``.

    Allows disjoint same-dim slice writes from the same ``_ActiveSync`` to run in
    parallel while keeping stale timed-out writers, overlapping slices, and relay
    readers mutually exclusive.
    """

    __slots__ = ("owner", "exclusive", "ranges")

    def __init__(self) -> None:
        self.owner: _ActiveSync | None = None
        self.exclusive: bool = False
        self.ranges: list[tuple[int, int, int] | None] = []


def _ranges_conflict(
    a: tuple[int, int, int] | None,
    b: tuple[int, int, int] | None,
) -> bool:
    if a is None or b is None:
        return True
    if a[0] != b[0]:
        return True
    return a[1] < b[1] + b[2] and b[1] < a[1] + a[2]


def _dst_bf16_strided_args(dst: torch.Tensor) -> tuple[int, int, int, int] | None:
    """Return ``(base_ptr, n_rows, row_elems, row_stride_bytes)`` for in-place strided BF16 apply."""
    if dst.dtype != torch.bfloat16 or dst.numel() == 0:
        return None
    if dst.ndim == 2 and dst.stride(1) == 1 and dst.stride(0) >= dst.shape[1]:
        return (
            dst.data_ptr(),
            int(dst.shape[0]),
            int(dst.shape[1]),
            int(dst.stride(0)) * 2,
        )
    if (
        dst.ndim == 3
        and dst.stride(2) == 1
        and dst.stride(1) == dst.shape[2]
        and dst.stride(0) >= dst.shape[1] * dst.shape[2]
    ):
        return (
            dst.data_ptr(),
            int(dst.shape[0]),
            int(dst.shape[1]) * int(dst.shape[2]),
            int(dst.stride(0)) * 2,
        )
    return None


class _ThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 4096


class TpuDeltaReceiver:
    """Per-rank TBD1 host-DRAM mirror receiver owned by PluginWeightUpdateContext."""

    def __init__(
        self,
        *,
        model: torch.nn.Module,
        controller_address: str,
        job_name: str,
        stream_id: str,
        weight_shapes: Mapping[str, list[int]],
        weight_dtypes: Mapping[str, str],
        tp_size: int,
        tp_rank: int,
        ep_size: int,
        ep_rank: int,
        bind_ip: str,
        tp_device_group: Any = None,
        tp_cpu_group: Any = None,
        tp_shard_non_expert: bool = False,
        transfer_timeout_s: float = DEFAULT_TRANSFER_TIMEOUT_S,
        register_with_controller: bool = True,
        pretiled_experts: bool = False,
        pretiled_targets: Mapping[str, tuple[Any, str, bool]] | None = None,
        pretiled_safety_fn: Callable[..., bool] | None = None,
    ) -> None:
        if not isinstance(tp_shard_non_expert, bool):
            raise ValueError(
                f"tp_shard_non_expert must be a bool, got {tp_shard_non_expert!r}"
            )
        if (
            isinstance(transfer_timeout_s, bool)
            or not isinstance(transfer_timeout_s, (int, float))
            or not math.isfinite(transfer_timeout_s)
            or transfer_timeout_s <= 0
        ):
            raise ValueError(
                f"transfer_timeout_s must be a finite positive number, got {transfer_timeout_s!r}"
            )
        self._device = next(model.parameters()).device
        self._job_name = job_name
        self._stream_id: str | None = stream_id
        self._committed_version: int | None = None
        self._tp_size = tp_size
        self._tp_rank = tp_rank
        self._ep_size = ep_size
        self._ep_rank = ep_rank
        self._tp_device_group = tp_device_group
        self._tp_cpu_group = tp_cpu_group
        self._tp_shard_non_expert = bool(tp_shard_non_expert and tp_size > 1)
        self._transfer_timeout_s = float(transfer_timeout_s)
        if not isinstance(pretiled_experts, bool):
            raise ValueError(
                f"pretiled_experts must be a bool, got {pretiled_experts!r}"
            )
        self._pretiled_experts = pretiled_experts
        self._expert_layout = (
            EXPERT_LAYOUT_TILED if pretiled_experts else EXPERT_LAYOUT_ROW_MAJOR
        )
        self._pretiled_targets: dict[str, tuple[Any, str, bool]] = (
            dict(pretiled_targets) if pretiled_targets else {}
        )
        self._pretiled_safety_fn = pretiled_safety_fn
        self._pretiled_names: set[str] = set()

        names = sorted(weight_shapes)
        unroll_grouped_experts = not _accepts_grouped_expert_keys(model)
        self._specs: dict[str, ReceiveSpec] = {
            name: build_receive_spec(
                name,
                list(weight_shapes[name]),
                weight_dtypes[name],
                ep_size=ep_size,
                ep_rank=ep_rank,
                tp_size=tp_size if self._tp_shard_non_expert else 1,
                tp_rank=tp_rank if self._tp_shard_non_expert else 0,
                unroll_grouped_experts=unroll_grouped_experts,
            )
            for name in names
        }
        self._tp_gathered_count = sum(s.gather_on_tp for s in self._specs.values())
        if self._tp_gathered_count and (
            self._tp_device_group is None or self._tp_cpu_group is None
        ):
            raise ValueError(
                "TP-sharded tpu-delta receive requires both tp_device_group and tp_cpu_group"
            )
        max_shard_bytes = max(
            (
                torch.Size(s.local_shape).numel() * s.dtype.itemsize
                for s in self._specs.values()
            ),
            default=0,
        )
        self._max_payload_bytes = (
            max_shard_bytes
            + _MAX_META_BYTES
            + META_LEN_STRUCT.size
            + RELAY_HOPS_STRUCT.size
        )
        prewarm_c_codec()
        use_pinned = self._device.type != "cpu"
        if bind_ip.startswith("[") and bind_ip.endswith("]"):
            bind_host = bind_ip[1:-1]
        else:
            bind_host = bind_ip
        if not bind_host or any(ch.isspace() or ch in "[]" for ch in bind_host):
            raise ValueError(f"Invalid bind_ip={bind_ip!r}")
        self._bind_ip = bind_host
        self._raw_h2d_mode = _parse_raw_h2d_mode() if use_pinned else 0
        # Opt-in same-dtype BF16/FP32 packed host slabs (default off).
        self._packed_nonexpert = _env_flag("TPU_DELTA_PACKED_NONEXPERT")
        self._packed_raw_h2d = use_pinned and _env_flag("TPU_DELTA_PACKED_RAW_H2D")
        self._packed_raw_dtypes: set[torch.dtype] = set()
        self._packed_local_slabs: dict[torch.dtype, torch.Tensor] = {}
        self._packed_local_map: dict[
            str, tuple[torch.dtype, int, int, tuple[int, ...]]
        ] = {}
        self._packed_gather_slabs: dict[torch.dtype, torch.Tensor] = {}
        self._packed_gather_map: dict[
            str, tuple[torch.dtype, int, int, tuple[int, ...]]
        ] = {}
        if self._pretiled_experts:
            if self._raw_h2d_mode in (1, 2):
                raise ValueError(
                    f"pretiled_experts=True does not support TPU_DELTA_RAW_H2D={self._raw_h2d_mode}; "
                    "use 3 (ws3d for non-experts) or 0"
                )
            eligible_grouped = [
                n for n in names if self._specs[n].first_expert is not None
            ]
            bad_grouped = [
                n
                for n in eligible_grouped
                if not _is_pretiled_expert_eligible(self._specs[n])
                or n not in self._pretiled_targets
            ]
            if bad_grouped:
                raise ValueError(
                    "pretiled_experts=True requires every grouped expert tensor to be "
                    f"unpadded BF16 3D (N,K % 128 == 0) with a verified direct target; "
                    f"ineligible={bad_grouped[:5]}"
                )
            if not eligible_grouped or self._pretiled_safety_fn is None:
                raise ValueError(
                    "pretiled_experts=True requires grouped expert targets and pretiled_safety_fn"
                )
            self._pretiled_names = set(eligible_grouped)
            rt = _get_raw_transfer()
            if hasattr(rt, "set_dma_pacing"):
                rt.set_dma_pacing(
                    _PRETILED_DMA_MAX_INFLIGHT_BYTES, _PRETILED_DMA_CHUNK_BYTES
                )
            logger.info(
                "[tpu-delta-pretiled] receiver %s/%d enabled layout=%s experts=%d pacing=1G/64M",
                job_name,
                tp_rank,
                self._expert_layout,
                len(self._pretiled_names),
            )
        self._ws_chunk_bytes = _parse_ws_chunk_bytes() if self._raw_h2d_mode == 3 else 0
        self._batch_transfer: Any = None
        self._phys_words_cache: dict[int, int] = {}
        self._ws: Any = None
        self._ws_names: list[str] = []
        self._ws_name_set: set[str] = set()
        self._ws_total_bytes = 0
        self._ws_chunks: list[_WsChunk] = []
        self._ws_fallback_count = 0
        self._mirror_raw: dict[str, torch.Tensor] = {}
        self._mirror_num_words: dict[str, int] = {}
        # Each rank mirrors its local HF/EP/TP shard in host DRAM.
        self._mirror: dict[str, torch.Tensor] = self._init_mirrors(
            names, use_pinned=use_pinned
        )
        if self._packed_raw_h2d and (
            self._packed_local_slabs or self._packed_gather_slabs
        ):
            self._init_packed_raw_h2d()
        # Lock order: _cond (incl. per-tensor gate state) -> _relay_sock_lock -> _clients_lock.
        self._tensor_gates: dict[str, _TensorGate] = {
            name: _TensorGate() for name in names
        }
        self._cond = threading.Condition(threading.Lock())
        self._active_sync: _ActiveSync | None = None
        self._clients_lock = threading.Lock()
        self._client_sockets: set[socket.socket] = set()
        self._aborted_sockets: set[socket.socket] = set()
        self._relay_sock_lock = threading.Lock()
        self._relay_sock: socket.socket | None = None
        self._relay_sock_addr: str | None = None
        self._relay_sock_active: _ActiveSync | None = None
        self._relay_queue: queue.SimpleQueue[_RelayShard | _RelayDone | None] = (
            queue.SimpleQueue()
        )
        self._shutdown = False
        self._in_h2d = False
        self._relay_thread: threading.Thread | None = None
        self._server_thread: threading.Thread | None = None
        self._server: _ThreadedTCPServer | None = None

        receiver = self

        class _Handler(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                receiver._serve_connection(self.request)

        try:
            bind_host = self._bind_ip
            server_cls = (
                type(
                    "_IPv6ThreadedTCPServer",
                    (_ThreadedTCPServer,),
                    {"address_family": socket.AF_INET6},
                )
                if ":" in bind_host
                else _ThreadedTCPServer
            )
            self._server = server_cls((bind_host, 0), _Handler)
            host, port = self._server.server_address[:2]
            self._data_addr = _format_host_port(host, port)
            server_thread = threading.Thread(
                target=self._server.serve_forever,
                name=f"tpu-delta-tcp-{job_name}-{tp_rank}",
                daemon=True,
            )
            server_thread.start()
            self._server_thread = server_thread
            relay_thread = threading.Thread(
                target=self._relay_loop,
                name=f"tpu-delta-relay-{job_name}-{tp_rank}",
                daemon=True,
            )
            relay_thread.start()
            self._relay_thread = relay_thread
        except BaseException:
            self.shutdown()
            raise

        if register_with_controller:
            try:
                _register_endpoint(
                    controller_address,
                    {
                        "job_name": job_name,
                        "stream_id": stream_id,
                        "tp_rank": tp_rank,
                        "tp_size": tp_size,
                        "ep_rank": ep_rank,
                        "ep_size": ep_size,
                        "tp_shard_non_expert": self._tp_shard_non_expert,
                        "supports_relay": True,
                        "expert_layout": self._expert_layout,
                        "data_addr": self._data_addr,
                    },
                    timeout_s=min(30.0, self._transfer_timeout_s),
                )
            except BaseException:
                self.shutdown()
                raise

        total_mb = sum(
            torch.Size(s.local_shape).numel() * s.dtype.itemsize
            for s in self._specs.values()
        ) / (1024.0 * 1024.0)
        logger.info(
            "tpu-delta receiver %s/%d (ep=%d/%d) listening at %s "
            "(%d tensors, tp_sharded=%d, %.1f MiB %s CPU mirror, raw_h2d=%d, raw_tensors=%d, "
            "ws_tensors=%d, ws_chunks=%d, ws_fb=%d)",
            job_name,
            tp_rank,
            ep_rank,
            ep_size,
            self._data_addr,
            len(self._specs),
            self._tp_gathered_count,
            total_mb,
            "pinned" if use_pinned else "pageable",
            self._raw_h2d_mode,
            len(self._mirror_raw),
            len(self._ws_names),
            len(self._ws_chunks),
            self._ws_fallback_count,
        )
        if self._packed_nonexpert and (
            self._packed_local_slabs or self._packed_gather_slabs
        ):
            local_mb = sum(
                t.numel() * t.element_size() for t in self._packed_local_slabs.values()
            ) / (1024.0 * 1024.0)
            gather_mb = sum(
                t.numel() * t.element_size() for t in self._packed_gather_slabs.values()
            ) / (1024.0 * 1024.0)
            logger.info(
                "[tpu-delta-packed] receiver %s/%d enabled local_tensors=%d local_slabs=%d (%.1f MiB) "
                "gather_tensors=%d gather_slabs=%d (%.1f MiB) raw_h2d_dtypes=%s",
                job_name,
                tp_rank,
                len(self._packed_local_map),
                len(self._packed_local_slabs),
                local_mb,
                len(self._packed_gather_map),
                len(self._packed_gather_slabs),
                gather_mb,
                sorted(
                    str(dt).removeprefix("torch.") for dt in self._packed_raw_dtypes
                ),
            )

    def _query_phys_words(self, num_words: int) -> int:
        cached = self._phys_words_cache.get(num_words)
        if cached is not None:
            return cached
        probe_cpu = torch.zeros(num_words, dtype=torch.int32, device="cpu")
        probe_dev = probe_cpu.to(self._device)
        try:
            self._sync_device()
            phys_words = _physical_words(probe_dev)
        finally:
            del probe_dev
        if phys_words < num_words:
            raise RuntimeError(
                f"phys_words={phys_words} < num_words={num_words} for int32 buffer"
            )
        self._phys_words_cache[num_words] = phys_words
        return phys_words

    def _selftest_batch_transfer(self, bt: Any, dtypes: set[torch.dtype]) -> None:
        # Exercise non-tile-multiple padding and bitcast+reshape for every eligible dtype.
        for dtype in sorted(dtypes, key=str):
            probe, num_words = _make_probe_tensor(dtype)
            bit_dt = _BIT_VIEW_DTYPE[dtype.itemsize]
            probe_ref = probe.to(self._device)
            self._sync_device()
            ref_bits = probe_ref.cpu().view(bit_dt).contiguous()
            del probe_ref
            phys_words = self._query_phys_words(num_words)
            host_raw = torch.full(
                (phys_words,),
                0x7F7F7F7F,
                dtype=torch.int32,
                device="cpu",
                pin_memory=True,
            )
            host_raw[:num_words].view(dtype).view(probe.shape).copy_(probe)
            dst_i32 = torch.empty(num_words, dtype=torch.int32, device=self._device)
            self._sync_device()
            fut = bt.batch_transfer_h2d([host_raw], [dst_i32])
            bt.await_all([fut])
            got = dst_i32.view(dtype).view(probe.shape)
            got_bits = got.cpu().view(bit_dt).contiguous()
            probe_bits = probe.view(bit_dt).contiguous()
            del got, dst_i32
            if not torch.equal(got_bits, ref_bits) or not torch.equal(
                got_bits, probe_bits
            ):
                raise RuntimeError(
                    f"batch_transfer_h2d self-test mismatch for dtype={dtype}, "
                    f"shape={tuple(probe.shape)}, num_words={num_words}, phys_words={phys_words}"
                )

    def _init_weight_synchronizer(
        self, names: list[str], phys_by_words: dict[int, int]
    ) -> dict[str, torch.Tensor] | None:
        from tpu_sync.api.torch.weight_synchronizer import WeightSynchronizer

        ws_names = [
            name
            for name in names
            if not self._specs[name].gather_on_tp
            and _is_raw_eligible(self._specs[name])
            and (
                int(torch.Size(self._specs[name].local_shape).numel())
                * self._specs[name].dtype.itemsize
                // 4
            )
            in phys_by_words
        ]
        if not ws_names:
            return None

        # Self-test standalone WeightSynchronizer with 1D int32 + skip_tiling=True.
        probe, probe_words = _make_probe_tensor(torch.bfloat16)
        probe_phys = phys_by_words.get(probe_words) or self._query_phys_words(
            probe_words
        )
        probe_dev = torch.empty(probe_words, dtype=torch.int32, device=self._device)
        probe_ws = None
        probe_host_view = None
        try:
            probe_ws = WeightSynchronizer(
                [[probe_dev]],
                local_port=None,
                listener_port=None,
                unsafe_skip_buffer_lock=True,
                auto_h2d=False,
                global_shard_indices=[0],
            )
            probe_ws.test_only_set_skip_tiling(True)
            probe_host_view = probe_ws.get_host_buffer(0, 0)
            if probe_host_view.nbytes < probe_phys * 4:
                raise RuntimeError(
                    f"WeightSynchronizer probe host buffer too small: "
                    f"{probe_host_view.nbytes} < {probe_phys * 4}"
                )
            raw_probe = probe_host_view[: probe_phys * 4].view(torch.int32)
            raw_probe.fill_(0x7F7F7F7F)
            raw_probe[:probe_words].view(torch.bfloat16).view(probe.shape).copy_(probe)
            probe_ws.h2d()
            probe_ws.unbind_weights()
            got_bits = (
                probe_dev.view(torch.bfloat16).view(probe.shape).cpu().view(torch.int16)
            )
            ref_bits = probe.to(self._device).cpu().view(torch.int16)
            if not torch.equal(got_bits, ref_bits) or not torch.equal(
                got_bits, probe.view(torch.int16)
            ):
                raise RuntimeError(
                    "WeightSynchronizer self-test bit-exact check failed"
                )
        finally:
            del probe_host_view
            if probe_ws is not None:
                try:
                    probe_ws.unbind_weights()
                except Exception:
                    pass
                probe_ws.shutdown()
            del probe_dev

        temps = [
            torch.empty(
                int(torch.Size(self._specs[n].local_shape).numel())
                * self._specs[n].dtype.itemsize
                // 4,
                dtype=torch.int32,
                device=self._device,
            )
            for n in ws_names
        ]
        ws = None
        ws_raw_bufs: dict[str, torch.Tensor] = {}
        try:
            ws = WeightSynchronizer(
                [[t] for t in temps],
                local_port=None,
                listener_port=None,
                unsafe_skip_buffer_lock=True,
                auto_h2d=False,
                global_shard_indices=[0],
            )
            ws.test_only_set_skip_tiling(True)
            ws.unbind_weights()
            del temps
            for idx, name in enumerate(ws_names):
                spec = self._specs[name]
                num_words = (
                    int(torch.Size(spec.local_shape).numel()) * spec.dtype.itemsize // 4
                )
                phys_words = phys_by_words[num_words]
                host_u8 = ws.get_host_buffer(idx, 0)
                if host_u8.nbytes < phys_words * 4:
                    raise RuntimeError(
                        f"WeightSynchronizer host buffer for {name!r} too small: "
                        f"{host_u8.nbytes} < {phys_words * 4}"
                    )
                ws_raw_bufs[name] = host_u8[: phys_words * 4].view(torch.int32)
        except BaseException:
            ws_raw_bufs.clear()
            if ws is not None:
                try:
                    ws.unbind_weights()
                except Exception:
                    pass
                ws.shutdown()
            raise

        self._ws = ws
        self._ws_names = ws_names
        self._ws_name_set = set(ws_names)
        self._ws_total_bytes = sum(
            int(torch.Size(self._specs[n].local_shape).numel())
            * self._specs[n].dtype.itemsize
            for n in ws_names
        )
        return ws_raw_bufs

    def _alloc_packed_slabs(
        self, names: list[str], *, use_pinned: bool
    ) -> tuple[
        dict[str, torch.Tensor],
        dict[torch.dtype, torch.Tensor],
        dict[str, tuple[torch.dtype, int, int, tuple[int, ...]]],
    ]:
        mirrors: dict[str, torch.Tensor] = {}
        slabs: dict[torch.dtype, torch.Tensor] = {}
        layout_map: dict[str, tuple[torch.dtype, int, int, tuple[int, ...]]] = {}
        by_dtype: dict[torch.dtype, list[str]] = {}
        for name in names:
            spec = self._specs[name]
            shape = tuple(spec.local_shape)
            numel = int(torch.Size(shape).numel())
            if spec.dtype in _PACKED_SLAB_DTYPES and numel > 0:
                by_dtype.setdefault(spec.dtype, []).append(name)
            else:
                mirrors[name] = torch.zeros(
                    shape, dtype=spec.dtype, device="cpu", pin_memory=use_pinned
                )
        for dtype, group in by_dtype.items():
            align_elems = _PACKED_ALIGN_BYTES // dtype.itemsize
            entries: list[tuple[str, int, int, tuple[int, ...]]] = []
            offset = 0
            for name in group:
                shape = tuple(self._specs[name].local_shape)
                numel = int(torch.Size(shape).numel())
                entries.append((name, offset, numel, shape))
                offset = _align_up(offset + numel, align_elems)
            if self._packed_raw_h2d:
                pad_elems = _PACKED_RAW_PAD_BYTES // dtype.itemsize
                offset = _align_up(offset, pad_elems)
            slab = torch.zeros(offset, dtype=dtype, device="cpu", pin_memory=use_pinned)
            slabs[dtype] = slab
            for name, off, numel, shape in entries:
                mirrors[name] = slab.narrow(0, off, numel).view(shape)
                layout_map[name] = (dtype, off, numel, shape)
        return mirrors, slabs, layout_map

    def _alloc_plain_mirrors(
        self, names: list[str], *, use_pinned: bool
    ) -> dict[str, torch.Tensor]:
        if not self._packed_nonexpert or (
            use_pinned and self._raw_h2d_mode not in (0, 3)
        ):
            return {
                name: torch.zeros(
                    self._specs[name].local_shape,
                    dtype=self._specs[name].dtype,
                    device="cpu",
                    pin_memory=use_pinned,
                )
                for name in names
            }
        self._packed_local_slabs.clear()
        self._packed_local_map.clear()
        self._packed_gather_slabs.clear()
        self._packed_gather_map.clear()
        self._packed_raw_dtypes.clear()
        mirrors: dict[str, torch.Tensor] = {}
        local_pack: list[str] = []
        gather_pack: list[str] = []
        for name in names:
            spec = self._specs[name]
            if name in self._pretiled_names:
                mirrors[name] = torch.zeros(
                    spec.local_shape,
                    dtype=spec.dtype,
                    device="cpu",
                    pin_memory=use_pinned,
                )
            elif spec.gather_on_tp:
                gather_pack.append(name)
            else:
                local_pack.append(name)
        if local_pack:
            m_loc, s_loc, map_loc = self._alloc_packed_slabs(
                local_pack, use_pinned=use_pinned
            )
            mirrors.update(m_loc)
            self._packed_local_slabs = s_loc
            self._packed_local_map = map_loc
        if gather_pack:
            m_g, s_g, map_g = self._alloc_packed_slabs(
                gather_pack, use_pinned=use_pinned
            )
            mirrors.update(m_g)
            self._packed_gather_slabs = s_g
            self._packed_gather_map = map_g
        return mirrors

    def _selftest_ws3d(self, ws_cls: Any, dtypes: set[torch.dtype]) -> None:
        """Verify native 3D BF16/FP32 WeightSynchronizer tiling H2D (skip_tiling=False)."""
        for dtype in sorted(dtypes, key=str):
            probe = _make_ws3d_probe_tensor(dtype)
            probe_orig = probe.clone()
            bit_dt = _BIT_VIEW_DTYPE[dtype.itemsize]
            nbytes = int(probe.numel()) * dtype.itemsize
            ref_dev = probe.to(self._device)
            self._sync_device()
            ref_bits = ref_dev.cpu().view(bit_dt).contiguous()
            del ref_dev
            probe_bits = probe_orig.view(bit_dt).contiguous()

            staging = torch.empty(probe.shape, dtype=dtype, device=self._device)
            staging2: torch.Tensor | None = None
            probe_ws = None
            probe_host_u8: torch.Tensor | None = None
            probe_view: torch.Tensor | None = None
            try:
                probe_ws = ws_cls(
                    [[staging]],
                    local_port=None,
                    parallelism=1,
                    listener_port=None,
                    bind_ip=self._bind_ip,
                    unsafe_skip_buffer_lock=True,
                    auto_h2d=False,
                    global_shard_indices=[0],
                )
                # Keep skip_tiling=False (default) so TileShardLocked tiles host DRAM
                # into ShardScratchpad without mutating host_ptr.
                probe_host_u8 = probe_ws.get_host_buffer(0, 0)
                if (
                    probe_host_u8.dtype != torch.uint8
                    or not probe_host_u8.is_contiguous()
                    or probe_host_u8.nbytes < nbytes
                ):
                    raise RuntimeError(
                        f"ws3d probe host buffer invalid: dtype={probe_host_u8.dtype}, "
                        f"contig={probe_host_u8.is_contiguous()}, nbytes={probe_host_u8.nbytes} < {nbytes}"
                    )
                probe_view = probe_host_u8[:nbytes].view(dtype).view(probe.shape)
                probe_view.copy_(probe)
                host_before = probe_host_u8[:nbytes].clone()
                self._sync_device()
                probe_ws.h2d()
                probe_ws.unbind_weights()
                got_bits = staging.cpu().view(bit_dt).contiguous()
                if not torch.equal(got_bits, ref_bits) or not torch.equal(
                    got_bits, probe_bits
                ):
                    raise RuntimeError(
                        f"ws3d self-test bit-exact check failed for dtype={dtype}, shape={tuple(probe.shape)}"
                    )
                if not torch.equal(probe_host_u8[:nbytes], host_before):
                    raise RuntimeError(
                        f"ws3d self-test detected host_ptr mutation after h2d() for dtype={dtype}"
                    )
                # Verify unbind -> bind_weights -> h2d -> unbind cycle matches bit-for-bit.
                staging2 = torch.empty(probe.shape, dtype=dtype, device=self._device)
                self._sync_device()
                probe_ws.bind_weights([[staging2]])
                probe_ws.h2d()
                probe_ws.unbind_weights()
                got2_bits = staging2.cpu().view(bit_dt).contiguous()
                if not torch.equal(got2_bits, probe_bits):
                    raise RuntimeError(
                        f"ws3d self-test rebind check failed for dtype={dtype}, shape={tuple(probe.shape)}"
                    )
                if not torch.equal(probe_host_u8[:nbytes], host_before):
                    raise RuntimeError(
                        f"ws3d self-test detected host_ptr mutation after rebind h2d() for dtype={dtype}"
                    )
            finally:
                # Drop nanobind-backed host views before shutting down the synchronizer.
                del probe_view, probe_host_u8
                if probe_ws is not None:
                    try:
                        probe_ws.unbind_weights()
                    except Exception:
                        pass
                    probe_ws.shutdown()
                del staging, staging2

    def _init_ws3d_mirrors(
        self, names: list[str], *, use_pinned: bool
    ) -> dict[str, torch.Tensor]:
        from tpu_sync.api.torch.weight_synchronizer import WeightSynchronizer

        small_candidates: list[str] = []
        large_candidates: list[str] = []
        plain_names: list[str] = []
        ineligible_local = 0
        for name in names:
            spec = self._specs[name]
            if name in self._pretiled_names:
                plain_names.append(name)
            elif spec.gather_on_tp:
                plain_names.append(name)
            elif self._packed_nonexpert and self._pretiled_experts:
                plain_names.append(name)
            elif _is_ws3d_eligible(spec):
                nbytes = int(torch.Size(spec.local_shape).numel()) * spec.dtype.itemsize
                if nbytes < _WS3D_SMALL_MAX_BYTES:
                    if self._packed_nonexpert:
                        plain_names.append(name)
                    else:
                        small_candidates.append(name)
                else:
                    large_candidates.append(name)
            else:
                ineligible_local += 1
                plain_names.append(name)

        eligible_dtypes = {
            self._specs[n].dtype for n in (*small_candidates, *large_candidates)
        }
        if not eligible_dtypes:
            self._raw_h2d_mode = 0
            self._ws_fallback_count = ineligible_local
            return self._alloc_plain_mirrors(names, use_pinned=use_pinned)

        self._selftest_ws3d(WeightSynchronizer, eligible_dtypes)

        chunk_lists = _split_h2d_chunks(
            small_candidates, self._specs, self._ws_chunk_bytes
        ) + _split_h2d_chunks(large_candidates, self._specs, self._ws_chunk_bytes)

        mirrors: dict[str, torch.Tensor] = {}
        ws_chunks: list[_WsChunk] = []
        ws_names: list[str] = []
        ws_total_bytes = 0
        chunk_fallback_count = 0

        for chunk_names in chunk_lists:
            temps: list[torch.Tensor] = []
            ws = None
            chunk_mirrors: dict[str, torch.Tensor] = {}
            chunk_bytes = 0
            try:
                temps = [
                    torch.empty(
                        self._specs[n].local_shape,
                        dtype=self._specs[n].dtype,
                        device=self._device,
                    )
                    for n in chunk_names
                ]
                ws = WeightSynchronizer(
                    [[t] for t in temps],
                    local_port=None,
                    parallelism=1,
                    listener_port=None,
                    bind_ip=self._bind_ip,
                    unsafe_skip_buffer_lock=True,
                    auto_h2d=False,
                    global_shard_indices=[0],
                )
                ws.unbind_weights()
                temps.clear()
                for idx, name in enumerate(chunk_names):
                    spec = self._specs[name]
                    nbytes = (
                        int(torch.Size(spec.local_shape).numel()) * spec.dtype.itemsize
                    )
                    host_u8 = ws.get_host_buffer(idx, 0)
                    if (
                        host_u8.dtype != torch.uint8
                        or not host_u8.is_contiguous()
                        or host_u8.nbytes < nbytes
                    ):
                        raise RuntimeError(
                            f"WeightSynchronizer host buffer invalid for {name!r}: "
                            f"dtype={host_u8.dtype}, contig={host_u8.is_contiguous()}, "
                            f"nbytes={host_u8.nbytes} < {nbytes}"
                        )
                    chunk_mirrors[name] = (
                        host_u8[:nbytes].view(spec.dtype).view(spec.local_shape)
                    )
                    chunk_bytes += nbytes
                ws_chunks.append(
                    _WsChunk(
                        ws=ws,
                        names=list(chunk_names),
                        name_set=set(chunk_names),
                        total_bytes=chunk_bytes,
                    )
                )
                mirrors.update(chunk_mirrors)
                ws_names.extend(chunk_names)
                ws_total_bytes += chunk_bytes
                ws = None
            except BaseException as exc:  # noqa: BLE001 — fall back unsupported chunk to .to()
                logger.warning(
                    "[tpu-delta] ws3d chunk init failed for %d tensors (first=%r: %s); "
                    "falling back to .to() for this chunk",
                    len(chunk_names),
                    chunk_names[0],
                    exc,
                    exc_info=True,
                )
                chunk_mirrors.clear()
                temps.clear()
                if ws is not None:
                    try:
                        ws.unbind_weights()
                    except Exception:
                        pass
                    ws.shutdown()
                plain_names.extend(chunk_names)
                chunk_fallback_count += len(chunk_names)
            finally:
                temps.clear()

        if not ws_chunks:
            mirrors.clear()
            self._raw_h2d_mode = 0
            self._ws_fallback_count = ineligible_local + chunk_fallback_count
            return self._alloc_plain_mirrors(names, use_pinned=use_pinned)

        mirrors.update(self._alloc_plain_mirrors(plain_names, use_pinned=use_pinned))

        self._ws_chunks = ws_chunks
        self._ws_names = ws_names
        self._ws_name_set = set(ws_names)
        self._ws_total_bytes = ws_total_bytes
        self._ws_fallback_count = ineligible_local + chunk_fallback_count
        return mirrors

    def _init_mirrors(
        self, names: list[str], *, use_pinned: bool
    ) -> dict[str, torch.Tensor]:
        if self._raw_h2d_mode == 0 or not use_pinned:
            return self._alloc_plain_mirrors(names, use_pinned=use_pinned)

        if self._raw_h2d_mode == 3:
            try:
                return self._init_ws3d_mirrors(names, use_pinned=use_pinned)
            except BaseException as exc:  # noqa: BLE001 — fall back cleanly instead of crashing engine init
                logger.warning(
                    "[tpu-delta] TPU_DELTA_RAW_H2D=3 WeightSynchronizer init/self-test failed (%s); "
                    "falling back to mode 0 (.to())",
                    exc,
                    exc_info=True,
                )
                for chunk in self._ws_chunks:
                    try:
                        chunk.ws.unbind_weights()
                    except Exception:
                        pass
                    chunk.ws.shutdown()
                self._ws_chunks.clear()
                self._ws_names.clear()
                self._ws_name_set.clear()
                self._ws_total_bytes = 0
                self._raw_h2d_mode = 0
                return self._alloc_plain_mirrors(names, use_pinned=use_pinned)

        eligible_dtypes = {
            self._specs[name].dtype
            for name in names
            if _is_raw_eligible(self._specs[name])
        }
        if not eligible_dtypes:
            self._raw_h2d_mode = 0
            return {
                name: torch.zeros(
                    self._specs[name].local_shape,
                    dtype=self._specs[name].dtype,
                    device="cpu",
                    pin_memory=use_pinned,
                )
                for name in names
            }

        bt: Any = None
        try:
            bt_mod = get_batch_transfer()
            self._selftest_batch_transfer(bt_mod, eligible_dtypes)
            bt = bt_mod
        except BaseException as exc:  # noqa: BLE001 — fall back cleanly instead of crashing engine init
            logger.warning(
                "[tpu-delta] TPU_DELTA_RAW_H2D=%d batch_transfer_h2d init/self-test failed (%s); "
                "falling back to .to()",
                self._raw_h2d_mode,
                exc,
                exc_info=True,
            )
            if self._raw_h2d_mode == 1:
                self._raw_h2d_mode = 0
                return {
                    name: torch.zeros(
                        self._specs[name].local_shape,
                        dtype=self._specs[name].dtype,
                        device="cpu",
                        pin_memory=use_pinned,
                    )
                    for name in names
                }

        phys_by_words: dict[int, int] = {}
        unique_words = sorted(
            {
                int(torch.Size(self._specs[name].local_shape).numel())
                * self._specs[name].dtype.itemsize
                // 4
                for name in names
                if _is_raw_eligible(self._specs[name])
            }
        )
        for num_words in unique_words:
            try:
                phys_by_words[num_words] = self._query_phys_words(num_words)
            except BaseException as exc:  # noqa: BLE001 — skip only unsupported shapes
                logger.warning(
                    "[tpu-delta] raw H2D layout query failed for num_words=%d (%s); using .to() for that size",
                    num_words,
                    exc,
                )

        ws_raw_bufs: dict[str, torch.Tensor] | None = None
        if self._raw_h2d_mode == 2:
            try:
                ws_raw_bufs = self._init_weight_synchronizer(names, phys_by_words)
                if ws_raw_bufs is None:
                    self._raw_h2d_mode = 1 if bt is not None else 0
            except BaseException as exc:  # noqa: BLE001 — fall back cleanly to mode 1 or 0
                fallback_mode = 1 if bt is not None else 0
                logger.warning(
                    "[tpu-delta] TPU_DELTA_RAW_H2D=2 WeightSynchronizer init/self-test failed (%s); "
                    "falling back to mode %d",
                    exc,
                    fallback_mode,
                    exc_info=True,
                )
                self._raw_h2d_mode = fallback_mode
                ws_raw_bufs = None

        if self._raw_h2d_mode == 1 and bt is None:
            self._raw_h2d_mode = 0
        self._batch_transfer = bt if self._raw_h2d_mode in (1, 2) else None

        mirrors: dict[str, torch.Tensor] = {}
        for name in names:
            spec = self._specs[name]
            nbytes = int(torch.Size(spec.local_shape).numel()) * spec.dtype.itemsize
            num_words = nbytes // 4
            if (
                self._raw_h2d_mode in (1, 2)
                and _is_raw_eligible(spec)
                and num_words in phys_by_words
            ):
                if ws_raw_bufs is not None and name in ws_raw_bufs:
                    raw_buf = ws_raw_bufs[name]
                elif self._batch_transfer is not None:
                    phys_words = phys_by_words[num_words]
                    raw_buf = torch.zeros(
                        phys_words, dtype=torch.int32, device="cpu", pin_memory=True
                    )
                else:
                    mirrors[name] = torch.zeros(
                        spec.local_shape,
                        dtype=spec.dtype,
                        device="cpu",
                        pin_memory=use_pinned,
                    )
                    continue
                self._mirror_raw[name] = raw_buf
                self._mirror_num_words[name] = num_words
                mirrors[name] = (
                    raw_buf[:num_words].view(spec.dtype).view(spec.local_shape)
                )
            else:
                mirrors[name] = torch.zeros(
                    spec.local_shape,
                    dtype=spec.dtype,
                    device="cpu",
                    pin_memory=use_pinned,
                )
        return mirrors

    @property
    def tp_gathered_count(self) -> int:
        return self._tp_gathered_count

    @property
    def data_addr(self) -> str:
        return self._data_addr

    @property
    def committed_version(self) -> int | None:
        return self._committed_version

    def _sync_device(self) -> None:
        if self._device.type != "cpu" and torch.accelerator.is_available():
            torch.accelerator.synchronize()

    def _is_shutting_down(self) -> bool:
        with self._clients_lock:
            return self._shutdown

    def _register_client(self, sock: socket.socket) -> bool:
        with self._clients_lock:
            if self._shutdown:
                return False
            self._client_sockets.add(sock)
            return True

    def _is_client_aborted(self, sock: socket.socket) -> bool:
        with self._clients_lock:
            return sock in self._aborted_sockets

    def _snapshot_and_mark_clients_aborted(self) -> list[socket.socket]:
        with self._clients_lock:
            clients = list(self._client_sockets)
            self._aborted_sockets.update(clients)
            return clients

    @staticmethod
    def _shutdown_sockets(clients: list[socket.socket]) -> None:
        for sock in clients:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def _unregister_client(self, sock: socket.socket) -> None:
        with self._clients_lock:
            self._client_sockets.discard(sock)
            self._aborted_sockets.discard(sock)

    def validate_relay_next_addr(self, relay_next_addr: Any) -> tuple[str, int]:
        host, port = _parse_host_port(relay_next_addr)
        if self._server is not None:
            self_host, self_port = self._server.server_address[:2]
            if port == self_port and _canonical_host(host) == _canonical_host(
                self_host
            ):
                raise ValueError(
                    f"relay_next_addr={relay_next_addr!r} must not equal self data_addr"
                )
        return host, port

    def _abort_relay_sock(self, active: _ActiveSync | None = None) -> None:
        """Shutdown the relay socket and clear its cached address under _relay_sock_lock."""
        with self._relay_sock_lock:
            if active is not None and self._relay_sock_active is not active:
                return
            sock = self._relay_sock
            self._relay_sock_addr = None
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def _close_relay_sock(self) -> None:
        with self._relay_sock_lock:
            sock = self._relay_sock
            self._relay_sock = None
            self._relay_sock_addr = None
            self._relay_sock_active = None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

    def _get_relay_sock(self, addr: str, active: _ActiveSync) -> socket.socket:
        with self._cond:
            if (
                self._shutdown
                or self._active_sync is not active
                or active.error is not None
            ):
                raise RuntimeError("tpu-delta relay aborted before send")
            with self._relay_sock_lock:
                if self._relay_sock is not None and self._relay_sock_addr == addr:
                    self._relay_sock_active = active
                    return self._relay_sock
                old = self._relay_sock
                self._relay_sock = None
                self._relay_sock_addr = None
                self._relay_sock_active = None
        if old is not None:
            try:
                old.close()
            except OSError:
                pass
        host, port = _parse_host_port(addr)
        connect_timeout = min(_RELAY_CONNECT_TIMEOUT_S, self._transfer_timeout_s)
        sock = socket.create_connection((host, port), timeout=connect_timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(self._transfer_timeout_s)
        with self._cond:
            if (
                self._shutdown
                or self._active_sync is not active
                or active.error is not None
            ):
                sock.close()
                raise RuntimeError("tpu-delta relay aborted during connect")
            with self._relay_sock_lock:
                self._relay_sock = sock
                self._relay_sock_addr = addr
                self._relay_sock_active = active
                return sock

    def _relay_loop(self) -> None:
        while True:
            item = self._relay_queue.get()
            if item is None:
                self._close_relay_sock()
                return
            active = item.active
            raw: bytes | memoryview = b""
            try:
                with self._cond:
                    still_active = (
                        not self._shutdown
                        and self._active_sync is active
                        and active.error is None
                    )
                if not still_active:
                    with self._relay_sock_lock:
                        stale_sock = self._relay_sock_active is active
                    if stale_sock:
                        self._close_relay_sock()
                    continue
                addr = active.relay_next_addr
                if addr is None:
                    raise RuntimeError(
                        "tpu-delta relay frame enqueued with no relay_next_addr"
                    )
                hops_prefix = RELAY_HOPS_STRUCT.pack(item.next_hops)
                if isinstance(item, _RelayShard):
                    stale = False
                    gate = self._tensor_gates[item.name]
                    gate_held = False
                    try:
                        with self._cond:
                            while True:
                                if (
                                    self._shutdown
                                    or self._active_sync is not active
                                    or active.error is not None
                                ):
                                    stale = True
                                    break
                                if not gate.ranges:
                                    gate.owner = active
                                    gate.exclusive = True
                                    gate.ranges.append(None)
                                    gate_held = True
                                    break
                                self._cond.wait()
                        if not stale:
                            mirror_tensor = self._mirror[item.name]
                            dst = (
                                mirror_tensor
                                if item.dst_slice is None
                                else mirror_tensor.narrow(*item.dst_slice)
                            )
                            if dst.is_contiguous():
                                raw = (
                                    dst.reshape(-1).view(torch.uint8).numpy().tobytes()
                                )
                            else:
                                raw = memoryview(
                                    dst.contiguous()
                                    .reshape(-1)
                                    .view(torch.uint8)
                                    .numpy()
                                )
                    finally:
                        if gate_held:
                            with self._cond:
                                gate.ranges.remove(None)
                                if not gate.ranges:
                                    gate.owner = None
                                    gate.exclusive = False
                                self._cond.notify_all()
                    if stale:
                        with self._relay_sock_lock:
                            close_stale = self._relay_sock_active is active
                        if close_stale:
                            self._close_relay_sock()
                        continue
                    header = encode_shard_header(item.meta, prefix=hops_prefix)
                    write_frame(
                        self._get_relay_sock(addr, active),
                        msg_type=MSG_RELAY_SHARD,
                        stream_id_bytes=active.stream_bytes,
                        base_version=active.base_version,
                        target_version=active.target_version,
                        payload=header,
                        body=raw,
                    )
                else:
                    write_frame(
                        self._get_relay_sock(addr, active),
                        msg_type=MSG_RELAY_DONE,
                        stream_id_bytes=active.stream_bytes,
                        base_version=active.base_version,
                        target_version=active.target_version,
                        payload=hops_prefix + item.done_bytes,
                    )
            except BaseException as exc:  # noqa: BLE001
                self._close_relay_sock()
                if not self._is_shutting_down():
                    logger.exception(
                        "tpu-delta receiver %s/%d relay error",
                        self._job_name,
                        self._tp_rank,
                    )
                    self._record_error(active, exc)
            finally:
                raw = b""
                with self._cond:
                    active.relay_pending -= 1
                    self._cond.notify_all()

    @property
    def pretiled_experts(self) -> bool:
        return self._pretiled_experts

    @property
    def expert_layout(self) -> str:
        return self._expert_layout

    def begin_receive(
        self,
        *,
        stream_id: str,
        base_version: int,
        target_version: int,
        is_full: bool,
        expected_senders: list[int],
        relay_next_addr: str | None = None,
        expert_layout: str = EXPERT_LAYOUT_ROW_MAJOR,
    ) -> None:
        if expert_layout != self._expert_layout:
            raise ValueError(
                f"expert_layout mismatch on {self._job_name}/{self._tp_rank}: "
                f"receiver expects {self._expert_layout!r}, got {expert_layout!r}"
            )
        if not isinstance(is_full, bool):
            raise ValueError(f"is_full must be a bool, got {is_full!r}")
        if relay_next_addr is not None:
            if not is_full:
                raise ValueError("relay_next_addr is only supported for full syncs")
            self.validate_relay_next_addr(relay_next_addr)
        if type(target_version) is not int or not 1 <= target_version <= _MAX_U32:
            raise ValueError(
                f"target_version must be an integer in [1, {_MAX_U32}], got {target_version!r}"
            )
        if type(base_version) is not int or not 0 <= base_version <= _MAX_U32:
            raise ValueError(
                f"base_version must be an integer in [0, {_MAX_U32}], got {base_version!r}"
            )
        stream_bytes = stream_id_to_bytes(stream_id)
        stream_id = stream_id_from_bytes(stream_bytes)
        if (
            not isinstance(expected_senders, list)
            or not expected_senders
            or not all(type(r) is int and r >= 0 for r in expected_senders)
            or len(set(expected_senders)) != len(expected_senders)
        ):
            raise ValueError(
                f"expected_senders must be non-empty unique non-negative ints, got {expected_senders!r}"
            )

        with self._cond:
            if self._shutdown:
                raise RuntimeError(
                    f"tpu-delta receiver {self._job_name}/{self._tp_rank} is shutting down"
                )
            if self._active_sync is not None:
                raise RuntimeError(
                    f"tpu-delta receiver {self._job_name}/{self._tp_rank} already has an active sync "
                    f"(target_version={self._active_sync.target_version})"
                )
            if self._in_h2d:
                raise RuntimeError(
                    f"tpu-delta receiver {self._job_name}/{self._tp_rank} is still copying weights (H2D)"
                )
            if is_full:
                if base_version != FULL_BASE_VERSION:
                    raise ValueError(
                        f"Full sync requires base_version={FULL_BASE_VERSION:#x}, got {base_version:#x}"
                    )
            else:
                if self._committed_version is None or self._stream_id != stream_id:
                    raise ValueError(
                        f"Delta sync stream mismatch on {self._job_name}/{self._tp_rank}: "
                        f"have (stream={self._stream_id}, version={self._committed_version}), "
                        f"got (stream={stream_id}, base_version={base_version}); send a full sync first"
                    )
                if self._committed_version != base_version:
                    raise ValueError(
                        f"Delta sync base_version mismatch on {self._job_name}/{self._tp_rank}: "
                        f"mirror is at version {self._committed_version}, got base_version={base_version}"
                    )
            coverage = (
                {
                    name: _SliceCoverage(spec.local_shape)
                    for name, spec in self._specs.items()
                }
                if is_full
                else {}
            )
            self._active_sync = _ActiveSync(
                stream_id=stream_id,
                stream_bytes=stream_bytes,
                base_version=base_version,
                target_version=target_version,
                is_full=is_full,
                expected_senders=set(expected_senders),
                coverage=coverage,
                prof=_env_flag("TPU_DELTA_PROF"),
                decode_unlock=_env_flag("TPU_DELTA_DECODE_UNLOCK"),
                relay_next_addr=relay_next_addr,
            )

    def abort_receive(self, *, target_version: int) -> None:
        """Roll back an active receive matching `target_version` after a peer TP failure."""
        clients: list[socket.socket] = []
        with self._cond:
            active = self._active_sync
            if active is None or active.target_version != target_version:
                return
            self._active_sync = None
            if active.mirror_mutated:
                self._committed_version = None
            self._abort_relay_sock(active)
            clients = self._snapshot_and_mark_clients_aborted()
            self._cond.notify_all()
        self._shutdown_sockets(clients)

    def _parse_relay_payload(
        self, active: _ActiveSync, payload: bytearray, msg_name: str
    ) -> tuple[int, memoryview]:
        if not active.is_full:
            raise ValueError(f"{msg_name} is only valid for full syncs")
        if len(payload) < RELAY_HOPS_STRUCT.size:
            raise ValueError(f"Truncated {msg_name} payload")
        hops_left = RELAY_HOPS_STRUCT.unpack_from(payload, 0)[0]
        if hops_left > 0 and active.relay_next_addr is None:
            raise ValueError(
                f"Received {msg_name} with hops_left={hops_left} but relay_next_addr is unset"
            )
        return hops_left, memoryview(payload)[RELAY_HOPS_STRUCT.size :]

    def _set_relay_mode(self, active: _ActiveSync, *, is_relay: bool) -> None:
        with self._cond:
            if active.relay_mode is None:
                active.relay_mode = is_relay
            elif active.relay_mode != is_relay:
                raise ValueError(
                    "Mixing direct and relay TBD1 frames within one sync is not supported"
                )

    def _record_error(self, active: _ActiveSync | None, exc: BaseException) -> None:
        with self._cond:
            if active is not None and self._active_sync is active:
                if active.error is None:
                    active.error = exc
                if active.mirror_mutated:
                    self._committed_version = None
                self._cond.notify_all()

    def _serve_connection(self, sock: socket.socket) -> None:
        if not self._register_client(sock):
            return
        active_for_err: _ActiveSync | None = None
        saw_done = False
        try:
            while True:
                frame = read_frame(sock, max_payload_bytes=self._max_payload_bytes)
                if frame is None:
                    return
                msg_type, stream_id, base_version, target_version, payload = frame
                with self._cond:
                    active = self._active_sync
                    if active is None:
                        raise RuntimeError(
                            f"Received TBD1 frame (target_version={target_version}) with no active begin_receive"
                        )
                    active_for_err = active
                    saw_done = False
                    if (
                        stream_id != active.stream_id
                        or base_version != active.base_version
                        or target_version != active.target_version
                    ):
                        raise ValueError(
                            f"TBD1 frame header mismatch: expected ({active.stream_id}, {active.base_version}, "
                            f"{active.target_version}), got ({stream_id}, {base_version}, {target_version})"
                        )
                if msg_type == MSG_SHARD:
                    self._set_relay_mode(active, is_relay=False)
                    self._apply_shard(active, payload)
                elif msg_type == MSG_SYNC_DONE:
                    self._set_relay_mode(active, is_relay=False)
                    self._record_sender_done(active, payload)
                    active_for_err = None
                    saw_done = True
                elif msg_type == MSG_RELAY_SHARD:
                    self._set_relay_mode(active, is_relay=True)
                    hops_left, inner = self._parse_relay_payload(
                        active, payload, "MSG_RELAY_SHARD"
                    )
                    self._apply_shard(active, inner, relay_hops_left=hops_left)
                elif msg_type == MSG_RELAY_DONE:
                    self._set_relay_mode(active, is_relay=True)
                    hops_left, inner = self._parse_relay_payload(
                        active, payload, "MSG_RELAY_DONE"
                    )
                    self._record_sender_done(active, inner, relay_hops_left=hops_left)
                    active_for_err = None
                    saw_done = True
                else:
                    raise ValueError(f"Unknown TBD1 message type {msg_type}")
        except BaseException as exc:  # noqa: BLE001
            if self._is_shutting_down() or self._is_client_aborted(sock):
                return
            logger.exception(
                "tpu-delta receiver %s/%d connection error",
                self._job_name,
                self._tp_rank,
            )
            if active_for_err is None:
                if saw_done:
                    # Idle post-DONE socket reset must not abort a later sync.
                    return
                # Fail fast on first-frame errors from a sender connection; callers re-init on failure.
                with self._cond:
                    active_for_err = self._active_sync
            self._record_error(active_for_err, exc)
        finally:
            self._unregister_client(sock)

    def _record_sender_done(
        self,
        active: _ActiveSync,
        payload: bytearray | memoryview,
        *,
        relay_hops_left: int | None = None,
    ) -> None:
        if relay_hops_left is not None and relay_hops_left < 0:
            raise ValueError(f"Invalid relay_hops_left={relay_hops_left}")
        if len(payload) != SYNC_DONE_STRUCT.size:
            raise ValueError(f"Invalid MSG_SYNC_DONE payload size {len(payload)}")
        sender_rank, shard_count = SYNC_DONE_STRUCT.unpack(payload)
        with self._cond:
            if self._active_sync is not active:
                raise RuntimeError("MSG_SYNC_DONE arrived after active sync ended")
            if sender_rank not in active.expected_senders:
                raise ValueError(
                    f"Unexpected sender_rank={sender_rank}, expected one of {sorted(active.expected_senders)}"
                )
            if sender_rank in active.done_senders:
                raise ValueError(
                    f"Duplicate MSG_SYNC_DONE from sender_rank={sender_rank}"
                )
            active.done_senders[sender_rank] = shard_count
            if relay_hops_left is not None and relay_hops_left > 0:
                active.relay_pending += 1
                self._relay_queue.put(
                    _RelayDone(active, relay_hops_left - 1, bytes(payload))
                )
            self._cond.notify_all()

    def _apply_shard(
        self,
        active: _ActiveSync,
        payload: bytearray | memoryview,
        *,
        relay_hops_left: int | None = None,
    ) -> None:
        if relay_hops_left is not None and relay_hops_left < 0:
            raise ValueError(f"Invalid relay_hops_left={relay_hops_left}")
        meta, body = decode_shard_payload(payload)
        name = meta["name"]
        if not isinstance(name, str):
            raise ValueError(f"Shard name must be a string, got {type(name).__name__}")
        spec = self._specs.get(name)
        if spec is None:
            raise KeyError(f"Unknown tensor {name!r} in TBD1 shard")
        dtype_name = meta["dtype"]
        if not isinstance(dtype_name, str):
            raise ValueError(
                f"Shard dtype for {name!r} must be a string, got {type(dtype_name).__name__}"
            )
        if dtype_name.removeprefix("torch.") != str(spec.dtype).removeprefix("torch."):
            raise ValueError(
                f"Dtype mismatch for {name!r}: expected {spec.dtype}, got {dtype_name!r}"
            )
        if (
            not isinstance(meta["global_shape"], list)
            or not all(type(x) is int for x in meta["global_shape"])
            or meta["global_shape"] != spec.global_shape
        ):
            raise ValueError(
                f"Global shape mismatch for {name!r}: expected {spec.global_shape}, got {meta['global_shape']}"
            )

        raw_slice = meta["slice"]
        dst_slice: tuple[int, int, int] | None = None
        if raw_slice is not None:
            if (
                not isinstance(raw_slice, list)
                or len(raw_slice) != 3
                or not all(type(x) is int for x in raw_slice)
            ):
                raise ValueError(
                    f"Invalid slice {raw_slice!r} for {name!r}: expected [dim, start, length] ints"
                )
            dim, start, length = raw_slice
            if not 0 <= dim < len(spec.local_shape) or start < 0 or length <= 0:
                raise ValueError(
                    f"Invalid slice {raw_slice!r} for {name!r} shape {spec.local_shape}"
                )
            if start + length > spec.local_shape[dim]:
                raise ValueError(
                    f"Slice {raw_slice!r} exceeds local shape {spec.local_shape} for {name!r}"
                )
            dst_slice = (dim, start, length)

        encoding = meta["encoding"]
        if type(encoding) is not int:
            raise ValueError(
                f"Invalid encoding {encoding!r} for {name!r}: expected int"
            )
        if encoding == ENCODING_GAP_BP_ZSTD1 and active.is_full:
            raise ValueError(
                f"GAP_BP_ZSTD1 shard forbidden during full sync for {name!r}"
            )
        if encoding not in (ENCODING_FULL_RAW, ENCODING_GAP_BP_ZSTD1):
            raise ValueError(f"Unsupported TBD1 shard encoding {encoding} for {name!r}")

        expected_checksum = meta["adler32"]
        if type(expected_checksum) is not int or not 0 <= expected_checksum <= _MAX_U32:
            raise ValueError(
                f"Invalid adler32 checksum {expected_checksum!r} for {name!r}"
            )

        mirror_tensor = self._mirror[name]
        dst_preview = (
            mirror_tensor if dst_slice is None else mirror_tensor.narrow(*dst_slice)
        )
        expected_nbytes = dst_preview.numel() * dst_preview.element_size()
        if encoding == ENCODING_FULL_RAW and len(body) != expected_nbytes:
            raise ValueError(
                f"FULL_RAW size mismatch for {name!r}: got {len(body)} bytes, expected {expected_nbytes}"
            )

        t0 = time.perf_counter()
        actual_checksum = adler32_u32(body)
        if actual_checksum != expected_checksum:
            raise ValueError(
                f"Adler-32 checksum mismatch for {name!r}: expected {expected_checksum:#010x}, "
                f"got {actual_checksum:#010x}"
            )
        t_ver = time.perf_counter()

        decompressed_gap: tuple[bytes, int, int, int] | None = None
        decomp_s = 0.0
        if active.decode_unlock and encoding == ENCODING_GAP_BP_ZSTD1:
            decompressed_gap = decompress_gap_byteplane_zstd(
                body, expected_nbytes, dtype_name
            )
            decomp_s = time.perf_counter() - t_ver

        # Acquire per-tensor gate under _cond: concurrent disjoint same-dim writes from the
        # same active sync proceed in parallel, while stale timed-out writers, overlapping
        # slices, and relay reads wait cleanly until conflicting in-flight ops finish.
        gate = self._tensor_gates[name]
        t_lock_req = time.perf_counter() if active.prof else 0.0
        with self._cond:
            while True:
                if self._active_sync is not active:
                    raise RuntimeError(
                        f"Shard for {name!r} arrived after active sync ended"
                    )
                if not gate.ranges:
                    break
                if (
                    gate.owner is active
                    and not gate.exclusive
                    and not any(_ranges_conflict(dst_slice, r) for r in gate.ranges)
                ):
                    break
                self._cond.wait()
            if active.is_full:
                active.coverage[name].check_can_mark(dst_slice)
            active.mirror_mutated = True
            gate.owner = active
            gate.exclusive = False
            gate.ranges.append(dst_slice)
            t_lock_got = time.perf_counter()

        try:
            dst = (
                mirror_tensor if dst_slice is None else mirror_tensor.narrow(*dst_slice)
            )
            contiguous = dst.is_contiguous()
            applied_in_place = False
            if not contiguous and decompressed_gap is not None:
                strided_args = _dst_bf16_strided_args(dst)
                if strided_args is not None:
                    base_ptr, n_rows, row_elems, row_stride_bytes = strided_args
                    raw, _nelems, _count, _gap_bytes = decompressed_gap
                    rc = apply_gap_bp_raw_strided(
                        base_ptr, n_rows, row_elems, row_stride_bytes, raw
                    )
                    if rc is not None:
                        applied_in_place = True
            if not applied_in_place:
                if contiguous:
                    work = dst
                elif encoding == ENCODING_FULL_RAW:
                    work = torch.empty(dst.shape, dtype=dst.dtype)
                else:
                    work = dst.contiguous()
                work_u8 = work.reshape(-1).view(torch.uint8).numpy()
                if encoding == ENCODING_FULL_RAW:
                    np.copyto(work_u8, np.frombuffer(body, dtype=np.uint8))
                elif decompressed_gap is not None:
                    raw, _nelems, count, gap_bytes = decompressed_gap
                    apply_gap_bp_raw(work_u8, raw, count=count, gap_bytes=gap_bytes)
                else:
                    apply_gap_byteplane_zstd(work_u8, body, dtype_name=dtype_name)
                if not contiguous:
                    dst.copy_(work)
            t_dec = time.perf_counter()
        except BaseException:
            with self._cond:
                gate.ranges.remove(dst_slice)
                if not gate.ranges:
                    gate.owner = None
                    gate.exclusive = False
                if self._active_sync is active:
                    self._committed_version = None
                self._cond.notify_all()
            raise

        with self._cond:
            gate.ranges.remove(dst_slice)
            if not gate.ranges:
                gate.owner = None
                gate.exclusive = False
            if self._active_sync is not active:
                self._cond.notify_all()
                raise RuntimeError(
                    f"Shard for {name!r} arrived after active sync ended"
                )
            active.shards_received += 1
            active.wire_bytes += len(payload) + (
                RELAY_HOPS_STRUCT.size if relay_hops_left is not None else 0
            )
            if active.prof:
                active.lock_wait_s += t_lock_got - t_lock_req
                active.decode_s += decomp_s + (t_dec - t_lock_got)
            else:
                active.decode_s += decomp_s + (t_dec - t_lock_got)
            active.verify_s += t_ver - t0
            active.dirty_names.add(name)
            if active.is_full:
                active.coverage[name].mark(dst_slice)
            if relay_hops_left is not None and relay_hops_left > 0:
                active.relay_pending += 1
                self._relay_queue.put(
                    _RelayShard(
                        active, relay_hops_left - 1, name, dst_slice, dict(meta)
                    )
                )
            self._cond.notify_all()

    def _pretiled_h2d_direct(
        self,
        names: list[str],
        *,
        prof_stats: dict[str, float] | None = None,
    ) -> None:
        """DMA pre-tiled T(8,128)(2,1) BF16 experts directly from pinned mirror into model weights."""
        if not names:
            return
        if self._pretiled_safety_fn is None:
            raise RuntimeError("pretiled_experts requires pretiled_safety_fn")
        rt = _get_raw_transfer()
        layout_api = getattr(torch, "tpu", None)
        if layout_api is None or not hasattr(
            layout_api, "get_device_layout_if_materialized"
        ):
            raise RuntimeError(
                "pretiled_experts requires torch.tpu.get_device_layout_if_materialized"
            )
        srcs: list[torch.Tensor] = []
        dsts: list[torch.Tensor] = []
        total_bytes = 0
        for name in names:
            spec = self._specs[name]
            target = self._pretiled_targets.get(name)
            if target is None:
                raise RuntimeError(f"Missing pretiled target for {name!r}")
            moe_layer, param_suffix, is_gate_up = target
            param = getattr(moe_layer, param_suffix, None)
            expected_first = self._ep_rank * int(spec.local_shape[0])
            if (
                param is None
                or spec.first_expert != expected_first
                or not self._pretiled_safety_fn(
                    moe_layer,
                    param,
                    ep_size=self._ep_size,
                    ep_rank=self._ep_rank,
                    is_gate_up=is_gate_up,
                    check_restored_layout=True,
                )
            ):
                raise RuntimeError(
                    f"Pretiled expert safety check failed for {name!r} "
                    f"(first_expert={spec.first_expert}, expected={expected_first}, "
                    f"tpu_gmm_pad={getattr(moe_layer, 'tpu_gmm_pad', None)!r}, "
                    f"bf16_gmm={getattr(moe_layer, 'bf16_gmm_layout_applied', None)!r})"
                )
            dst = param.data
            src = self._mirror[name]
            if (
                tuple(dst.shape) != tuple(spec.local_shape)
                or dst.dtype != torch.bfloat16
                or dst.device != self._device
            ):
                raise RuntimeError(
                    f"Pretiled target mismatch for {name!r}: "
                    f"dst=({tuple(dst.shape)}, {dst.dtype}, {dst.device}) "
                    f"spec=({tuple(spec.local_shape)}, {spec.dtype}, {self._device})"
                )
            if (
                not src.is_contiguous()
                or src.shape != dst.shape
                or src.dtype != dst.dtype
            ):
                raise RuntimeError(f"Pretiled host mirror invalid for {name!r}")
            expected_slice_bytes = (
                int(spec.local_shape[1]) * int(spec.local_shape[2]) * 2
            )
            got_slice_bytes = int(
                rt.major_slice_bytes(dst, unsafe_skip_buffer_lock=True)
            )
            if got_slice_bytes != expected_slice_bytes:
                raise RuntimeError(
                    f"Pretiled target {name!r} major_slice_bytes={got_slice_bytes} != {expected_slice_bytes}"
                )
            layout = layout_api.get_device_layout_if_materialized(dst)
            if layout is None:
                raise RuntimeError(
                    f"Pretiled target {name!r} device layout is not materialized"
                )
            norm_layout = (
                list(layout[0]),
                [list(tile) for tile in layout[1]],
                int(layout[2]),
            )
            if norm_layout != _EXPECTED_TILED_LAYOUT:
                raise RuntimeError(
                    f"Pretiled target {name!r} layout {norm_layout!r} != {_EXPECTED_TILED_LAYOUT!r}"
                )
            srcs.append(src)
            dsts.append(dst)
            total_bytes += int(spec.local_shape[0]) * expected_slice_bytes

        self._sync_device()
        t_pt0 = time.perf_counter()
        fut = rt.transfer_h2d_batch_async(srcs, dsts, unsafe_skip_buffer_lock=True)
        rt.await_all(fut)
        self._sync_device()
        dt = time.perf_counter() - t_pt0
        if prof_stats is not None:
            prof_stats["pt_h2d_s"] += dt
            prof_stats["pt_n"] += float(len(srcs))
            prof_stats["pt_bytes"] += float(total_bytes)
            prof_stats["n_raw_h2d"] += float(len(srcs))

    def _ws3d_h2d_chunk(
        self,
        ws_chunk: _WsChunk,
        *,
        dirty_set: set[str] | None = None,
        prof_stats: dict[str, float] | None = None,
        emit_grouped_experts: bool = False,
    ) -> list[tuple[str, torch.Tensor]]:
        """H2D one native-shape WeightSynchronizer chunk and emit only dirty tensors."""
        staging = [
            torch.empty(
                self._specs[name].local_shape,
                dtype=self._specs[name].dtype,
                device=self._device,
            )
            for name in ws_chunk.names
        ]
        self._sync_device()
        t_b0 = time.perf_counter() if prof_stats is not None else 0.0
        t_b1 = t_b0
        t_h1 = t_b0
        bind_done = False
        try:
            ws_chunk.ws.bind_weights([[t] for t in staging])
            bind_done = True
            t_b1 = time.perf_counter() if prof_stats is not None else 0.0
            ws_chunk.ws.h2d()
            t_h1 = time.perf_counter() if prof_stats is not None else 0.0
        finally:
            t_u0 = time.perf_counter() if prof_stats is not None else 0.0
            try:
                ws_chunk.ws.unbind_weights()
            finally:
                if prof_stats is not None:
                    t_u1 = time.perf_counter()
                    if bind_done:
                        prof_stats["ws_bind_s"] += t_b1 - t_b0
                        if t_h1 > t_b1:
                            prof_stats["ws_h2d_s"] += t_h1 - t_b1
                    else:
                        prof_stats["ws_bind_s"] += t_u0 - t_b0
                    prof_stats["ws_unbind_s"] += t_u1 - t_u0
        if prof_stats is not None:
            prof_stats["n_raw_h2d"] += len(ws_chunk.names)
            prof_stats["ws_chunks"] += 1
        weights: list[tuple[str, torch.Tensor]] = []
        for name, device_tensor in zip(ws_chunk.names, staging, strict=True):
            if dirty_set is not None and name not in dirty_set:
                continue
            spec = self._specs[name]
            if spec.first_expert is not None and not emit_grouped_experts:
                weights.extend(
                    unroll_grouped_expert(
                        spec.name, device_tensor, first_expert=spec.first_expert
                    )
                )
            else:
                weights.append((spec.name, device_tensor))
        del staging
        return weights

    def _ws_h2d_all(
        self, *, prof_stats: dict[str, float] | None = None
    ) -> list[tuple[str, torch.Tensor]]:
        assert self._ws is not None
        dsts = [
            torch.empty(
                self._mirror_num_words[name], dtype=torch.int32, device=self._device
            )
            for name in self._ws_names
        ]
        try:
            self._ws.bind_weights([[d] for d in dsts])
            self._ws.h2d()
        finally:
            self._ws.unbind_weights()
        if prof_stats is not None:
            prof_stats["n_raw_h2d"] += len(self._ws_names)
        weights: list[tuple[str, torch.Tensor]] = []
        for name, dst_i32 in zip(self._ws_names, dsts, strict=True):
            spec = self._specs[name]
            device_tensor = dst_i32.view(spec.dtype).view(spec.local_shape)
            if spec.first_expert is not None:
                weights.extend(
                    unroll_grouped_expert(
                        spec.name, device_tensor, first_expert=spec.first_expert
                    )
                )
            else:
                weights.append((spec.name, device_tensor))
        return weights

    def _selftest_packed_raw_h2d(self, rt: Any, dtype: torch.dtype) -> None:
        """Verify 1D same-dtype raw_transfer H2D is bit-exact before enabling it on slabs."""
        bit_dt = _BIT_VIEW_DTYPE[dtype.itemsize]
        pad_elems = _PACKED_RAW_PAD_BYTES // dtype.itemsize
        for n_elems in (pad_elems, pad_elems * 6):
            rng = np.random.default_rng(17 + n_elems)
            if dtype == torch.bfloat16:
                raw_arr = rng.integers(0, 65536, size=n_elems, dtype=np.uint16)
                special = np.array(
                    [
                        0x0000,
                        0x8000,
                        0x7F80,
                        0xFF80,
                        0x7FC0,
                        0x7FC1,
                        0x7F81,
                        0x0001,
                        0x0020,
                        0xFFFF,
                    ],
                    dtype=np.uint16,
                )
                raw_arr[: special.size] = special
                src = torch.from_numpy(raw_arr.view(np.int16).copy()).view(dtype)
            else:
                raw_arr = rng.integers(0, 1 << 32, size=n_elems, dtype=np.uint32)
                special = np.array(
                    [
                        0x00000000,
                        0x80000000,
                        0x7F800000,
                        0xFF800000,
                        0x7FC00000,
                        0x7FC12345,
                        0x7F800001,
                        0x00000001,
                        0xFFFFFFFF,
                    ],
                    dtype=np.uint32,
                )
                raw_arr[: special.size] = special
                src = torch.from_numpy(raw_arr.view(np.int32).copy()).view(dtype)
            src_pin = torch.empty(n_elems, dtype=dtype, device="cpu", pin_memory=True)
            src_pin.copy_(src)
            dst = torch.empty(n_elems, dtype=dtype, device=self._device)
            self._sync_device()
            fut = rt.transfer_h2d_batch_async(
                [src_pin], [dst], unsafe_skip_buffer_lock=True
            )
            rt.await_all(fut)
            self._sync_device()
            got_bits = dst.cpu().view(bit_dt).contiguous()
            ref_bits = src.view(bit_dt).contiguous()
            if not torch.equal(got_bits, ref_bits):
                raise RuntimeError(
                    f"packed raw_transfer self-test bit mismatch for dtype={dtype} n_elems={n_elems}"
                )

    def _init_packed_raw_h2d(self) -> None:
        all_dtypes = sorted(
            set(self._packed_local_slabs) | set(self._packed_gather_slabs),
            key=str,
        )
        if not all_dtypes:
            return
        try:
            rt = _get_raw_transfer()
            if not self._pretiled_experts and hasattr(rt, "set_dma_pacing"):
                rt.set_dma_pacing(
                    _PRETILED_DMA_MAX_INFLIGHT_BYTES, _PRETILED_DMA_CHUNK_BYTES
                )
        except BaseException as exc:  # noqa: BLE001 — fail closed to hoisted .to()
            logger.warning(
                "[tpu-delta-packed] TPU_DELTA_PACKED_RAW_H2D=1 raw_transfer unavailable (%s); "
                "falling back to hoisted .to()",
                exc,
            )
            return
        for dtype in all_dtypes:
            try:
                self._selftest_packed_raw_h2d(rt, dtype)
                self._packed_raw_dtypes.add(dtype)
            except BaseException as exc:  # noqa: BLE001 — fail closed to hoisted .to()
                logger.warning(
                    "[tpu-delta-packed] TPU_DELTA_PACKED_RAW_H2D=1 self-test failed for %s (%s); "
                    "falling back to hoisted .to()",
                    dtype,
                    exc,
                )

    def _transfer_packed_slabs(
        self,
        host_slabs: dict[torch.dtype, torch.Tensor],
        dtypes: list[torch.dtype],
        *,
        sync_end: bool,
    ) -> tuple[dict[torch.dtype, torch.Tensor], int]:
        """Transfer same-dtype 1D packed host slabs once via verified raw_transfer or .to()."""
        dev_slabs: dict[torch.dtype, torch.Tensor] = {}
        raw_dtypes = [dt for dt in dtypes if dt in self._packed_raw_dtypes]
        to_dtypes = [dt for dt in dtypes if dt not in self._packed_raw_dtypes]
        slab_bytes = 0
        try:
            if raw_dtypes:
                rt = _get_raw_transfer()
                srcs: list[torch.Tensor] = []
                dsts: list[torch.Tensor] = []
                for dtype in raw_dtypes:
                    host_slab = host_slabs[dtype]
                    dev_slab = torch.empty(
                        host_slab.shape, dtype=dtype, device=self._device
                    )
                    dev_slabs[dtype] = dev_slab
                    srcs.append(host_slab)
                    dsts.append(dev_slab)
                    slab_bytes += int(host_slab.numel()) * int(host_slab.element_size())
                self._sync_device()
                fut = rt.transfer_h2d_batch_async(
                    srcs, dsts, unsafe_skip_buffer_lock=True
                )
                rt.await_all(fut)
                self._sync_device()
            for dtype in to_dtypes:
                host_slab = host_slabs[dtype]
                dev_slabs[dtype] = host_slab.to(self._device, non_blocking=True)
                slab_bytes += int(host_slab.numel()) * int(host_slab.element_size())
            if to_dtypes and sync_end:
                self._sync_device()
        except BaseException:
            dev_slabs.clear()
            raise
        return dev_slabs, slab_bytes

    def _prefetch_gather_slabs(
        self,
        agreed_gather_names: list[str],
        *,
        prof_stats: dict[str, float] | None = None,
    ) -> dict[torch.dtype, torch.Tensor]:
        """Hoist each dirty gather slab H2D once per install() instead of once per chunk."""
        if not self._packed_gather_map or not agreed_gather_names:
            return {}
        use_raw = self._batch_transfer is not None and self._raw_h2d_mode in (1, 2)
        packed_dtypes: list[torch.dtype] = []
        seen: set[torch.dtype] = set()
        for name in agreed_gather_names:
            if use_raw and name in self._mirror_raw:
                continue
            entry = self._packed_gather_map.get(name)
            if entry is not None and entry[0] not in seen:
                seen.add(entry[0])
                packed_dtypes.append(entry[0])
        if not packed_dtypes:
            return {}
        t_pk0 = time.perf_counter() if prof_stats is not None else 0.0
        dev_slabs, slab_bytes = self._transfer_packed_slabs(
            self._packed_gather_slabs, packed_dtypes, sync_end=True
        )
        if prof_stats is not None:
            prof_stats["pk_gather_s"] += time.perf_counter() - t_pk0
            prof_stats["pk_slabs"] += float(len(dev_slabs))
            prof_stats["pk_gather_bytes"] += float(slab_bytes)
        return dev_slabs

    def _packed_local_h2d(
        self,
        names: list[str],
        *,
        sync_end: bool = True,
        emit_grouped_experts: bool = False,
        prof_stats: dict[str, float] | None = None,
    ) -> list[tuple[str, torch.Tensor]]:
        """Transfer each dirty local_nonexpert dtype slab once and emit only dirty views."""
        dtypes: list[torch.dtype] = []
        seen: set[torch.dtype] = set()
        for name in names:
            dtype = self._packed_local_map[name][0]
            if dtype not in seen:
                seen.add(dtype)
                dtypes.append(dtype)
        t_pk0 = time.perf_counter() if prof_stats is not None else 0.0
        dev_slabs, slab_bytes = self._transfer_packed_slabs(
            self._packed_local_slabs, dtypes, sync_end=sync_end
        )
        if prof_stats is not None:
            prof_stats["pk_local_s"] += time.perf_counter() - t_pk0
            prof_stats["pk_slabs"] += float(len(dev_slabs))
            prof_stats["pk_local_bytes"] += float(slab_bytes)
            prof_stats["n_fb_h2d"] += float(len(names))
        weights: list[tuple[str, torch.Tensor]] = []
        for name in names:
            dtype, off, numel, shape = self._packed_local_map[name]
            device_tensor = dev_slabs[dtype].narrow(0, off, numel).view(shape)
            spec = self._specs[name]
            if spec.first_expert is not None and not emit_grouped_experts:
                weights.extend(
                    unroll_grouped_expert(
                        spec.name, device_tensor, first_expert=spec.first_expert
                    )
                )
            else:
                weights.append((spec.name, device_tensor))
        dev_slabs.clear()
        return weights

    def _h2d_chunk(
        self,
        names: list[str],
        *,
        sync_end: bool = True,
        prof_stats: dict[str, float] | None = None,
    ) -> list[tuple[str, torch.Tensor]]:
        bt = self._batch_transfer
        raw_by_words: dict[int, list[str]] = {}
        fb_names: list[str] = []
        if bt is not None and self._raw_h2d_mode in (1, 2):
            for name in names:
                if name in self._mirror_raw:
                    raw_by_words.setdefault(self._mirror_num_words[name], []).append(
                        name
                    )
                else:
                    fb_names.append(name)
        else:
            fb_names = list(names)

        dev_map: dict[str, torch.Tensor] = {}
        raw_dsts: dict[str, torch.Tensor] = {}
        for name in fb_names:
            dev_map[name] = self._mirror[name].to(self._device, non_blocking=True)
        if raw_by_words:
            for group in raw_by_words.values():
                for name in group:
                    raw_dsts[name] = torch.empty(
                        self._mirror_num_words[name],
                        dtype=torch.int32,
                        device=self._device,
                    )
            # Materialize all dst buffers once so on_device_shape() is valid for raw DMA.
            self._sync_device()
            futs: list[Any] = []
            try:
                for group in raw_by_words.values():
                    futs.append(
                        bt.batch_transfer_h2d(
                            [self._mirror_raw[name] for name in group],
                            [raw_dsts[name] for name in group],
                        )
                    )
                bt.await_all(futs)
            except BaseException:
                if futs:
                    try:
                        bt.await_all(futs)
                    except Exception:
                        pass
                raise
            for name in list(raw_dsts):
                spec = self._specs[name]
                dev_map[name] = (
                    raw_dsts.pop(name).view(spec.dtype).view(spec.local_shape)
                )

        if sync_end and (fb_names or not raw_by_words):
            self._sync_device()
        if prof_stats is not None:
            prof_stats["n_raw_h2d"] += sum(len(g) for g in raw_by_words.values())
            prof_stats["n_fb_h2d"] += len(fb_names)

        weights: list[tuple[str, torch.Tensor]] = []
        for name in names:
            spec = self._specs[name]
            device_tensor = dev_map.pop(name)
            if spec.first_expert is not None:
                weights.extend(
                    unroll_grouped_expert(
                        spec.name, device_tensor, first_expert=spec.first_expert
                    )
                )
            else:
                weights.append((spec.name, device_tensor))
        return weights

    def _gather_chunk(
        self,
        names: list[str],
        *,
        sync_end: bool = True,
        batch_ag: bool = False,
        prefetched_gather_slabs: dict[torch.dtype, torch.Tensor] | None = None,
        prof_stats: dict[str, float] | None = None,
    ) -> list[tuple[str, torch.Tensor]]:
        """H2D local TP shards for `names`, verify allocation across TP, and ICI all-gather."""
        # Peak HBM during _gather_chunk is B * (1 + 1 / tp_size) because full output and local input coexist.
        t_g0 = time.perf_counter() if prof_stats is not None else 0.0
        gathered_outputs: dict[str, torch.Tensor] = {}
        gathered_inputs: dict[str, torch.Tensor] = {}
        batch_groups: dict[torch.dtype, list[tuple[str, int, int, list[int]]]] = {}
        flat_outputs: dict[torch.dtype, torch.Tensor] = {}
        flat_inputs: dict[torch.dtype, torch.Tensor] = {}
        batched_names: set[str] = set()
        raw_dsts: dict[str, torch.Tensor] = {}
        dev_inputs: dict[str, torch.Tensor] = {}
        local_packed_dev_slabs: dict[torch.dtype, torch.Tensor] = {}
        packed_gather_names: set[str] = set()
        packed_gather_bytes = 0
        t_pk0 = 0.0
        raw_by_words: dict[int, list[str]] = {}
        fb_names: list[str] = []
        bt = self._batch_transfer
        use_raw = bt is not None and self._raw_h2d_mode in (1, 2)
        alloc_error: BaseException | None = None
        try:
            batch_candidates: dict[torch.dtype, list[str]] = {}
            if batch_ag:
                by_dtype: dict[torch.dtype, list[str]] = {}
                for name in names:
                    spec = self._specs[name]
                    if (
                        len(spec.local_shape) >= 1
                        and spec.local_shape[0] * self._tp_size == spec.global_shape[0]
                    ):
                        by_dtype.setdefault(spec.dtype, []).append(name)
                for dtype, group in by_dtype.items():
                    if len(group) > 1:
                        batch_candidates[dtype] = group
                        batched_names.update(group)

            if self._packed_gather_map:
                missing_dtypes: list[torch.dtype] = []
                seen_missing: set[torch.dtype] = set()
                for name in names:
                    if not (use_raw and name in self._mirror_raw):
                        entry = self._packed_gather_map.get(name)
                        if entry is not None:
                            packed_gather_names.add(name)
                            if (
                                prefetched_gather_slabs is None
                                or entry[0] not in prefetched_gather_slabs
                            ) and entry[0] not in seen_missing:
                                seen_missing.add(entry[0])
                                missing_dtypes.append(entry[0])
                if missing_dtypes:
                    t_pk0 = time.perf_counter() if prof_stats is not None else 0.0
                    local_packed_dev_slabs, packed_gather_bytes = (
                        self._transfer_packed_slabs(
                            self._packed_gather_slabs, missing_dtypes, sync_end=False
                        )
                    )

            for name in names:
                if use_raw and name in self._mirror_raw:
                    raw_by_words.setdefault(self._mirror_num_words[name], []).append(
                        name
                    )
                    raw_dsts[name] = torch.empty(
                        self._mirror_num_words[name],
                        dtype=torch.int32,
                        device=self._device,
                    )
                elif name in packed_gather_names:
                    fb_names.append(name)
                    dtype, off, numel, _shape = self._packed_gather_map[name]
                    slab_dev = (
                        prefetched_gather_slabs[dtype]
                        if (
                            prefetched_gather_slabs is not None
                            and dtype in prefetched_gather_slabs
                        )
                        else local_packed_dev_slabs[dtype]
                    )
                    dev_inputs[name] = slab_dev.narrow(0, off, numel).view(
                        self._specs[name].local_shape
                    )
                else:
                    fb_names.append(name)
                    dev_inputs[name] = self._mirror[name].to(
                        self._device, non_blocking=True
                    )
                if name not in batched_names:
                    spec = self._specs[name]
                    gathered_outputs[name] = torch.empty(
                        spec.global_shape, dtype=spec.dtype, device=self._device
                    )

            self._sync_device()
            if prof_stats is not None and local_packed_dev_slabs:
                prof_stats["pk_gather_s"] += time.perf_counter() - t_pk0
                prof_stats["pk_slabs"] += float(len(local_packed_dev_slabs))
                prof_stats["pk_gather_bytes"] += float(packed_gather_bytes)
            if raw_by_words:
                assert bt is not None
                futs: list[Any] = []
                try:
                    for group in raw_by_words.values():
                        futs.append(
                            bt.batch_transfer_h2d(
                                [self._mirror_raw[name] for name in group],
                                [raw_dsts[name] for name in group],
                            )
                        )
                    bt.await_all(futs)
                except BaseException:
                    if futs:
                        try:
                            bt.await_all(futs)
                        except Exception:
                            pass
                    raise
                for name in list(raw_dsts):
                    spec = self._specs[name]
                    dev_inputs[name] = (
                        raw_dsts.pop(name).view(spec.dtype).view(spec.local_shape)
                    )

            for dtype, group in batch_candidates.items():
                off = 0
                meta_list: list[tuple[str, int, int, list[int]]] = []
                parts: list[torch.Tensor] = []
                for name in group:
                    spec = self._specs[name]
                    dev_in = dev_inputs.pop(name)
                    flat_len = int(dev_in.numel())
                    meta_list.append((name, off, flat_len, spec.global_shape))
                    if flat_len > 0:
                        parts.append(dev_in.reshape(-1))
                    off += flat_len
                if off > 0:
                    flat_outputs[dtype] = torch.empty(
                        (self._tp_size, off), dtype=dtype, device=self._device
                    )
                    flat_inputs[dtype] = torch.cat(parts)
                del parts
                batch_groups[dtype] = meta_list
            for name in names:
                if name not in batched_names:
                    gathered_inputs[name] = dev_inputs.pop(name)
            local_packed_dev_slabs.clear()
            if batch_candidates:
                self._sync_device()
        except BaseException as exc:  # noqa: BLE001 — synced across TP before all-gather
            gathered_outputs.clear()
            gathered_inputs.clear()
            flat_outputs.clear()
            flat_inputs.clear()
            batch_groups.clear()
            raw_dsts.clear()
            dev_inputs.clear()
            local_packed_dev_slabs.clear()
            alloc_error = exc
        if prof_stats is not None:
            prof_stats["n_raw_h2d"] += sum(len(g) for g in raw_by_words.values())
            prof_stats["n_fb_h2d"] += len(fb_names)
        t_h2d_done = time.perf_counter() if prof_stats is not None else 0.0
        try:
            agree_across_tp(
                self._tp_cpu_group,
                tp_size=self._tp_size,
                tp_rank=self._tp_rank,
                local_error=alloc_error,
                action="tpu_delta.all_gather",
            )
        except BaseException:
            gathered_outputs.clear()
            gathered_inputs.clear()
            flat_outputs.clear()
            flat_inputs.clear()
            batch_groups.clear()
            raise
        t_agree_done = time.perf_counter() if prof_stats is not None else 0.0
        result_map: dict[str, torch.Tensor] = {}
        for dtype, meta_list in batch_groups.items():
            if dtype in flat_outputs:
                flat_out = flat_outputs.pop(dtype)
                flat_in = flat_inputs.pop(dtype)
                dist.all_gather_into_tensor(
                    flat_out, flat_in, group=self._tp_device_group
                )
                del flat_in
                for name, off, flat_len, global_shape in meta_list:
                    if flat_len == 0:
                        result_map[name] = torch.empty(
                            global_shape, dtype=dtype, device=self._device
                        )
                    else:
                        result_map[name] = (
                            flat_out[:, off : off + flat_len]
                            .contiguous()
                            .view(global_shape)
                        )
                del flat_out
            else:
                for name, _off, _flat_len, global_shape in meta_list:
                    result_map[name] = torch.empty(
                        global_shape, dtype=dtype, device=self._device
                    )
        for name in names:
            if name in batched_names:
                continue
            full = gathered_outputs.pop(name)
            gather_in = gathered_inputs.pop(name)
            dist.all_gather_into_tensor(full, gather_in, group=self._tp_device_group)
            del gather_in
            result_map[name] = full
        if sync_end:
            self._sync_device()
        if prof_stats is not None:
            t_ag_done = time.perf_counter()
            prof_stats["gather_h2d_s"] += t_h2d_done - t_g0
            prof_stats["gather_agree_s"] += t_agree_done - t_h2d_done
            prof_stats["gather_ag_s"] += t_ag_done - t_agree_done
        return [(self._specs[name].name, result_map.pop(name)) for name in names]

    @torch.no_grad()
    def install(
        self,
        *,
        target_version: int,
        timeout_s: float | None = None,
        load_chunk: Callable[[list[tuple[str, torch.Tensor]]], None] | None = None,
        h2d_chunk_bytes: int = DEFAULT_H2D_CHUNK_BYTES,
        emit_grouped_experts: bool = False,
    ) -> list[tuple[str, torch.Tensor]]:
        """Wait for `target_version`, load intermediate chunks, and return the final chunk.

        `committed_version` records the host-mirror version after H2D completes; callers that
        fail while loading the returned final chunk must retire the receiver or force a full sync.
        """
        t0 = time.perf_counter()
        stream_id = ""
        dirty_names: list[str] = []
        wire_bytes = 0
        decode_s = 0.0
        lock_wait_s = 0.0
        verify_s = 0.0
        prof = _env_flag("TPU_DELTA_PROF")
        drop_mid_sync = _env_flag("TPU_DELTA_DROP_MID_SYNC")
        batch_ag = _env_flag("TPU_DELTA_BATCH_AG")
        packed_prefetch = load_chunk is not None and bool(self._packed_gather_map)
        prof_stats: dict[str, float] | None = (
            {
                "gather_h2d_s": 0.0,
                "gather_agree_s": 0.0,
                "gather_ag_s": 0.0,
                "gather_load_s": 0.0,
                "local_h2d_s": 0.0,
                "local_load_s": 0.0,
                "final_h2d_s": 0.0,
                "ws_h2d_s": 0.0,
                "ws_bind_s": 0.0,
                "ws_unbind_s": 0.0,
                "ws_chunks": 0.0,
                "n_ws_fallback": float(self._ws_fallback_count),
                "n_raw_h2d": 0.0,
                "n_fb_h2d": 0.0,
                "pt_h2d_s": 0.0,
                "pt_n": 0.0,
                "pt_bytes": 0.0,
                "pk_local_s": 0.0,
                "pk_gather_s": 0.0,
                "pk_slabs": 0.0,
                "pk_local_bytes": 0.0,
                "pk_gather_bytes": 0.0,
            }
            if prof
            else None
        )
        entered_h2d = False
        abort_clients: list[socket.socket] = []
        close_relay = False
        local_error: BaseException | None = None
        try:
            if type(target_version) is not int or not 1 <= target_version <= _MAX_U32:
                raise ValueError(
                    f"target_version must be an integer in [1, {_MAX_U32}], got {target_version!r}"
                )
            if type(h2d_chunk_bytes) is not int or h2d_chunk_bytes <= 0:
                raise ValueError(
                    f"h2d_chunk_bytes must be a positive integer, got {h2d_chunk_bytes!r}"
                )
            if timeout_s is None:
                deadline_s = self._transfer_timeout_s
            elif (
                isinstance(timeout_s, bool)
                or not isinstance(timeout_s, (int, float))
                or not math.isfinite(timeout_s)
                or timeout_s <= 0
            ):
                raise ValueError(
                    f"timeout_s must be a finite positive number, got {timeout_s!r}"
                )
            else:
                deadline_s = float(timeout_s)
            deadline = time.monotonic() + deadline_s

            with self._cond:
                active = self._active_sync
                if active is None or active.target_version != target_version:
                    raise RuntimeError(
                        f"tpu_delta.install target_version={target_version} has no matching active begin_receive"
                    )
                while True:
                    if self._shutdown:
                        self._active_sync = None
                        self._committed_version = None
                        self._cond.notify_all()
                        self._abort_relay_sock(active)
                        raise RuntimeError(
                            f"tpu-delta receiver {self._job_name}/{self._tp_rank} shut down during install"
                        )
                    if self._active_sync is not active:
                        raise RuntimeError(
                            f"tpu-delta receiver {self._job_name}/{self._tp_rank} active sync changed during install"
                        )
                    if active.error is not None:
                        self._active_sync = None
                        if active.mirror_mutated:
                            self._committed_version = None
                        self._cond.notify_all()
                        self._abort_relay_sock(active)
                        abort_clients = self._snapshot_and_mark_clients_aborted()
                        raise RuntimeError(
                            f"tpu-delta receiver {self._job_name}/{self._tp_rank} failed receiving "
                            f"version {target_version}: {active.error}"
                        ) from active.error
                    if active.done_senders.keys() == active.expected_senders:
                        expected_total = sum(active.done_senders.values())
                        if (
                            active.shards_received == expected_total
                            and active.relay_pending == 0
                        ):
                            break
                        if active.shards_received > expected_total:
                            self._active_sync = None
                            self._committed_version = None
                            self._cond.notify_all()
                            self._abort_relay_sock(active)
                            abort_clients = self._snapshot_and_mark_clients_aborted()
                            raise RuntimeError(
                                f"tpu-delta receiver {self._job_name}/{self._tp_rank} received "
                                f"{active.shards_received} shards, expected {expected_total}"
                            )
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self._active_sync = None
                        if active.mirror_mutated:
                            self._committed_version = None
                        self._cond.notify_all()
                        self._abort_relay_sock(active)
                        abort_clients = self._snapshot_and_mark_clients_aborted()
                        raise TimeoutError(
                            f"tpu-delta receiver {self._job_name}/{self._tp_rank} timed out after "
                            f"{deadline_s:.1f}s waiting for version {target_version} "
                            f"(done={len(active.done_senders)}/{len(active.expected_senders)}, "
                            f"shards={active.shards_received}, relay_pending={active.relay_pending})"
                        )
                    self._cond.wait(timeout=remaining)

                if active.is_full:
                    incomplete = [
                        name
                        for name, cov in active.coverage.items()
                        if not cov.is_complete()
                    ]
                    if incomplete:
                        self._active_sync = None
                        self._committed_version = None
                        self._cond.notify_all()
                        self._abort_relay_sock(active)
                        abort_clients = self._snapshot_and_mark_clients_aborted()
                        raise ValueError(
                            f"Full sync incomplete on {self._job_name}/{self._tp_rank}: "
                            f"{len(incomplete)} tensors missing/misaligned (e.g. {incomplete[:5]})"
                        )

                # Clear _committed_version before H2D so a partial/failed H2D forces a full re-anchor.
                stream_id = active.stream_id
                dirty_names = sorted(active.dirty_names)
                wire_bytes = active.wire_bytes
                decode_s = active.decode_s
                lock_wait_s = active.lock_wait_s
                verify_s = active.verify_s
                prof = prof or active.prof
                close_relay = active.relay_next_addr is not None
                self._committed_version = None
                self._active_sync = None
                self._in_h2d = True
                entered_h2d = True
        except BaseException as exc:  # noqa: BLE001 — synced across TP when gather_on_tp is active
            local_error = exc
        finally:
            if abort_clients:
                self._shutdown_sockets(abort_clients)
            if close_relay:
                # Close outbound relay sockets after full syncs to avoid stale NAT resets.
                self._close_relay_sock()

        t_wait = time.perf_counter()
        final_weights: list[tuple[str, torch.Tensor]] = []
        chunk_count = 0
        agreed_gather_names: list[str] = []
        any_local = False
        already_agreed_failure = False
        h2d_ok = False
        commit_error: BaseException | None = None
        try:
            if self._tp_gathered_count:
                # Agree on gather names, chunk config, and whether any rank has local tensors so
                # every TP rank enters the exact same lockstep collectives (no asymmetric hang).
                local_gather_dirty = [
                    n for n in dirty_names if self._specs[n].gather_on_tp
                ]
                local_dirty_names = [
                    n for n in dirty_names if not self._specs[n].gather_on_tp
                ]
                try:
                    per_rank_state = agree_across_tp(
                        self._tp_cpu_group,
                        tp_size=self._tp_size,
                        tp_rank=self._tp_rank,
                        local_error=local_error,
                        action="tpu_delta.install",
                        state=(
                            local_gather_dirty,
                            h2d_chunk_bytes,
                            load_chunk is not None,
                            bool(local_dirty_names),
                            (batch_ag, packed_prefetch),
                        ),
                    )
                except BaseException:
                    already_agreed_failure = True
                    # Keep every TP rank's committed_version in lockstep (None -> force full re-anchor).
                    with self._cond:
                        self._committed_version = None
                    raise
                chunk_bytes_set = {s[1] for s in per_rank_state}
                load_chunk_flags = {s[2] for s in per_rank_state}
                if len(chunk_bytes_set) != 1 or len(load_chunk_flags) != 1:
                    raise ValueError(
                        "TP ranks disagreed on tpu_delta.install chunk settings: "
                        f"h2d_chunk_bytes={chunk_bytes_set}, has_load_chunk={load_chunk_flags}"
                    )
                agreed_gather_names = sorted({n for s in per_rank_state for n in s[0]})
                # Batching changes device collective shapes. Packed prefetch adds a CPU collective.
                gather_modes = {s[4] for s in per_rank_state}
                if agreed_gather_names and len(gather_modes) != 1:
                    raise ValueError(
                        "TP ranks disagreed on tpu_delta.install gather settings: "
                        f"(batch_ag, packed_prefetch)={sorted(gather_modes)}"
                    )
                any_local = any(s[3] for s in per_rank_state)
            else:
                if local_error is not None:
                    raise local_error
                agreed_gather_names = []
                local_dirty_names = dirty_names
                any_local = bool(local_dirty_names)

            if prof and prof_stats is None:
                prof_stats = {
                    "gather_h2d_s": 0.0,
                    "gather_agree_s": 0.0,
                    "gather_ag_s": 0.0,
                    "gather_load_s": 0.0,
                    "local_h2d_s": 0.0,
                    "local_load_s": 0.0,
                    "final_h2d_s": 0.0,
                    "ws_h2d_s": 0.0,
                    "ws_bind_s": 0.0,
                    "ws_unbind_s": 0.0,
                    "ws_chunks": 0.0,
                    "n_ws_fallback": float(self._ws_fallback_count),
                    "n_raw_h2d": 0.0,
                    "n_fb_h2d": 0.0,
                    "pt_h2d_s": 0.0,
                    "pt_n": 0.0,
                    "pt_bytes": 0.0,
                    "pk_local_s": 0.0,
                    "pk_gather_s": 0.0,
                    "pk_slabs": 0.0,
                    "pk_local_bytes": 0.0,
                    "pk_gather_bytes": 0.0,
                }
            local_dirty_set = set(local_dirty_names)
            dirty_pretiled_names = (
                [n for n in local_dirty_names if n in self._pretiled_names]
                if self._pretiled_names
                else []
            )
            dirty_packed_local = (
                [n for n in local_dirty_names if n in self._packed_local_map]
                if self._packed_local_map
                else []
            )
            dirty_ws_chunks = (
                [
                    c
                    for c in self._ws_chunks
                    if not c.name_set.isdisjoint(local_dirty_set)
                ]
                if self._raw_h2d_mode == 3
                else []
            )
            use_ws_all = (
                self._raw_h2d_mode == 2
                and self._ws is not None
                and bool(self._ws_names)
                and self._ws_name_set.issubset(local_dirty_names)
                and (load_chunk is None or self._ws_total_bytes <= h2d_chunk_bytes)
            )
            if load_chunk is None:
                rem_local_names = [
                    n
                    for n in local_dirty_names
                    if n not in self._ws_name_set
                    and n not in self._pretiled_names
                    and n not in self._packed_local_map
                ]
                gather_chunks = [agreed_gather_names] if agreed_gather_names else []
                local_chunks = [rem_local_names] if rem_local_names else []
                chunk_count = (
                    len(gather_chunks)
                    + len(dirty_ws_chunks)
                    + int(bool(dirty_packed_local))
                    + len(local_chunks)
                    + int(bool(dirty_pretiled_names))
                )
                if gather_chunks:
                    final_weights.extend(
                        self._gather_chunk(
                            gather_chunks[0],
                            sync_end=not drop_mid_sync,
                            batch_ag=batch_ag,
                            prof_stats=prof_stats,
                        )
                    )
                if (
                    dirty_ws_chunks
                    or dirty_packed_local
                    or local_chunks
                    or dirty_pretiled_names
                ):
                    t_lh0 = time.perf_counter() if prof_stats is not None else 0.0
                    if dirty_ws_chunks:
                        for ws_chunk in dirty_ws_chunks:
                            final_weights.extend(
                                self._ws3d_h2d_chunk(
                                    ws_chunk,
                                    dirty_set=local_dirty_set,
                                    prof_stats=prof_stats,
                                    emit_grouped_experts=emit_grouped_experts,
                                )
                            )
                    elif use_ws_all:
                        final_weights.extend(self._ws_h2d_all(prof_stats=prof_stats))
                    if dirty_packed_local:
                        final_weights.extend(
                            self._packed_local_h2d(
                                dirty_packed_local,
                                sync_end=not drop_mid_sync,
                                emit_grouped_experts=emit_grouped_experts,
                                prof_stats=prof_stats,
                            )
                        )
                    if local_chunks:
                        final_weights.extend(
                            self._h2d_chunk(
                                local_chunks[0],
                                sync_end=not drop_mid_sync,
                                prof_stats=prof_stats,
                            )
                        )
                    if dirty_pretiled_names:
                        self._pretiled_h2d_direct(
                            dirty_pretiled_names, prof_stats=prof_stats
                        )
                    if prof_stats is not None:
                        prof_stats["final_h2d_s"] += time.perf_counter() - t_lh0
            else:
                # Run gather chunks first in lockstep across TP; if no rank has local tensors,
                # return the last gather chunk so plugin_weight_update still receives weights.
                gather_chunks = _split_h2d_chunks(
                    agreed_gather_names, self._specs, h2d_chunk_bytes
                )
                rem_local_names = (
                    [
                        n
                        for n in local_dirty_names
                        if n not in self._ws_name_set
                        and n not in self._pretiled_names
                        and n not in self._packed_local_map
                    ]
                    if (
                        use_ws_all
                        or dirty_ws_chunks
                        or self._pretiled_names
                        or self._packed_local_map
                    )
                    else local_dirty_names
                )
                local_chunks = _split_h2d_chunks(
                    rem_local_names, self._specs, h2d_chunk_bytes
                )
                chunk_count = (
                    len(gather_chunks)
                    + int(use_ws_all)
                    + len(dirty_ws_chunks)
                    + int(bool(dirty_packed_local))
                    + len(local_chunks)
                    + int(bool(dirty_pretiled_names))
                )
                inline_gather = gather_chunks if any_local else gather_chunks[:-1]
                prefetched_gather_slabs: dict[torch.dtype, torch.Tensor] = {}
                try:
                    if gather_chunks and packed_prefetch:
                        prefetch_error: BaseException | None = None
                        try:
                            prefetched_gather_slabs = self._prefetch_gather_slabs(
                                agreed_gather_names, prof_stats=prof_stats
                            )
                        except BaseException as exc:  # noqa: BLE001 — agree across TP
                            prefetched_gather_slabs.clear()
                            prefetch_error = exc
                        if self._tp_gathered_count:
                            try:
                                agree_across_tp(
                                    self._tp_cpu_group,
                                    tp_size=self._tp_size,
                                    tp_rank=self._tp_rank,
                                    local_error=prefetch_error,
                                    action="tpu_delta.prefetch_gather",
                                )
                            except BaseException:
                                prefetched_gather_slabs.clear()
                                already_agreed_failure = True
                                with self._cond:
                                    self._committed_version = None
                                raise
                        elif prefetch_error is not None:
                            raise prefetch_error
                    for chunk_names in inline_gather:
                        chunk_error: BaseException | None = None
                        try:
                            chunk_weights = self._gather_chunk(
                                chunk_names,
                                sync_end=not drop_mid_sync,
                                batch_ag=batch_ag,
                                prefetched_gather_slabs=prefetched_gather_slabs,
                                prof_stats=prof_stats,
                            )
                            t_gl0 = (
                                time.perf_counter() if prof_stats is not None else 0.0
                            )
                            load_chunk(chunk_weights)
                            # Drain deferred H2D/load ops so this chunk's HBM is freed before the next chunk allocates.
                            self._sync_device()
                            if prof_stats is not None:
                                prof_stats["gather_load_s"] += (
                                    time.perf_counter() - t_gl0
                                )
                            del chunk_weights
                        except BaseException as exc:  # noqa: BLE001 — agree across TP before next chunk
                            chunk_error = exc
                        if self._tp_gathered_count:
                            try:
                                agree_across_tp(
                                    self._tp_cpu_group,
                                    tp_size=self._tp_size,
                                    tp_rank=self._tp_rank,
                                    local_error=chunk_error,
                                    action="tpu_delta.install_chunk",
                                )
                            except BaseException:
                                already_agreed_failure = True
                                with self._cond:
                                    self._committed_version = None
                                raise
                        elif chunk_error is not None:
                            raise chunk_error
                    if not any_local and gather_chunks:
                        t_fh0 = time.perf_counter() if prof_stats is not None else 0.0
                        final_weights = self._gather_chunk(
                            gather_chunks[-1],
                            sync_end=not drop_mid_sync,
                            batch_ag=batch_ag,
                            prefetched_gather_slabs=prefetched_gather_slabs,
                            prof_stats=prof_stats,
                        )
                        if prof_stats is not None:
                            prof_stats["final_h2d_s"] += time.perf_counter() - t_fh0
                finally:
                    prefetched_gather_slabs.clear()
                if any_local or not gather_chunks:
                    # Rank-local chunks run without per-chunk TP barriers so asymmetric EP counts never hang.
                    if dirty_ws_chunks:
                        inline_ws_chunks = (
                            dirty_ws_chunks
                            if (local_chunks or dirty_packed_local)
                            else dirty_ws_chunks[:-1]
                        )
                        for ws_chunk in inline_ws_chunks:
                            t_lh0 = (
                                time.perf_counter() if prof_stats is not None else 0.0
                            )
                            chunk_weights = self._ws3d_h2d_chunk(
                                ws_chunk,
                                dirty_set=local_dirty_set,
                                prof_stats=prof_stats,
                                emit_grouped_experts=emit_grouped_experts,
                            )
                            t_ll0 = (
                                time.perf_counter() if prof_stats is not None else 0.0
                            )
                            load_chunk(chunk_weights)
                            self._sync_device()
                            if prof_stats is not None:
                                t_ll1 = time.perf_counter()
                                prof_stats["local_h2d_s"] += t_ll0 - t_lh0
                                prof_stats["local_load_s"] += t_ll1 - t_ll0
                            del chunk_weights
                        if not local_chunks and not dirty_packed_local:
                            t_fh0 = (
                                time.perf_counter() if prof_stats is not None else 0.0
                            )
                            final_weights = self._ws3d_h2d_chunk(
                                dirty_ws_chunks[-1],
                                dirty_set=local_dirty_set,
                                prof_stats=prof_stats,
                                emit_grouped_experts=emit_grouped_experts,
                            )
                            if prof_stats is not None:
                                prof_stats["final_h2d_s"] += time.perf_counter() - t_fh0
                    elif use_ws_all:
                        t_lh0 = time.perf_counter() if prof_stats is not None else 0.0
                        ws_weights = self._ws_h2d_all(prof_stats=prof_stats)
                        if local_chunks or dirty_packed_local:
                            t_ll0 = (
                                time.perf_counter() if prof_stats is not None else 0.0
                            )
                            load_chunk(ws_weights)
                            self._sync_device()
                            if prof_stats is not None:
                                t_ll1 = time.perf_counter()
                                prof_stats["local_h2d_s"] += t_ll0 - t_lh0
                                prof_stats["local_load_s"] += t_ll1 - t_ll0
                            del ws_weights
                        else:
                            final_weights = ws_weights
                            if prof_stats is not None:
                                prof_stats["final_h2d_s"] += time.perf_counter() - t_lh0
                    if dirty_packed_local:
                        if local_chunks:
                            t_lh0 = (
                                time.perf_counter() if prof_stats is not None else 0.0
                            )
                            packed_weights = self._packed_local_h2d(
                                dirty_packed_local,
                                sync_end=not drop_mid_sync,
                                emit_grouped_experts=emit_grouped_experts,
                                prof_stats=prof_stats,
                            )
                            t_ll0 = (
                                time.perf_counter() if prof_stats is not None else 0.0
                            )
                            load_chunk(packed_weights)
                            self._sync_device()
                            if prof_stats is not None:
                                t_ll1 = time.perf_counter()
                                prof_stats["local_h2d_s"] += t_ll0 - t_lh0
                                prof_stats["local_load_s"] += t_ll1 - t_ll0
                            del packed_weights
                        else:
                            t_fh0 = (
                                time.perf_counter() if prof_stats is not None else 0.0
                            )
                            final_weights = self._packed_local_h2d(
                                dirty_packed_local,
                                sync_end=not drop_mid_sync,
                                emit_grouped_experts=emit_grouped_experts,
                                prof_stats=prof_stats,
                            )
                            if prof_stats is not None:
                                prof_stats["final_h2d_s"] += time.perf_counter() - t_fh0
                    for chunk_names in local_chunks[:-1]:
                        t_lh0 = time.perf_counter() if prof_stats is not None else 0.0
                        chunk_weights = self._h2d_chunk(
                            chunk_names,
                            sync_end=not drop_mid_sync,
                            prof_stats=prof_stats,
                        )
                        t_ll0 = time.perf_counter() if prof_stats is not None else 0.0
                        load_chunk(chunk_weights)
                        self._sync_device()
                        if prof_stats is not None:
                            t_ll1 = time.perf_counter()
                            prof_stats["local_h2d_s"] += t_ll0 - t_lh0
                            prof_stats["local_load_s"] += t_ll1 - t_ll0
                        del chunk_weights
                    if local_chunks:
                        t_fh0 = time.perf_counter() if prof_stats is not None else 0.0
                        final_weights = self._h2d_chunk(
                            local_chunks[-1],
                            sync_end=not drop_mid_sync,
                            prof_stats=prof_stats,
                        )
                        if prof_stats is not None:
                            prof_stats["final_h2d_s"] += time.perf_counter() - t_fh0
                    if dirty_pretiled_names:
                        self._pretiled_h2d_direct(
                            dirty_pretiled_names, prof_stats=prof_stats
                        )
            h2d_ok = True
        except BaseException as exc:  # noqa: BLE001 — agreed across TP before committing version
            if already_agreed_failure or not self._tp_gathered_count:
                raise
            commit_error = exc
        finally:
            if entered_h2d:
                if not h2d_ok:
                    try:
                        # Drain queued H2D DMAs before shutdown() frees pinned _mirror.
                        self._sync_device()
                    except Exception:  # noqa: BLE001
                        logger.exception(
                            "tpu-delta receiver %s/%d failed draining device after H2D error",
                            self._job_name,
                            self._tp_rank,
                        )
                with self._cond:
                    self._in_h2d = False
                    self._cond.notify_all()
        t_h2d = time.perf_counter()

        if commit_error is None:
            with self._cond:
                if self._shutdown:
                    commit_error = RuntimeError(
                        f"tpu-delta receiver {self._job_name}/{self._tp_rank} shut down during H2D"
                    )
        per_commit: list[Any] | None = None
        if self._tp_gathered_count:
            commit_state = (
                (
                    self._tp_rank,
                    t_h2d - t_wait,
                    prof_stats["local_load_s"],
                    prof_stats["ws_h2d_s"],
                    prof_stats["final_h2d_s"],
                    decode_s,
                    lock_wait_s,
                    prof_stats["pt_h2d_s"],
                )
                if prof_stats is not None
                else None
            )
            try:
                per_commit = agree_across_tp(
                    self._tp_cpu_group,
                    tp_size=self._tp_size,
                    tp_rank=self._tp_rank,
                    local_error=commit_error,
                    action="tpu_delta.install_commit",
                    state=commit_state,
                )
            except BaseException:
                with self._cond:
                    self._committed_version = None
                raise
        elif commit_error is not None:
            raise commit_error
        t_commit = time.perf_counter()

        with self._cond:
            if self._shutdown:
                self._committed_version = None
                raise RuntimeError(
                    f"tpu-delta receiver {self._job_name}/{self._tp_rank} shut down during H2D"
                )
            self._stream_id = stream_id
            self._committed_version = target_version

        if self._tp_rank == 0:
            logger.info(
                "[tpu-delta] receiver %s/0 v=%d wait=%.3fs h2d=%.3fs dirty=%d/%d gathered=%d chunks=%d "
                "wire=%.3fMB sum_dec=%.3fs sum_adler=%.3fs",
                self._job_name,
                target_version,
                t_wait - t0,
                t_h2d - t_wait,
                len(dirty_names),
                len(self._specs),
                len(agreed_gather_names),
                chunk_count,
                wire_bytes / 1e6,
                decode_s,
                verify_s,
            )
            if prof_stats is not None:
                logger.info(
                    "[tpu-delta-prof] receiver %s/0 v=%d lock_wait=%.3fs dec=%.3fs ver=%.3fs "
                    "g_h2d=%.3fs g_agree=%.3fs g_ag=%.3fs g_load=%.3fs l_h2d=%.3fs l_load=%.3fs fin_h2d=%.3fs "
                    "ws_h2d_s=%.3fs ws_bind_s=%.3fs ws_unbind_s=%.3fs ws_chunks=%d n_ws_fallback=%d "
                    "raw_h2d=%d fb_h2d=%d",
                    self._job_name,
                    target_version,
                    lock_wait_s,
                    decode_s,
                    verify_s,
                    prof_stats["gather_h2d_s"],
                    prof_stats["gather_agree_s"],
                    prof_stats["gather_ag_s"],
                    prof_stats["gather_load_s"],
                    prof_stats["local_h2d_s"],
                    prof_stats["local_load_s"],
                    prof_stats["final_h2d_s"],
                    prof_stats["ws_h2d_s"],
                    prof_stats["ws_bind_s"],
                    prof_stats["ws_unbind_s"],
                    int(prof_stats["ws_chunks"]),
                    int(prof_stats["n_ws_fallback"]),
                    int(prof_stats["n_raw_h2d"]),
                    int(prof_stats["n_fb_h2d"]),
                )
                if self._pretiled_experts or int(prof_stats["pt_n"]) > 0:
                    logger.info(
                        "[tpu-delta-pretiled] receiver %s/0 v=%d n=%d bytes=%d pt_h2d=%.3fs",
                        self._job_name,
                        target_version,
                        int(prof_stats["pt_n"]),
                        int(prof_stats["pt_bytes"]),
                        prof_stats["pt_h2d_s"],
                    )
                if self._packed_local_slabs or self._packed_gather_slabs:
                    logger.info(
                        "[tpu-delta-packed] receiver %s/0 v=%d slabs=%d local=%.1fMB/%.3fs gather=%.1fMB/%.3fs",
                        self._job_name,
                        target_version,
                        int(prof_stats["pk_slabs"]),
                        prof_stats["pk_local_bytes"] / 1e6,
                        prof_stats["pk_local_s"],
                        prof_stats["pk_gather_bytes"] / 1e6,
                        prof_stats["pk_gather_s"],
                    )
                if per_commit and all(
                    isinstance(x, tuple) and len(x) in (7, 8) for x in per_commit
                ):
                    h_min = min(per_commit, key=lambda x: x[1])
                    h_max = max(per_commit, key=lambda x: x[1])
                    ll_max = max(per_commit, key=lambda x: x[2])
                    ws_max = max(per_commit, key=lambda x: x[3])
                    fin_max = max(per_commit, key=lambda x: x[4])
                    dec_max = max(per_commit, key=lambda x: x[5])
                    lw_max = max(per_commit, key=lambda x: x[6])
                    pt_suffix = ""
                    if all(len(x) == 8 for x in per_commit):
                        pt_max = max(per_commit, key=lambda x: x[7])
                        pt_suffix = f" pt_max={pt_max[7]:.3f}(r{int(pt_max[0])})"
                    logger.info(
                        "[tpu-delta-tp16] v=%d commit_wait=%.3fs h2d_minmax=%.3f/%.3f(r%d) "
                        "l_load_max=%.3f(r%d) ws_max=%.3f(r%d) fin_max=%.3f(r%d) "
                        "dec_max=%.3f(r%d) lw_max=%.3f(r%d)%s",
                        target_version,
                        t_commit - t_h2d,
                        h_min[1],
                        h_max[1],
                        int(h_max[0]),
                        ll_max[2],
                        int(ll_max[0]),
                        ws_max[3],
                        int(ws_max[0]),
                        fin_max[4],
                        int(fin_max[0]),
                        dec_max[5],
                        int(dec_max[0]),
                        lw_max[6],
                        int(lw_max[0]),
                        pt_suffix,
                    )
        return final_weights

    def shutdown(self) -> None:
        with self._clients_lock:
            self._shutdown = True
            clients = list(self._client_sockets)
            self._client_sockets.clear()
            self._aborted_sockets.clear()
        with self._relay_sock_lock:
            self._shutdown = True
        with self._cond:
            self._shutdown = True
            self._active_sync = None
            self._committed_version = None
            self._cond.notify_all()
        self._shutdown_sockets(clients)
        server, self._server = self._server, None
        server_thread, self._server_thread = self._server_thread, None
        if server is not None:
            if server_thread is not None:
                try:
                    server.shutdown()
                except Exception:
                    pass
            try:
                server.server_close()
            except Exception:
                pass
        self._abort_relay_sock()
        relay_thread = self._relay_thread
        if relay_thread is not None:
            self._relay_queue.put(None)
            if threading.current_thread() is not relay_thread:
                relay_thread.join(timeout=2.0)
            if not relay_thread.is_alive():
                self._close_relay_sock()
        with self._cond:
            while self._in_h2d:
                self._cond.wait(timeout=0.1)
        self._mirror.clear()
        self._mirror_raw.clear()
        self._mirror_num_words.clear()
        self._packed_local_slabs.clear()
        self._packed_local_map.clear()
        self._packed_gather_slabs.clear()
        self._packed_gather_map.clear()
        self._packed_raw_dtypes.clear()
        ws, self._ws = self._ws, None
        ws_chunks, self._ws_chunks = self._ws_chunks, []
        self._ws_names.clear()
        self._ws_name_set.clear()
        self._ws_total_bytes = 0
        self._ws_fallback_count = 0
        if ws is not None:
            try:
                ws.unbind_weights()
            except Exception:
                pass
            ws.shutdown()
        for chunk in ws_chunks:
            try:
                chunk.ws.unbind_weights()
            except Exception:
                pass
            chunk.ws.shutdown()


def _register_endpoint(
    controller_address: str, payload: dict[str, Any], *, timeout_s: float
) -> None:
    url = f"http://{controller_address}/register"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        if resp.status != 200:
            raise RuntimeError(
                f"tpu-delta registration failed at {url}: HTTP {resp.status}"
            )
