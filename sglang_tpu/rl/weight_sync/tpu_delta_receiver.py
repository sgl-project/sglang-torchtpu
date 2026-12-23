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
    apply_gap_byteplane_zstd,
    decode_shard_payload,
    encode_shard_header,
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
    verify_s: float = 0.0
    mirror_mutated: bool = False
    relay_next_addr: str | None = None
    relay_mode: bool | None = None
    relay_pending: int = 0
    error: BaseException | None = None


class _ThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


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
        use_pinned = self._device.type != "cpu"
        # Each rank mirrors its local HF/EP/TP shard in host DRAM.
        self._mirror: dict[str, torch.Tensor] = {
            name: torch.zeros(
                spec.local_shape, dtype=spec.dtype, device="cpu", pin_memory=use_pinned
            )
            for name, spec in self._specs.items()
        }
        # Lock order: tensor lock -> _cond -> _relay_sock_lock -> _clients_lock.
        self._tensor_locks: dict[str, threading.Lock] = {
            name: threading.Lock() for name in names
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
            if bind_ip.startswith("[") and bind_ip.endswith("]"):
                bind_host = bind_ip[1:-1]
            else:
                bind_host = bind_ip
            if not bind_host or any(ch.isspace() or ch in "[]" for ch in bind_host):
                raise ValueError(f"Invalid bind_ip={bind_ip!r}")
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
            "(%d tensors, tp_sharded=%d, %.1f MiB %s CPU mirror)",
            job_name,
            tp_rank,
            ep_rank,
            ep_size,
            self._data_addr,
            len(self._specs),
            self._tp_gathered_count,
            total_mb,
            "pinned" if use_pinned else "pageable",
        )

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
                    with self._tensor_locks[item.name]:
                        with self._cond:
                            if (
                                self._shutdown
                                or self._active_sync is not active
                                or active.error is not None
                            ):
                                stale = True
                        if not stale:
                            mirror_tensor = self._mirror[item.name]
                            dst = (
                                mirror_tensor
                                if item.dst_slice is None
                                else mirror_tensor.narrow(*item.dst_slice)
                            )
                            if dst.is_contiguous():
                                raw: bytes | memoryview = (
                                    dst.reshape(-1).view(torch.uint8).numpy().tobytes()
                                )
                            else:
                                raw = memoryview(
                                    dst.contiguous()
                                    .reshape(-1)
                                    .view(torch.uint8)
                                    .numpy()
                                )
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

    def begin_receive(
        self,
        *,
        stream_id: str,
        base_version: int,
        target_version: int,
        is_full: bool,
        expected_senders: list[int],
        relay_next_addr: str | None = None,
    ) -> None:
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

        # Acquire t_lock before re-checking _active_sync so a stale writer from a timed-out
        # sync cannot overwrite bytes written by a subsequent full recovery sync.
        t_lock = self._tensor_locks[name]
        with t_lock:
            with self._cond:
                if self._active_sync is not active:
                    raise RuntimeError(
                        f"Shard for {name!r} arrived after active sync ended"
                    )
                if active.is_full:
                    active.coverage[name].check_can_mark(dst_slice)
                active.mirror_mutated = True

            dst = (
                mirror_tensor if dst_slice is None else mirror_tensor.narrow(*dst_slice)
            )
            contiguous = dst.is_contiguous()
            if contiguous:
                work = dst
            elif encoding == ENCODING_FULL_RAW:
                work = torch.empty(dst.shape, dtype=dst.dtype)
            else:
                work = dst.contiguous()
            work_u8 = work.reshape(-1).view(torch.uint8).numpy()
            try:
                if encoding == ENCODING_FULL_RAW:
                    np.copyto(work_u8, np.frombuffer(body, dtype=np.uint8))
                else:
                    apply_gap_byteplane_zstd(work_u8, body, dtype_name=dtype_name)
                if not contiguous:
                    dst.copy_(work)
            except BaseException:
                with self._cond:
                    if self._active_sync is active:
                        self._committed_version = None
                raise
            t_dec = time.perf_counter()

            with self._cond:
                if self._active_sync is not active:
                    raise RuntimeError(
                        f"Shard for {name!r} arrived after active sync ended"
                    )
                active.shards_received += 1
                active.wire_bytes += len(payload) + (
                    RELAY_HOPS_STRUCT.size if relay_hops_left is not None else 0
                )
                active.decode_s += t_dec - t_ver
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

    def _h2d_chunk(self, names: list[str]) -> list[tuple[str, torch.Tensor]]:
        weights: list[tuple[str, torch.Tensor]] = []
        for name in names:
            spec = self._specs[name]
            device_tensor = self._mirror[name].to(self._device, non_blocking=True)
            if spec.first_expert is not None:
                weights.extend(
                    unroll_grouped_expert(
                        spec.name, device_tensor, first_expert=spec.first_expert
                    )
                )
            else:
                weights.append((spec.name, device_tensor))
        self._sync_device()
        return weights

    def _gather_chunk(self, names: list[str]) -> list[tuple[str, torch.Tensor]]:
        """H2D local TP shards for `names`, verify allocation across TP, and ICI all-gather."""
        # Peak HBM during _gather_chunk is B * (1 + 1 / tp_size) because full output and local input coexist.
        gathered_outputs: dict[str, torch.Tensor] = {}
        gathered_inputs: dict[str, torch.Tensor] = {}
        alloc_error: BaseException | None = None
        try:
            for name in names:
                spec = self._specs[name]
                gathered_outputs[name] = torch.empty(
                    spec.global_shape, dtype=spec.dtype, device=self._device
                )
                gathered_inputs[name] = self._mirror[name].to(
                    self._device, non_blocking=True
                )
            self._sync_device()
        except BaseException as exc:  # noqa: BLE001 — synced across TP before all-gather
            gathered_outputs.clear()
            gathered_inputs.clear()
            alloc_error = exc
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
            raise
        weights: list[tuple[str, torch.Tensor]] = []
        for name in names:
            full = gathered_outputs.pop(name)
            gather_in = gathered_inputs.pop(name)
            dist.all_gather_into_tensor(full, gather_in, group=self._tp_device_group)
            del gather_in
            weights.append((self._specs[name].name, full))
        self._sync_device()
        return weights

    @torch.no_grad()
    def install(
        self,
        *,
        target_version: int,
        timeout_s: float | None = None,
        load_chunk: Callable[[list[tuple[str, torch.Tensor]]], None] | None = None,
        h2d_chunk_bytes: int = DEFAULT_H2D_CHUNK_BYTES,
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
        verify_s = 0.0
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
                verify_s = active.verify_s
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
                any_local = any(s[3] for s in per_rank_state)
            else:
                if local_error is not None:
                    raise local_error
                agreed_gather_names = []
                local_dirty_names = dirty_names
                any_local = bool(local_dirty_names)

            if load_chunk is None:
                gather_chunks = [agreed_gather_names] if agreed_gather_names else []
                local_chunks = [local_dirty_names] if local_dirty_names else []
                chunk_count = 1 if (gather_chunks or local_chunks) else 0
                if gather_chunks:
                    final_weights.extend(self._gather_chunk(gather_chunks[0]))
                if local_chunks:
                    final_weights.extend(self._h2d_chunk(local_chunks[0]))
            else:
                # Run gather chunks first in lockstep across TP; if no rank has local tensors,
                # return the last gather chunk so plugin_weight_update still receives weights.
                gather_chunks = _split_h2d_chunks(
                    agreed_gather_names, self._specs, h2d_chunk_bytes
                )
                local_chunks = _split_h2d_chunks(
                    local_dirty_names, self._specs, h2d_chunk_bytes
                )
                chunk_count = len(gather_chunks) + len(local_chunks)
                inline_gather = gather_chunks if any_local else gather_chunks[:-1]
                for chunk_names in inline_gather:
                    chunk_error: BaseException | None = None
                    try:
                        chunk_weights = self._gather_chunk(chunk_names)
                        load_chunk(chunk_weights)
                        # Drain deferred H2D/load ops so this chunk's HBM is freed before the next chunk allocates.
                        self._sync_device()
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
                    final_weights = self._gather_chunk(gather_chunks[-1])
                else:
                    # Rank-local chunks run without per-chunk TP barriers so asymmetric EP counts never hang.
                    for chunk_names in local_chunks[:-1]:
                        chunk_weights = self._h2d_chunk(chunk_names)
                        load_chunk(chunk_weights)
                        self._sync_device()
                        del chunk_weights
                    if local_chunks:
                        final_weights = self._h2d_chunk(local_chunks[-1])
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
        if self._tp_gathered_count:
            try:
                agree_across_tp(
                    self._tp_cpu_group,
                    tp_size=self._tp_size,
                    tp_rank=self._tp_rank,
                    local_error=commit_error,
                    action="tpu_delta.install_commit",
                )
            except BaseException:
                with self._cond:
                    self._committed_version = None
                raise
        elif commit_error is not None:
            raise commit_error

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
