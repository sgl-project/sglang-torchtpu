"""Shared-memory all-gather of a few small integers among the ranks of one host.

The scheduler loop runs two tiny CPU collectives on every pass (the request
broadcast size and the HiCache ready counts). Over the gloo backend each one
costs a few hundred microseconds even when every rank is ready. When all ranks
of the group share a host, this exchange replaces them with a shared-memory
table.

Every stored element carries the call's sequence tag in its high bits, and
readers check each element on its own. So the protocol needs no ordering
between stores of different elements, only single-copy atomic aligned 64-bit
loads and stores. The table is double-buffered by sequence parity: a rank can
reuse a slot only after every rank has published the next call, which a rank
does only after it has finished reading the previous call.

Enabled by SGLANG_OPT_SCHEDULER_SHM_SYNC=1 (default off). Groups that span hosts
keep the stock gloo path unless SGLANG_OPT_SCHEDULER_SHM_SYNC_MULTIHOST=1 is also
set: then each host exchanges through shared memory and only the host leaders
meet in one small gloo all_gather (HierTagExchange).
"""

from __future__ import annotations

import ctypes
import logging
import os
import socket
import sys
import time
from array import array
from datetime import timedelta
from multiprocessing import shared_memory
from typing import Dict, List, Optional, Sequence
from unittest.mock import patch

import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_device

logger = logging.getLogger(__name__)

_TAG_BITS = 23
_VAL_BITS = 40
_TAG_MASK = (1 << _TAG_BITS) - 1
_VAL_MASK = (1 << _VAL_BITS) - 1
_PAYLOAD_SHM_FLAG = 1 << (_VAL_BITS - 1)
_PAYLOAD_SHM_MAX_SIZE = _PAYLOAD_SHM_FLAG - 1
_PAYLOAD_SHM_SLOT_CAPS = (16 * 1024 * 1024, 8 * 1024 * 1024, 4 * 1024 * 1024)


class ShmTagExchange:
    def __init__(
        self,
        group: dist.ProcessGroup,
        kind: str,
        width: int = 8,
        rows: Optional[int] = None,
    ):
        from sglang.srt.utils.stale_shm_cleanup import make_shm_name

        self.group = group
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.width = width
        # One row per rank for allgather; publish_rows / read_rows may use any row count.
        self.rows = self.world if rows is None else rows
        self.seq = 0
        self.timeout_s = float(
            os.environ.get("TORCH_DISTRIBUTED_DEFAULT_TIMEOUT", "1800")
        )
        nbytes = 2 * self.rows * width * 8
        ranks = dist.get_process_group_ranks(group)
        self._creator = self.rank == 0
        if self._creator:
            self.shm = shared_memory.SharedMemory(
                create=True, size=nbytes, name=make_shm_name(f"edgex{kind}")
            )
            self.shm.buf[:nbytes] = bytes(nbytes)
            dist.broadcast_object_list([self.shm.name], src=ranks[0], group=group)
        else:
            recv = [None]
            dist.broadcast_object_list(recv, src=ranks[0], group=group)
            # The creator owns unlinking; do not let this process's tracker unlink it.
            with patch(
                "multiprocessing.resource_tracker.register", lambda *a, **k: None
            ):
                self.shm = shared_memory.SharedMemory(name=recv[0])
        self.table = (ctypes.c_int64 * (2 * self.rows * width)).from_buffer(
            self.shm.buf
        )
        self._payload_shm: Optional[shared_memory.SharedMemory] = None
        self._payload_mv: Optional[memoryview] = None
        self._payload_slot_bytes: int = 0
        self._payload_disabled: bool = False
        self._payload_name: str = f"{self.shm.name}p"
        self.supports_payload_shm: bool = True
        dist.barrier(group=group)

    supports_checked_allgather = True

    def allgather_leader_value(
        self, value: int, timeout_s: Optional[float] = None
    ) -> int:
        """Allgather one int per rank and return rank 0's value with zero list allocs."""
        if not 0 <= value <= _VAL_MASK:
            raise ValueError(f"shm exchange value out of range: {value}")
        assert self.width >= 1 and self.rows == self.world
        self.seq += 1
        tag = self.seq & _TAG_MASK
        base = (self.seq & 1) * self.rows * self.width
        t = self.table
        t[base + self.rank * self.width] = (tag << _VAL_BITS) | value
        wait_timeout = (
            timeout_s if timeout_s is not None and timeout_s > 0 else self.timeout_s
        )
        deadline = None
        for r in range(self.rows):
            _, deadline = self._wait_slot(
                base + r * self.width, r, tag, wait_timeout, deadline
            )
        return t[base] & _VAL_MASK

    def publish_scalar(self, value: int) -> None:
        """Single writer: store one scalar in row 0 for peer ranks calling read_scalar."""
        if not 0 <= value <= _VAL_MASK:
            raise ValueError(f"shm exchange value out of range: {value}")
        self.seq += 1
        tag = self.seq & _TAG_MASK
        base = (self.seq & 1) * self.rows * self.width
        self.table[base] = (tag << _VAL_BITS) | value

    def read_scalar(self, timeout_s: Optional[float] = None) -> int:
        """Read row 0's scalar published by publish_scalar."""
        self.seq += 1
        tag = self.seq & _TAG_MASK
        base = (self.seq & 1) * self.rows * self.width
        wait_timeout = (
            timeout_s if timeout_s is not None and timeout_s > 0 else self.timeout_s
        )
        val, _ = self._wait_slot(base, 0, tag, wait_timeout, None)
        return val

    def _ensure_payload_shm_sender(self) -> bool:
        """Lazily create a double-buffered payload SHM segment on creator rank 0."""
        if self._payload_disabled:
            return False
        if self._payload_mv is not None:
            return True
        if not self._creator or (
            sys.platform == "darwin" and len(self._payload_name) >= 30
        ):
            self._payload_disabled = True
            return False
        for cap in _PAYLOAD_SHM_SLOT_CAPS:
            total = 2 * cap
            shm = None
            try:
                shm = shared_memory.SharedMemory(
                    create=True, size=total, name=self._payload_name
                )
                if sys.platform == "linux":
                    os.posix_fallocate(shm._fd, 0, total)  # type: ignore[attr-defined]
                self._payload_shm = shm
                self._payload_mv = memoryview(shm.buf)
                self._payload_slot_bytes = cap
                return True
            except OSError:
                if shm is not None:
                    try:
                        shm.close()
                    except Exception:
                        pass
                    try:
                        shm.unlink()
                    except Exception:
                        pass
        self._payload_disabled = True
        return False

    def _attach_payload_shm_peer(self) -> bool:
        """Attach lazily on non-creator peer ranks once rank 0 publishes a SHM payload."""
        if self._payload_mv is not None:
            return True
        with patch("multiprocessing.resource_tracker.register", lambda *a, **k: None):
            shm = shared_memory.SharedMemory(name=self._payload_name)
        self._payload_shm = shm
        self._payload_mv = memoryview(shm.buf)
        self._payload_slot_bytes = len(self._payload_mv) // 2
        return True

    def allgather(
        self, values: Sequence[int], timeout_s: Optional[float] = None
    ) -> List[List[int]]:
        """Every rank passes the same number of values, each in [0, 2**40)."""
        n = len(values)
        assert n <= self.width and self.rows == self.world
        self.seq += 1
        tag = self.seq & _TAG_MASK
        base = (self.seq & 1) * self.rows * self.width
        self._store(base + self.rank * self.width, values, tag)
        return self._wait_rows(base, n, tag, timeout_s=timeout_s)

    def allgather_checked(
        self,
        count: int,
        values: Sequence[int],
        timeout_s: Optional[float] = None,
    ) -> List[List[int]]:
        """Allgather with ``count`` in column 0 checked before reading the tail."""
        payload = [count, *values]
        n = len(payload)
        assert n <= self.width and self.rows == self.world
        self.seq += 1
        tag = self.seq & _TAG_MASK
        base = (self.seq & 1) * self.rows * self.width
        self._store(base + self.rank * self.width, payload, tag)
        return self._wait_rows_checked(base, count, n, tag, timeout_s=timeout_s)

    def publish_rows(self, table: Sequence[Sequence[int]]) -> None:
        """Single writer: stores every row of this call; the other ranks call read_rows."""
        self.seq += 1
        tag = self.seq & _TAG_MASK
        base = (self.seq & 1) * self.rows * self.width
        for r, row in enumerate(table):
            self._store(base + r * self.width, row, tag)

    def read_rows(
        self, n: int, timeout_s: Optional[float] = None
    ) -> List[List[int]]:
        self.seq += 1
        tag = self.seq & _TAG_MASK
        return self._wait_rows(
            (self.seq & 1) * self.rows * self.width, n, tag, timeout_s=timeout_s
        )

    def read_rows_checked(
        self, count: int, n: int, timeout_s: Optional[float] = None
    ) -> List[List[int]]:
        self.seq += 1
        tag = self.seq & _TAG_MASK
        return self._wait_rows_checked(
            (self.seq & 1) * self.rows * self.width,
            count,
            n,
            tag,
            timeout_s=timeout_s,
        )

    def _store(self, start: int, values: Sequence[int], tag: int) -> None:
        tagged = tag << _VAL_BITS
        for i, v in enumerate(values):
            if not 0 <= v <= _VAL_MASK:
                raise ValueError(f"shm exchange value out of range: {v}")
            self.table[start + i] = tagged | v

    def _wait_slot(
        self, idx: int, r: int, tag: int, wait_timeout: float, deadline: Optional[float]
    ) -> tuple[int, Optional[float]]:
        t = self.table
        x = t[idx]
        while (x >> _VAL_BITS) != tag:
            if deadline is None:
                deadline = time.monotonic() + wait_timeout
            elif time.monotonic() > deadline:
                raise RuntimeError(
                    f"shm exchange timed out after {wait_timeout:.3f}s waiting "
                    f"for rank {r} (seq {self.seq}); a peer scheduler is stuck or dead"
                )
            os.sched_yield()
            x = t[idx]
        return x & _VAL_MASK, deadline

    def _wait_rows_checked(
        self,
        base: int,
        count: int,
        n: int,
        tag: int,
        timeout_s: Optional[float] = None,
    ) -> List[List[int]]:
        wait_timeout = (
            timeout_s if timeout_s is not None and timeout_s > 0 else self.timeout_s
        )
        deadline = None
        counts: List[int] = []
        for r in range(self.rows):
            c, deadline = self._wait_slot(
                base + r * self.width, r, tag, wait_timeout, deadline
            )
            counts.append(c)
        low, high = min(counts), max(counts)
        if low != high:
            raise RuntimeError(
                f"Transfer-status poll count differs across ranks: this rank polls "
                f"{count} requests, peers poll between {low} and {high}"
            )
        out: List[List[int]] = []
        for r in range(self.rows):
            row = base + r * self.width
            vals = [counts[r]]
            for i in range(1, n):
                v, deadline = self._wait_slot(row + i, r, tag, wait_timeout, deadline)
                vals.append(v)
            out.append(vals)
        return out

    def _wait_rows(
        self, base: int, n: int, tag: int, timeout_s: Optional[float] = None
    ) -> List[List[int]]:
        wait_timeout = (
            timeout_s if timeout_s is not None and timeout_s > 0 else self.timeout_s
        )
        deadline = None
        out: List[List[int]] = []
        for r in range(self.rows):
            row = base + r * self.width
            vals = []
            for i in range(n):
                v, deadline = self._wait_slot(row + i, r, tag, wait_timeout, deadline)
                vals.append(v)
            out.append(vals)
        return out

    def close(self):
        try:
            if getattr(self, "_payload_mv", None) is not None:
                self._payload_mv.release()
                self._payload_mv = None
            if getattr(self, "_payload_shm", None) is not None:
                self._payload_shm.close()
                if self._creator:
                    self._payload_shm.unlink()
                self._payload_shm = None
        except Exception:
            pass
        try:
            del self.table
            self.shm.close()
            if self._creator:
                self.shm.unlink()
        except Exception:
            pass


class _LeaderLink:
    """Persistent TCP connection between the two host leaders; one send and one exact
    receive per call (payloads are a few hundred bytes, so the sends never block)."""

    def __init__(self, leaders: dist.ProcessGroup, first: bool, timeout_s: float):
        from sglang.srt.utils.network import get_local_ip_auto

        server = None
        box: List[Optional[tuple]] = [None]
        if first:
            server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            server.bind(("0.0.0.0", 0))
            server.listen(1)
            box[0] = (get_local_ip_auto(), server.getsockname()[1])
        src = dist.get_process_group_ranks(leaders)[0]
        dist.broadcast_object_list(box, src=src, group=leaders)
        if first:
            server.settimeout(timeout_s)
            self.sock, _ = server.accept()
            server.close()
        else:
            self.sock = socket.create_connection(box[0], timeout=timeout_s)
        self.default_timeout_s = timeout_s
        self.sock.settimeout(timeout_s)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            self.sock.setsockopt(socket.IPPROTO_IP, socket.IP_TOS, 0x10)
        except OSError:
            pass

    def swap(self, payload: bytes, timeout_s: Optional[float] = None) -> bytes:
        use_timeout = timeout_s is not None and timeout_s > 0
        if use_timeout:
            self.sock.settimeout(timeout_s)
        try:
            self.sock.sendall(len(payload).to_bytes(4, "little") + payload)
            size = int.from_bytes(self._recv_exact(4), "little")
            return self._recv_exact(size)
        except TimeoutError as e:
            eff_timeout = timeout_s if use_timeout else self.default_timeout_s
            detail = (
                f"after {eff_timeout:.3f}s"
                if eff_timeout is not None
                else "at default timeout"
            )
            raise RuntimeError(
                f"Shared-memory exchange leader link timed out {detail}"
            ) from e
        finally:
            if use_timeout:
                self.sock.settimeout(self.default_timeout_s)

    def send_raw(self, data: Union[bytes, bytearray, memoryview]) -> None:
        """Send raw payload bytes over the persistent leader TCP socket."""
        try:
            self.sock.sendall(data)
        except TimeoutError as e:
            detail = (
                f"after {self.default_timeout_s:.3f}s"
                if self.default_timeout_s is not None
                else "at default timeout"
            )
            raise RuntimeError(
                f"Shared-memory exchange leader link timed out {detail}"
            ) from e

    def recv_raw_into(
        self, dst: memoryview, timeout_s: Optional[float] = None
    ) -> None:
        """Receive exact ``len(dst)`` raw payload bytes directly into ``dst``."""
        use_timeout = timeout_s is not None and timeout_s > 0
        if use_timeout:
            self.sock.settimeout(timeout_s)
        try:
            n = len(dst)
            got = 0
            while got < n:
                chunk_n = self.sock.recv_into(dst[got:n])
                if chunk_n == 0:
                    raise RuntimeError(
                        "Shared-memory exchange leader link closed by the peer leader"
                    )
                got += chunk_n
        except TimeoutError as e:
            eff_timeout = timeout_s if use_timeout else self.default_timeout_s
            detail = (
                f"after {eff_timeout:.3f}s"
                if eff_timeout is not None
                else "at default timeout"
            )
            raise RuntimeError(
                f"Shared-memory exchange leader link timed out {detail}"
            ) from e
        finally:
            if use_timeout:
                self.sock.settimeout(self.default_timeout_s)

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise RuntimeError(
                    "Shared-memory exchange leader link closed by the peer leader"
                )
            buf += chunk
        return bytes(buf)


class HierTagExchange:
    """ShmTagExchange.allgather for a group that spans hosts: ranks exchange through
    shared memory on their host, and only the host leaders run one gloo all_gather."""

    def __init__(self, group: dist.ProcessGroup, kind: str, width: int = 8):
        ranks = dist.get_process_group_ranks(group)
        me = dist.get_rank(group)
        hostnames: List[Optional[str]] = [None] * len(ranks)
        dist.all_gather_object(hostnames, socket.gethostname(), group=group)
        hosts = list(dict.fromkeys(hostnames))
        # Group ranks per host, in group-rank order (new_group keeps that order).
        self.members = [
            [i for i, h in enumerate(hostnames) if h == host] for host in hosts
        ]
        # new_group is collective over the default group: every rank creates every subgroup.
        local_groups = [
            dist.new_group([ranks[i] for i in m], backend="gloo") for m in self.members
        ]
        self.leaders = dist.new_group(
            [ranks[m[0]] for m in self.members], backend="gloo"
        )
        host = hosts.index(hostnames[me])
        self.is_leader = me == self.members[host][0]
        self.host = host
        self.world = len(ranks)
        self.width = width
        self.local_max = max(len(m) for m in self.members)
        self.local = ShmTagExchange(local_groups[host], kind + "l", width)
        self.full = ShmTagExchange(
            local_groups[host], kind + "f", width, rows=self.world
        )
        # Two hosts: the leaders swap rows over one TCP connection instead of a gloo all_gather.
        self.link = None
        if (
            self.is_leader
            and len(self.members) == 2
            and envs.SGLANG_OPT_SCHEDULER_SHM_SYNC_LEADER_TCP.get()
        ):
            self.link = _LeaderLink(self.leaders, host == 0, self.local.timeout_s)
        self.supports_hier_payload_shm = bool(
            getattr(self.local, "supports_payload_shm", False)
        )

    def allgather_leader_value(
        self, value: int, timeout_s: Optional[float] = None
    ) -> int:
        """Hierarchical scalar allgather returning rank 0's value with zero list allocs."""
        deadline = (
            time.monotonic() + timeout_s
            if timeout_s is not None and timeout_s > 0
            else None
        )
        local_leader_val = self.local.allgather_leader_value(value, timeout_s=timeout_s)
        rem = max(1e-6, deadline - time.monotonic()) if deadline is not None else None
        if not self.is_leader:
            return self.full.read_scalar(timeout_s=rem)
        if self.link is not None:
            peer_val = int.from_bytes(
                self.link.swap(
                    local_leader_val.to_bytes(8, "little"), timeout_s=rem
                ),
                "little",
            )
            leader0_val = local_leader_val if self.host == 0 else peer_val
        else:
            flat = torch.tensor([local_leader_val], dtype=torch.int64)
            outs = [torch.empty_like(flat) for _ in self.members]
            if rem is not None:
                work = dist.all_gather(outs, flat, group=self.leaders, async_op=True)
                if not work.wait(timeout=timedelta(seconds=rem)):
                    raise RuntimeError(
                        f"Hierarchical shm exchange leader all_gather timed out after {timeout_s:.3f}s"
                    )
            else:
                dist.all_gather(outs, flat, group=self.leaders)
            leader0_val = int(outs[0].item())
        self.full.publish_scalar(leader0_val)
        return leader0_val

    @property
    def supports_checked_allgather(self) -> bool:
        # 2-host leader TCP link exchanges variable-length payloads cleanly;
        # multi-host Gloo all_gather requires matching tensor sizes.
        return len(self.members) <= 1 or (
            len(self.members) == 2
            and envs.SGLANG_OPT_SCHEDULER_SHM_SYNC_LEADER_TCP.get()
        )

    def allgather_checked(
        self,
        count: int,
        values: Sequence[int],
        timeout_s: Optional[float] = None,
    ) -> List[List[int]]:
        n = 1 + len(values)
        deadline = (
            time.monotonic() + timeout_s
            if timeout_s is not None and timeout_s > 0
            else None
        )
        rows_here = self.local.allgather_checked(count, values, timeout_s=timeout_s)
        rem = max(1e-6, deadline - time.monotonic()) if deadline is not None else None
        if not self.is_leader:
            return self.full.read_rows_checked(count, n, timeout_s=rem)
        mine = [v for row in rows_here for v in row]
        if self.link is not None:
            peer = array("q")
            peer.frombytes(
                self.link.swap(array("q", mine).tobytes(), timeout_s=rem)
            )
            peer_vals = peer.tolist()
            peer_count = peer_vals[0] if peer_vals else -1
            if peer_count != count:
                mismatch_table: List[List[int]] = [[] for _ in range(self.world)]
                for g in self.members[self.host]:
                    mismatch_table[g] = [count]
                for g in self.members[1 - self.host]:
                    mismatch_table[g] = [peer_count]
                self.full.publish_rows(mismatch_table)
                low, high = min(count, peer_count), max(count, peer_count)
                raise RuntimeError(
                    f"Transfer-status poll count differs across ranks: this rank polls "
                    f"{count} requests, peers poll between {low} and {high}"
                )
            per_host = [mine, peer_vals] if self.host == 0 else [peer_vals, mine]
        else:
            flat = torch.zeros(self.local_max * n, dtype=torch.int64)
            flat[: len(mine)] = torch.tensor(mine, dtype=torch.int64)
            outs = [torch.empty_like(flat) for _ in self.members]
            if rem is not None:
                work = dist.all_gather(outs, flat, group=self.leaders, async_op=True)
                if not work.wait(timeout=timedelta(seconds=rem)):
                    raise RuntimeError(
                        f"Hierarchical shm exchange leader all_gather timed out after {timeout_s:.3f}s"
                    )
            else:
                dist.all_gather(outs, flat, group=self.leaders)
            per_host = [out.tolist() for out in outs]
        table: List[List[int]] = [[] for _ in range(self.world)]
        for m, vals in zip(self.members, per_host):
            for j, g in enumerate(m):
                table[g] = vals[j * n : (j + 1) * n]
        self.full.publish_rows(table)
        return table

    def allgather(
        self, values: Sequence[int], timeout_s: Optional[float] = None
    ) -> List[List[int]]:
        n = len(values)
        deadline = (
            time.monotonic() + timeout_s
            if timeout_s is not None and timeout_s > 0
            else None
        )
        rows_here = self.local.allgather(values, timeout_s=timeout_s)
        rem = max(1e-6, deadline - time.monotonic()) if deadline is not None else None
        if not self.is_leader:
            return self.full.read_rows(n, timeout_s=rem)
        mine = [v for row in rows_here for v in row]
        if self.link is not None:
            peer = array("q")
            peer.frombytes(
                self.link.swap(array("q", mine).tobytes(), timeout_s=rem)
            )
            per_host = (
                [mine, peer.tolist()] if self.host == 0 else [peer.tolist(), mine]
            )
        else:
            flat = torch.zeros(self.local_max * n, dtype=torch.int64)
            flat[: len(mine)] = torch.tensor(mine, dtype=torch.int64)
            outs = [torch.empty_like(flat) for _ in self.members]
            if rem is not None:
                work = dist.all_gather(outs, flat, group=self.leaders, async_op=True)
                if not work.wait(timeout=timedelta(seconds=rem)):
                    raise RuntimeError(
                        f"Hierarchical shm exchange leader all_gather timed out after {timeout_s:.3f}s"
                    )
            else:
                dist.all_gather(outs, flat, group=self.leaders)
            per_host = [out.tolist() for out in outs]
        table: List[List[int]] = [[] for _ in range(self.world)]
        for m, vals in zip(self.members, per_host):
            for j, g in enumerate(m):
                table[g] = vals[j * n : (j + 1) * n]
        self.full.publish_rows(table)
        return table


_EXCHANGES: Dict[tuple, object] = {}


def get_existing_shm_exchange(group: Optional[dist.ProcessGroup], kind: str):
    """Non-collective lookup of an already-initialized exchange, or None."""
    if group is None:
        return None
    return _EXCHANGES.get((id(group), kind))


def get_shm_exchange(
    group: Optional[dist.ProcessGroup],
    kind: str,
    multihost: bool = False,
    width: int = 8,
):
    """Collective on first call per (group, kind): every rank of the group must call it
    at the same point. Returns None (stock path) when disabled, under --sleep-on-idle,
    or when the group spans hosts and the caller did not opt in with multihost=True."""
    if group is None:
        return None
    key = (id(group), kind)
    if key not in _EXCHANGES:
        if (
            not envs.SGLANG_OPT_SCHEDULER_SHM_SYNC.get()
            # an idle rank 0 sleeps in its poller; the waiting ranks would spin meanwhile
            or get_device().sleep_on_idle
            or dist.get_world_size(group) <= 1
        ):
            _EXCHANGES[key] = None
        else:
            from sglang.srt.distributed.parallel_state import in_the_same_node_as

            same = in_the_same_node_as(group, source_rank=0)
            if all(same):
                _EXCHANGES[key] = ShmTagExchange(group, kind, width=width)
                logger.info(
                    "Shared-memory exchange '%s' enabled for a %d-rank group",
                    kind,
                    dist.get_world_size(group),
                )
            elif (
                multihost
                and envs.SGLANG_OPT_SCHEDULER_SHM_SYNC_MULTIHOST.get()
                and dist.get_world_size() == dist.get_world_size(group)
            ):
                # Only when this group is the whole default group, so the subgroup
                # creation inside is collective over exactly these ranks.
                _EXCHANGES[key] = HierTagExchange(group, kind, width=width)
                logger.info(
                    "Hierarchical shared-memory exchange '%s' enabled for a %d-rank group on %d hosts",
                    kind,
                    dist.get_world_size(group),
                    len(_EXCHANGES[key].members),
                )
            else:
                _EXCHANGES[key] = None
    return _EXCHANGES[key]


def fold_u64(x: int) -> List[int]:
    """Split an arbitrary int into two 32-bit halves of its low 64 bits."""
    x &= (1 << 64) - 1
    return [x & 0xFFFFFFFF, x >> 32]
