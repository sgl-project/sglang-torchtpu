"""Non-blocking pipeline-parallel lockstep for decode DRAM offload on PP prefill.

In ``event_loop_pp_disagg_prefill`` (``scheduler_pp_mixin.py``), stage ``r > 0``
blocks waiting for stage ``r - 1``'s ``recv_reqs[t]`` before entering
``move_bootstrapped`` for step ``t``. Therefore, a blocking collective over
``pp_group.cpu_group`` inside ``move_bootstrapped`` deadlocks immediately.

Instead, ``PPRankLockstep`` splits coordination into two non-blocking channels:

1. **Async uplink (``PPDramUplinkStore``)**: stages ``1..pp_size - 1`` push
   write-once per-phase readiness reports to PP0 over a msgpack ZMQ
   ``PUSH -> PULL`` socket (never pickle), mirroring ``PPConsensusStore``.
2. **Forward-only wave (``PPSyncSendWindow``)**: PP0 reduces tree-deterministic
   or uplinked per-phase rows (plus any local ``attn_tp_cpu_group`` when
   ``attn_tp_size > 1``) and forwards the agreed decisions down
   ``PP0 -> PP1 -> ... -> PP(pp_size - 1)`` with ``pp_group.send_object(...,
   async_send=True)`` bounded by ``pp_size + pp_async_batch_depth`` rounds on
   private P2P tag ``DRAM_OFFLOAD_PP_SYNC_TAG``.

Because downstream stages can trail PP0 by up to ``pp_size + pp_async_batch_depth``
steps, uplink keys MUST be write-once and phase-scoped (for example
``("offer", room)``, ``("ready", room)``, ``("pull_done", room)``,
``("zombie", plan_id)``, ``("push_done", seq)``) so a trailing stage's report
for an earlier phase can never overwrite a later phase's state.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
from enum import IntEnum
from typing import Any, Dict, List, Optional, Sequence, Tuple

import msgspec
import torch
import torch.distributed as dist
import zmq

from sglang.srt.distributed.pp_sync_window import PPSyncSendWindow
from sglang.srt.utils.network import (
    NetworkAddress,
    get_local_ip_auto,
    get_zmq_socket,
    get_zmq_socket_on_host,
)
from sglang_tpu.disaggregation.decode_dram_offload.rank_lockstep import RankLockstep

logger = logging.getLogger(__name__)

# Private P2P tag disjoint from sglang.srt.distributed.communication_tags.P2PTag
# ("PpHi", "PpGr", "PpBs").
DRAM_OFFLOAD_PP_SYNC_TAG = int.from_bytes(b"PpDo", byteorder="big")

PhaseKey = Tuple[str, int]


class _UplinkOpKind(IntEnum):
    PUT = 1
    DELETE = 2


class _UplinkOp(msgspec.Struct, array_like=True, frozen=True):
    """One write-once phase report replicated from PP rank > 0 to PP0.

    Encoded with msgpack (never pickle) over an unauthenticated routable socket;
    ``_decode`` rejects any payload that does not match this exact schema.
    """

    kind: int
    rank: int
    phase: str
    item_id: int
    values: Optional[List[int]] = None


_uplink_encoder = msgspec.msgpack.Encoder()
_uplink_decoder = msgspec.msgpack.Decoder(_UplinkOp)


class PPDramUplinkStore:
    """Async ZMQ ``PUSH (PP1..P-1) -> PULL (PP0)`` store for write-once phase rows."""

    def __init__(self, pp_size: int, pp_rank: int, pp_group: Any) -> None:
        self._pp_size = pp_size
        self._pp_rank = pp_rank
        self._pp_group = pp_group
        self._lock = threading.Lock()
        self._local_map: Dict[PhaseKey, List[int]] = {}
        self._peer_map: Dict[int, Dict[PhaseKey, List[int]]] = {}
        self._send_queue: Optional[queue.Queue] = queue.Queue() if pp_rank > 0 else None
        self._zmq_ctx = zmq.Context()
        self._socket: Optional[zmq.Socket] = None
        self._init_zmq()
        self._worker = threading.Thread(
            target=self._worker_loop,
            name=f"dram-offload-pp-uplink-r{pp_rank}",
            daemon=True,
        )
        self._worker.start()

    def _init_zmq(self) -> None:
        if self._pp_rank == 0:
            host = get_local_ip_auto()
            port, self._socket = get_zmq_socket_on_host(
                self._zmq_ctx, zmq.PULL, host=host
            )
            store_info = (host, port)
            logger.info("PPDramUplinkStore listening on %s:%d", host, port)
        else:
            store_info = None
        host, port = self._pp_group.broadcast_object(store_info, src=0)
        if self._pp_rank > 0:
            self._socket = get_zmq_socket(
                self._zmq_ctx,
                zmq.PUSH,
                NetworkAddress(host, port).to_tcp(),
                bind=False,
            )
            logger.info(
                "PPDramUplinkStore rank %d connected to %s:%d",
                self._pp_rank,
                host,
                port,
            )

    def report(self, key: PhaseKey, values: Sequence[int]) -> None:
        """Record a write-once phase row on this stage and replicate to PP0."""
        phase, item_id = str(key[0]), int(key[1])
        norm_key = (phase, item_id)
        norm_values = [int(v) for v in values]
        with self._lock:
            if self._local_map.get(norm_key) == norm_values:
                return
            self._local_map[norm_key] = norm_values
            if self._pp_rank > 0 and self._send_queue is not None:
                raw = _uplink_encoder.encode(
                    _UplinkOp(
                        kind=int(_UplinkOpKind.PUT),
                        rank=self._pp_rank,
                        phase=phase,
                        item_id=item_id,
                        values=norm_values,
                    )
                )
                self._send_queue.put(raw)

    def clear_report(self, key: PhaseKey) -> None:
        """Forget a retired phase key locally and on PP0."""
        phase, item_id = str(key[0]), int(key[1])
        norm_key = (phase, item_id)
        with self._lock:
            existed = self._local_map.pop(norm_key, None) is not None
            if self._pp_rank == 0:
                for peer_entries in self._peer_map.values():
                    peer_entries.pop(norm_key, None)
            elif existed and self._send_queue is not None:
                raw = _uplink_encoder.encode(
                    _UplinkOp(
                        kind=int(_UplinkOpKind.DELETE),
                        rank=self._pp_rank,
                        phase=phase,
                        item_id=item_id,
                    )
                )
                self._send_queue.put(raw)

    def collect_peers(self, key: PhaseKey) -> List[Optional[List[int]]]:
        """Return peer rows ``[rank 1, ..., rank pp_size - 1]`` on PP0."""
        assert self._pp_rank == 0, "collect_peers can only be called on PP rank 0"
        norm_key = (str(key[0]), int(key[1]))
        with self._lock:
            return [
                self._peer_map.get(rank, {}).get(norm_key)
                for rank in range(1, self._pp_size)
            ]

    def close(self) -> None:
        if self._pp_rank > 0 and self._send_queue is not None:
            self._send_queue.put(None)
        self._zmq_ctx.term()
        self._worker.join(timeout=5.0)

    def _decode(self, raw: bytes) -> Optional[_UplinkOp]:
        try:
            op = _uplink_decoder.decode(raw)
        except msgspec.MsgspecError as exc:
            logger.warning(
                "PPDramUplinkStore dropped malformed msg (%d bytes): %s", len(raw), exc
            )
            return None
        if not (0 < op.rank < self._pp_size):
            logger.warning(
                "PPDramUplinkStore dropped msg from invalid rank %s", op.rank
            )
            return None
        if op.kind not in (_UplinkOpKind.PUT, _UplinkOpKind.DELETE):
            logger.warning("PPDramUplinkStore dropped unknown op kind %s", op.kind)
            return None
        if op.kind == _UplinkOpKind.PUT and op.values is None:
            logger.warning("PPDramUplinkStore dropped PUT without values")
            return None
        return op

    def _worker_loop(self) -> None:
        try:
            if self._pp_rank == 0:
                while True:
                    op = self._decode(self._socket.recv())
                    if op is None:
                        continue
                    key = (op.phase, op.item_id)
                    with self._lock:
                        if op.kind == _UplinkOpKind.PUT:
                            self._peer_map.setdefault(op.rank, {})[key] = list(
                                op.values
                            )
                        else:
                            self._peer_map.get(op.rank, {}).pop(key, None)
            else:
                assert self._send_queue is not None
                while True:
                    raw = self._send_queue.get()
                    if raw is None:
                        return
                    self._socket.send(raw)
        except zmq.error.ContextTerminated:
            pass
        except Exception as exc:  # noqa: BLE001
            logger.critical("PPDramUplinkStore background thread crashed: %s", exc)
            for handler in logger.handlers:
                handler.flush()
            os._exit(1)
        finally:
            if self._socket is not None:
                self._socket.close(linger=0)


class PPRankLockstep(RankLockstep):
    """Pipeline-parallel lockstep: async uplink to PP0 + forward-only gloo wave.

    Args:
        pp_group: Pipeline-parallel ``GroupCoordinator`` supporting
            ``broadcast_object``, ``send_object``, and ``recv_object``.
        pp_rank: This stage's pipeline rank in ``[0, pp_size)``.
        pp_size: Number of pipeline stages (> 1).
        attn_tp_group: Optional CPU process group for attention-TP ranks within
            each stage (reduced on PP0 when ``world_size > 1``).
        pp_async_batch_depth: Number of async microbatches in flight on the PP
            loop; sets ``PPSyncSendWindow`` depth to
            ``pp_size + max(0, pp_async_batch_depth)``.
        uplink: Optional pre-built uplink store (dependency injection for tests).
    """

    is_pp: bool = True

    def __init__(
        self,
        *,
        pp_group: Any,
        pp_rank: int,
        pp_size: int,
        attn_tp_group: Any = None,
        pp_async_batch_depth: int = 0,
        uplink: Optional[Any] = None,
    ) -> None:
        super().__init__(attn_tp_group)
        if pp_size <= 1:
            raise ValueError(f"PPRankLockstep requires pp_size > 1, got {pp_size}")
        self._pp_group = pp_group
        self._pp_rank = int(pp_rank)
        self._pp_size = int(pp_size)
        self._send_window = PPSyncSendWindow(
            rounds=self._pp_size + max(0, int(pp_async_batch_depth))
        )
        self._in_step_round = False
        self._uplink = (
            uplink
            if uplink is not None
            else PPDramUplinkStore(self._pp_size, self._pp_rank, self._pp_group)
        )

    def begin_step(self) -> None:
        """Open one ``PPSyncSendWindow`` round per scheduler iteration.

        All broadcasts issued within a single ``move_bootstrapped`` or paused
        tick share the same window slot so multi-room recall steps (which can
        issue > ``pp_size + pp_async_batch_depth`` broadcasts in one step)
        never block PP0 before it forwards ``recv_reqs`` to PP1.
        """
        self._send_window.begin_round()
        self._in_step_round = True

    def _pp_broadcast(self, data: Any) -> Any:
        """Forward ``data`` from PP0 down ``PP0 -> PP1 -> ... -> PP(N-1)``."""
        if not self._in_step_round:
            self._send_window.begin_round()
        if self._pp_rank > 0:
            data = self._pp_group.recv_object(
                src=self._pp_rank - 1,
                tag=DRAM_OFFLOAD_PP_SYNC_TAG,
            )
        if self._pp_rank + 1 < self._pp_size:
            self._send_window.add(
                self._pp_group.send_object(
                    data,
                    dst=self._pp_rank + 1,
                    async_send=True,
                    tag=DRAM_OFFLOAD_PP_SYNC_TAG,
                )
            )
        return data

    def reduce(self, rows: List[List[int]], op: Any) -> List[List[int]]:
        """Broadcast PP0's tree-deterministic rows (reduced over PP0's
        ``attn_tp_group`` if present) down the pipeline."""
        if not rows:
            return []
        data: Optional[List[List[int]]] = None
        if self._pp_rank == 0:
            if self._group is not None:
                values = torch.tensor(rows, dtype=torch.int64)
                dist.all_reduce(values, op=op, group=self._group)
                data = values.tolist()
            else:
                data = [[int(v) for v in row] for row in rows]
        return self._pp_broadcast(data)

    def report(self, key: PhaseKey, values: Sequence[int]) -> None:
        self._uplink.report(key, values)

    def clear_report(self, key: PhaseKey) -> None:
        self._uplink.clear_report(key)

    def has_peer_failure(self, key: PhaseKey, *, ok_index: int = 1) -> bool:
        """Return True on PP0 if any downstream stage reported settled failure."""
        if self._pp_rank != 0:
            return False
        return any(
            row is not None
            and len(row) > ok_index
            and row[0] > 0
            and row[ok_index] == 0
            for row in self._uplink.collect_peers(key)
        )

    def wait_peer_values(self, key: PhaseKey) -> Optional[List[List[int]]]:
        """Return all downstream stages' reported rows for ``key`` on PP0, or
        None until every stage ``1..pp_size-1`` has reported."""
        if self._pp_rank != 0:
            return None
        peers = self._uplink.collect_peers(key)
        if any(row is None for row in peers):
            return None
        return [list(row) for row in peers if row is not None]

    def reduce_keyed_min(
        self, items: Sequence[Tuple[Optional[PhaseKey], List[int]]]
    ) -> List[List[int]]:
        """Reduce phase-keyed rows across all PP stages without blocking.

        For each ``(key, local_row)``:
        - ``key is None``: tree-deterministic row decided on PP0.
        - ``key is not None``: stages ``1..P-1`` uplink ``local_row`` once its
          leading readiness flag ``local_row[0] > 0`` holds; PP0 computes the
          elementwise ``MIN`` across all stages once every stage has reported
          ``key`` (otherwise ``[0] * len(local_row)``).

        When PP0 has multiple ``attn_tp`` ranks, PP0 additionally ``MIN``-reduces
        the resulting matrix over ``attn_tp_group`` before forwarding down the
        pipeline.
        """
        if not items:
            return []
        if self._pp_rank > 0:
            for key, row in items:
                if key is not None and row and row[0] > 0:
                    self._uplink.report(key, row)
            return self._pp_broadcast(None)

        reduced: List[List[int]] = []
        for key, row in items:
            if key is None:
                reduced.append([int(v) for v in row])
                continue
            width = len(row)
            if not row or row[0] <= 0:
                reduced.append([0] * width)
                continue
            peers = self._uplink.collect_peers(key)
            if any(p is None or len(p) != width for p in peers):
                reduced.append([0] * width)
                continue
            reduced.append(
                [min(int(row[i]), *(int(p[i]) for p in peers)) for i in range(width)]
            )

        if self._group is not None:
            values = torch.tensor(reduced, dtype=torch.int64)
            dist.all_reduce(values, op=dist.ReduceOp.MIN, group=self._group)
            reduced = values.tolist()
        return self._pp_broadcast(reduced)

    def common_to_all_ranks(self, keys: list) -> list:
        raise NotImplementedError(
            "common_to_all_ranks is only used on decode, where PP > 1 is unsupported"
        )

    def close(self) -> None:
        self._uplink.close()
