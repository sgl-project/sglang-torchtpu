from __future__ import annotations

import logging
import pickle
import struct
import time
from dataclasses import dataclass
from http import HTTPStatus
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    List,
    Optional,
    Union,
)

import torch
import zmq
from torch.distributed import ReduceOp, all_reduce, barrier

from sglang.srt.disaggregation.utils import prepare_abort
from sglang.srt.distributed.communication_op import attn_cp_tp_broadcast_pyobj
from sglang.srt.environ import envs
from sglang.srt.managers import io_struct
from sglang.srt.managers.io_struct import (
    AbortReq,
    BatchTokenizedEmbeddingReqInput,
    BatchTokenizedGenerateReqInput,
    MMInputsProcessError,
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
    sock_recv,
)
from sglang.srt.managers.mm_utils import (
    discard_shm_features,
    has_shm_features,
    unwrap_shm_features,
)
from sglang.srt.managers.scheduler_components.node_fanout import (
    get_node_fanout,
    node_fanout_enabled,
)
from sglang.srt.managers.scheduler_components.shm_tag_exchange import (
    _PAYLOAD_SHM_FLAG,
    _PAYLOAD_SHM_MAX_SIZE,
    ShmTagExchange,
    get_shm_exchange,
)
from sglang.srt.observability.scheduler_stage_metrics import (
    SCHEDULER_STAGE_RECV_REQUESTS,
    SchedulerStageMetricsRecorder,
    scheduler_stage_method,
)
from sglang.srt.runtime_context import get_disagg, get_exec, get_parallel
from sglang.srt.utils import (
    broadcast_pyobj,
    point_to_point_pyobj,
)

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.managers.scheduler_components.request_retirer import (
        RequestRetirer,
    )
    from sglang.srt.rust_server.server import RustServer
    from sglang.srt.server_args import ServerArgs
    from sglang.test.scripted_runtime.scheduler_hook import ScriptedSchedulerHook
    from sglang.test.scripted_runtime.tokenizer_recv_proxy import (
        ScriptedTokenizerRecvProxy,
    )

logger = logging.getLogger(__name__)

_ZMQ_POLLER_CACHE: dict[
    tuple[int, int], tuple[zmq.Socket, Optional[zmq.Socket], zmq.Poller]
] = {}
_ORIGINAL_SOCK_RECV = sock_recv
_RAW_FRAME_U32 = struct.Struct("<I")
_TAG_PICKLED = 0
_TAG_RAW_FRAMES = 1


def _decode_ipc_frame(frame: Union[bytes, bytearray, memoryview]) -> Any:
    if io_struct._USE_PICKLE_IPC:
        return pickle.loads(frame)
    return io_struct.msgpack_decode(frame)


def _pack_raw_frames_into(frames: List[bytes], dst: Union[bytearray, memoryview]) -> int:
    """Pack raw ZMQ IPC frames directly into ``dst``; return total byte length."""
    n = len(frames)
    dst[0] = _TAG_RAW_FRAMES
    _RAW_FRAME_U32.pack_into(dst, 1, n)
    off = 5
    for f in frames:
        flen = len(f)
        _RAW_FRAME_U32.pack_into(dst, off, flen)
        off += 4
        dst[off : off + flen] = f
        off += flen
    return off


def _pack_raw_frames(frames: List[bytes]) -> bytearray:
    """Pack raw ZMQ IPC frames into `[tag=1][u32 count][u32 len_i, frame_i]...`."""
    total = 5 + 4 * len(frames) + sum(len(f) for f in frames)
    buf = bytearray(total)
    _pack_raw_frames_into(frames, buf)
    return buf


def _unpack_and_decode_raw_frames(
    mv: memoryview,
) -> List[Any]:
    count = _RAW_FRAME_U32.unpack_from(mv, 1)[0]
    off = 5
    out: List[Any] = [None] * count
    for i in range(count):
        flen = _RAW_FRAME_U32.unpack_from(mv, off)[0]
        off += 4
        out[i] = _decode_ipc_frame(mv[off : off + flen])
        off += flen
    return out


def _get_zmq_poller(
    tok_sock: Any, rpc_sock: Any
) -> Optional[zmq.Poller]:
    if not isinstance(tok_sock, zmq.Socket):
        return None
    if rpc_sock is not None and not isinstance(rpc_sock, zmq.Socket):
        return None
    key = (id(tok_sock), id(rpc_sock) if rpc_sock is not None else 0)
    cached = _ZMQ_POLLER_CACHE.get(key)
    if cached is not None and cached[0] is tok_sock and cached[1] is rpc_sock:
        return cached[2]
    poller = zmq.Poller()
    poller.register(tok_sock, zmq.POLLIN)
    if rpc_sock is not None:
        poller.register(rpc_sock, zmq.POLLIN)
    if len(_ZMQ_POLLER_CACHE) >= 64:
        _ZMQ_POLLER_CACHE.clear()
    _ZMQ_POLLER_CACHE[key] = (tok_sock, rpc_sock, poller)
    return poller


@dataclass(kw_only=True, slots=True, frozen=True)
class SchedulerRequestReceiver:
    recv_from_tokenizer: Union[zmq.Socket, ScriptedTokenizerRecvProxy, RustServer]
    recv_from_rpc: Optional[zmq.Socket]
    recv_skipper: Any
    input_blocker: Any
    mm_receiver: Any
    server_args: ServerArgs
    model_config: ModelConfig
    max_recv_per_poll: int
    request_retirer: RequestRetirer
    get_last_batch: Callable[[], Any]
    # SGLANG_RUST_SERVER: requests are drained from the embedded Rust
    # listener's ring rather than received over zmq.
    rust_server_mode: bool
    scripted_scheduler_hook: Optional[ScriptedSchedulerHook] = None
    scheduler_stage_metrics: Optional[SchedulerStageMetricsRecorder] = None

    def recv_limit_reached(self, num_recv_reqs: int) -> bool:
        return self.max_recv_per_poll >= 0 and num_recv_reqs >= self.max_recv_per_poll

    def has_pending(self) -> bool:
        return False

    def wait_for_progress(self) -> None:
        server_args = getattr(self, "server_args", None)
        if (
            server_args is not None
            and getattr(server_args, "device", None) == "tpu"
            and get_disagg().disaggregation_mode != "null"
        ):
            # Pending PD queues keep scheduler.on_idle() out of maybe_sleep_on_idle.
            # Yield briefly so tokenizer workers and Raiden threads do not compete
            # against a hot cross-host collective spin on all ranks.
            time.sleep(0.0002)

    def close(self) -> None:
        pass

    @scheduler_stage_method(SCHEDULER_STAGE_RECV_REQUESTS)
    def recv_requests(
        self, local_reqs: Optional[List[AbortReq]] = None
    ) -> List[Union[TokenizedGenerateReqInput, TokenizedEmbeddingReqInput, Any]]:
        """Receive results at tp_rank = 0 and broadcast it to all other TP ranks.

        local_reqs are aborts the caller decided on this rank; they ride the
        same broadcast as the pulled requests.
        """
        return self._recv_requests(local_reqs)

    def _recv_requests(self, local_reqs: Optional[List[AbortReq]]) -> List:
        if self.scripted_scheduler_hook is not None:
            self.scripted_scheduler_hook.step()

        if self.recv_skipper is not None:
            if not self.recv_skipper.handle(self.get_last_batch()):
                return []

        recv_reqs = self._recv_and_broadcast(local_reqs)

        if not recv_reqs:
            return recv_reqs

        self._finalize_shm_features(recv_reqs)

        return recv_reqs

    def _recv_and_broadcast(self, local_reqs: Optional[List[AbortReq]]) -> List:
        parallel = get_parallel()
        disagg = get_disagg()
        if (
            parallel.pp_rank == 0
            and not parallel.attn_dp_enabled
            and parallel.tp_size > 1
            and self.input_blocker is None
            and not self.rust_server_mode
            and sock_recv is _ORIGINAL_SOCK_RECV
            and not (
                disagg.language_only
                and disagg.encoder_transfer_backend in ["zmq_to_scheduler", "mooncake"]
            )
        ):
            fast = self._try_shm_recv_and_broadcast(local_reqs, parallel=parallel)
            if fast is not None:
                self.unwrap_pickle_wrapper(fast)
                return self._apply_mm_receiver(fast)

        recv_reqs = self._pull_raw_reqs()

        if self.input_blocker is not None:
            recv_reqs = self.input_blocker.handle(recv_reqs)

        recv_reqs = self._broadcast_reqs_across_ranks(recv_reqs, local_reqs)

        if not recv_reqs and not (
            parallel.pp_rank == 0
            and disagg.language_only
            and disagg.encoder_transfer_backend in ["zmq_to_scheduler", "mooncake"]
        ):
            return []

        if parallel.pp_rank == 0:
            self.unwrap_pickle_wrapper(recv_reqs)

        return self._apply_mm_receiver(recv_reqs)

    def _try_shm_recv_and_broadcast(
        self, local_reqs: Optional[List[AbortReq]], *, parallel: Any
    ) -> Optional[List]:
        """Pass raw ZMQ frames straight through SHM so rank 0 skips decode+repickle
        and all TP ranks decode in parallel."""
        tp_group = parallel.tp_group
        use_node_fanout = node_fanout_enabled()
        exchange = get_shm_exchange(
            group=tp_group.cpu_group,
            kind="recv",
            multihost=envs.SGLANG_OPT_SCHEDULER_SHM_SYNC_MULTIHOST.get(),
        )
        if exchange is None:
            return None
        if use_node_fanout:
            if (
                self.model_config.is_multimodal
                or getattr(exchange, "supports_hier_payload_shm", False) is not True
            ):
                return None
        elif not (
            getattr(exchange, "supports_payload_shm", False) is True
            or getattr(exchange, "supports_hier_payload_shm", False) is True
        ):
            return None

        is_src = tp_group.rank == tp_group.ranks[0]
        payload: Optional[Union[bytes, bytearray]] = None
        src_frames: Optional[List[bytes]] = None
        src_decoded: Optional[List[Any]] = None

        if is_src:
            local_list = local_reqs or []
            can_raw_zmq = (
                not local_list
                and isinstance(self.recv_from_tokenizer, zmq.Socket)
                and getattr(type(self.recv_from_tokenizer), "recv", None)
                is zmq.Socket.recv
                and (self.recv_from_rpc is None or isinstance(self.recv_from_rpc, zmq.Socket))
            )
            if can_raw_zmq:
                poller = _get_zmq_poller(self.recv_from_tokenizer, self.recv_from_rpc)
                assert poller is not None
                ready = poller.poll(0)
                if not ready:
                    payload = None
                    src_decoded = []
                else:
                    ready_socks = {sock for sock, _ in ready}
                    if (
                        self.recv_from_tokenizer in ready_socks
                        and (
                            self.recv_from_rpc is None
                            or self.recv_from_rpc not in ready_socks
                        )
                    ):
                        frames: List[bytes] = []
                        while not self.recv_limit_reached(len(frames)):
                            try:
                                frames.append(self.recv_from_tokenizer.recv(zmq.NOBLOCK))
                            except zmq.ZMQError:
                                break
                        if frames:
                            src_frames = frames
                            total_bytes = (
                                5 + 4 * len(frames) + sum(len(f) for f in frames)
                            )
                            if (
                                getattr(exchange, "supports_payload_shm", False)
                                and total_bytes <= _PAYLOAD_SHM_MAX_SIZE
                                and exchange._ensure_payload_shm_sender()
                                and total_bytes <= exchange._payload_slot_bytes
                            ):
                                slot = (exchange.seq + 1) & 1
                                off = slot * exchange._payload_slot_bytes
                                _pack_raw_frames_into(
                                    frames, exchange._payload_mv[off : off + total_bytes]
                                )
                                exchange.allgather_leader_value(
                                    total_bytes | _PAYLOAD_SHM_FLAG
                                )
                                return [_decode_ipc_frame(f) for f in frames]
                            if (
                                getattr(exchange, "supports_hier_payload_shm", False)
                                and getattr(exchange, "link", None) is not None
                                and total_bytes <= _PAYLOAD_SHM_MAX_SIZE
                                and exchange.local._ensure_payload_shm_sender()
                                and total_bytes <= exchange.local._payload_slot_bytes
                            ):
                                local = exchange.local
                                slot = (local.seq + 1) & 1
                                off = slot * local._payload_slot_bytes
                                mv = local._payload_mv[off : off + total_bytes]
                                _pack_raw_frames_into(frames, mv)
                                exchange.allgather_leader_value(
                                    total_bytes | _PAYLOAD_SHM_FLAG
                                )
                                exchange.link.send_raw(mv)
                                return [_decode_ipc_frame(f) for f in frames]
                            payload = _pack_raw_frames(frames)
                        else:
                            src_decoded = []
                    else:
                        pulled = self._pull_raw_reqs() or []
                        if pulled:
                            src_decoded = pulled
                            payload = bytes([_TAG_PICKLED]) + pickle.dumps(
                                pulled, protocol=pickle.HIGHEST_PROTOCOL
                            )
                        else:
                            src_decoded = []
            else:
                pulled = (self._pull_raw_reqs() or []) + local_list
                if pulled:
                    src_decoded = pulled
                    payload = bytes([_TAG_PICKLED]) + pickle.dumps(
                        pulled, protocol=pickle.HIGHEST_PROTOCOL
                    )
                else:
                    src_decoded = []

        raw_out = _broadcast_raw_bytes_via_exchange(
            payload, exchange=exchange, tp_group=tp_group
        )
        if raw_out is None:
            return []
        if is_src:
            if src_frames is not None:
                return [_decode_ipc_frame(f) for f in src_frames]
            return src_decoded if src_decoded is not None else []
        mv = memoryview(raw_out)
        tag = mv[0]
        if tag == _TAG_RAW_FRAMES:
            return _unpack_and_decode_raw_frames(mv)
        if tag == _TAG_PICKLED:
            return pickle.loads(mv[1:])
        raise ValueError(f"Unknown SHM request broadcast tag: {tag}")

    def _pull_raw_reqs(self) -> Optional[List]:
        if get_parallel().pp_rank == 0:
            if get_parallel().attn_tp_rank == 0 and get_parallel().attn_cp_rank == 0:
                recv_reqs = []

                # Rust ringbuffer backend: drain the in-process ring fed by the
                # embedded Rust TokenizerManager instead of a zmq socket. Same
                # non-blocking, msgpack-decoded contract as the zmq path below.
                if self.rust_server_mode:
                    recv_reqs.extend(
                        self.recv_from_tokenizer.drain(self.max_recv_per_poll)
                    )
                    return recv_reqs

                poller = _get_zmq_poller(self.recv_from_tokenizer, self.recv_from_rpc)
                if poller is not None:
                    ready = poller.poll(0)
                    if not ready:
                        return recv_reqs
                    ready_socks = {sock for sock, _ in ready}
                    if self.recv_from_tokenizer in ready_socks:
                        while True:
                            try:
                                if self.recv_limit_reached(len(recv_reqs)):
                                    break
                                recv_req = sock_recv(
                                    self.recv_from_tokenizer, zmq.NOBLOCK
                                )
                            except zmq.ZMQError:
                                break
                            recv_reqs.append(recv_req)
                    if (
                        self.recv_from_rpc is not None
                        and self.recv_from_rpc in ready_socks
                    ):
                        while True:
                            try:
                                if self.recv_limit_reached(len(recv_reqs)):
                                    break
                                recv_rpc = sock_recv(self.recv_from_rpc, zmq.NOBLOCK)
                            except zmq.ZMQError:
                                break
                            recv_reqs.append(recv_rpc)
                    return recv_reqs

                while True:
                    try:
                        if self.recv_limit_reached(len(recv_reqs)):
                            break
                        recv_req = sock_recv(self.recv_from_tokenizer, zmq.NOBLOCK)
                    except zmq.ZMQError:
                        break
                    recv_reqs.append(recv_req)

                while True:
                    try:
                        if self.recv_limit_reached(len(recv_reqs)):
                            break
                        recv_rpc = sock_recv(self.recv_from_rpc, zmq.NOBLOCK)
                    except zmq.ZMQError:
                        break
                    recv_reqs.append(recv_rpc)
            else:
                recv_reqs = None
        else:
            if get_parallel().attn_tp_rank == 0 and get_parallel().attn_cp_rank == 0:
                dp_offset = (
                    get_parallel().attn_dp_rank
                    * get_parallel().attn_cp_size
                    * get_parallel().attn_tp_size
                )
                recv_reqs = point_to_point_pyobj(
                    [],
                    get_parallel().pp_rank * get_parallel().tp_size + dp_offset,
                    get_parallel().world_group.cpu_group,
                    (get_parallel().pp_rank - 1) * get_parallel().tp_size + dp_offset,
                    get_parallel().pp_rank * get_parallel().tp_size + dp_offset,
                )
            else:
                recv_reqs = None
        return recv_reqs

    def _broadcast_reqs_across_ranks(
        self, recv_reqs: Optional[List], local_reqs: Optional[List] = None
    ) -> List:
        """local_reqs ride the work channel, which is scoped to the ranks
        sharing one waiting queue; the control channel fans out from global
        rank 0 and would overwrite every DP group's aborts but the first.
        """
        # Check before branching so unsupported TP1/DP configurations also warn.
        use_node_fanout = node_fanout_enabled()
        local_reqs = local_reqs or []
        if get_parallel().attn_dp_enabled:
            if get_parallel().attn_tp_rank == 0 and get_parallel().attn_cp_rank == 0:
                work_reqs, control_reqs = self._split_work_and_control_reqs(recv_reqs)
                work_reqs.extend(local_reqs)
            else:
                work_reqs = None
                control_reqs = None

            work_reqs = attn_cp_tp_broadcast_pyobj(work_reqs)

            # When dp_attention_local_control_broadcast is enabled, each DP
            # group leader already receives control messages from the DP
            # controller, so we broadcast within attn_tp_group + attn_cp_group
            # instead of the full tp_group.  This avoids an expensive
            # all-ranks gloo sync.
            _local_ctrl = (
                get_parallel().enable_dp_attention_local_control_broadcast
                or get_exec().moe.is_ep_scale_joiner
            )
            if _local_ctrl:
                control_reqs = attn_cp_tp_broadcast_pyobj(control_reqs)
            elif get_parallel().tp_size != 1:
                tp_group = get_parallel().tp_group
                control_reqs = broadcast_pyobj(
                    control_reqs,
                    tp_group.rank,
                    tp_group.cpu_group,
                    src=tp_group.ranks[0],
                )
            recv_reqs = work_reqs + control_reqs
        else:
            if recv_reqs is not None:
                recv_reqs = [*recv_reqs, *local_reqs]
            if get_parallel().tp_size != 1:
                tp_group = get_parallel().tp_group
                if use_node_fanout:
                    # Initialize fanout groups collectively across all ranks first.
                    broadcaster = get_node_fanout(tp_group, get_parallel().nnodes)
                    exchange = get_shm_exchange(
                        group=tp_group.cpu_group,
                        kind="recv",
                        multihost=envs.SGLANG_OPT_SCHEDULER_SHM_SYNC_MULTIHOST.get(),
                    )
                    if exchange is not None:
                        is_src = tp_group.rank == tp_group.ranks[0]
                        has_reqs = exchange.allgather(
                            [1 if (is_src and recv_reqs) else 0]
                        )[0][0]
                        if not has_reqs:
                            return recv_reqs if is_src else []
                    recv_reqs = broadcaster.broadcast(recv_reqs)
                else:
                    exchange = get_shm_exchange(
                        group=tp_group.cpu_group,
                        kind="recv",
                        multihost=envs.SGLANG_OPT_SCHEDULER_SHM_SYNC_MULTIHOST.get(),
                    )
                    if exchange is not None:
                        recv_reqs = _broadcast_via_exchange(
                            recv_reqs, exchange=exchange, tp_group=tp_group
                        )
                    else:
                        recv_reqs = broadcast_pyobj(
                            recv_reqs,
                            tp_group.rank,
                            tp_group.cpu_group,
                            src=tp_group.ranks[0],
                        )
        return recv_reqs

    def unwrap_pickle_wrapper(self, recv_reqs: Optional[List]) -> None:
        if not recv_reqs:
            return

        for req in recv_reqs:
            if isinstance(req, (TokenizedGenerateReqInput, TokenizedEmbeddingReqInput)):
                req.unwrap_pickle_fields()
            elif isinstance(
                req, (BatchTokenizedGenerateReqInput, BatchTokenizedEmbeddingReqInput)
            ):
                for sub_req in req:
                    sub_req.unwrap_pickle_fields()

    def _apply_mm_receiver(self, recv_reqs: List) -> List:
        # Process MM requests under EPD-disaggregation mode
        if (
            get_parallel().pp_rank == 0
            and get_disagg().language_only
            and get_disagg().encoder_transfer_backend
            in ["zmq_to_scheduler", "mooncake"]
        ):
            recv_reqs, abort_reqs = self.mm_receiver.process_waiting_requests(recv_reqs)
            for req, error_msg, error_code in abort_reqs:
                if error_code is None:
                    status_code = HTTPStatus.INTERNAL_SERVER_ERROR
                elif isinstance(error_code, HTTPStatus):
                    status_code = error_code
                else:
                    status_code = HTTPStatus(int(error_code))
                prepare_abort(req, error_msg, status_code=status_code)
                self.request_retirer.retire_unadmitted(req)
        return recv_reqs

    def _finalize_shm_features(self, recv_reqs: Optional[List]) -> None:
        """Materialize SHM features or mark the request failed on every rank."""
        if not recv_reqs or not self.model_config.is_multimodal:
            return

        tokenized_reqs = []
        for req in recv_reqs:
            if isinstance(req, (TokenizedGenerateReqInput, TokenizedEmbeddingReqInput)):
                tokenized_reqs.append(req)
            elif isinstance(
                req,
                (BatchTokenizedGenerateReqInput, BatchTokenizedEmbeddingReqInput),
            ):
                tokenized_reqs.extend(req.batch)
        if not tokenized_reqs or not has_shm_features(tokenized_reqs):
            return

        # 1. wait until every rank has opened the shared feature segments
        parallel = get_parallel()
        if parallel.attn_dp_enabled:
            if parallel.attn_tp_size > 1:
                barrier(group=parallel.attn_tp_group.cpu_group)
            if parallel.attn_cp_size > 1:
                barrier(group=parallel.attn_cp_group.cpu_group)
        elif parallel.tp_size > 1:
            barrier(group=parallel.tp_group.cpu_group)

        # 2. materialize independently so one bad VLM request does not stop the loop
        failed = torch.zeros(len(tokenized_reqs), dtype=torch.int32)
        for index, req in enumerate(tokenized_reqs):
            if not has_shm_features([req]):
                continue
            try:
                unwrap_shm_features(req)
            except Exception:
                logger.exception(
                    "Failed to materialize shared-memory multimodal features for rid=%s",
                    req.rid,
                )
                discard_shm_features(req)
                failed[index] = 1

        # 3. all ranks reject the same requests before entering model collectives
        if parallel.attn_dp_enabled:
            if parallel.attn_tp_size > 1:
                all_reduce(
                    failed, op=ReduceOp.MAX, group=parallel.attn_tp_group.cpu_group
                )
            if parallel.attn_cp_size > 1:
                all_reduce(
                    failed, op=ReduceOp.MAX, group=parallel.attn_cp_group.cpu_group
                )
        elif parallel.tp_size > 1:
            all_reduce(failed, op=ReduceOp.MAX, group=parallel.tp_group.cpu_group)

        error = MMInputsProcessError(
            "Failed to materialize shared-memory multimodal features on a scheduler rank."
        )
        for index, req in enumerate(tokenized_reqs):
            if failed[index].item():
                discard_shm_features(req)
                req.mm_inputs = error

    def _split_work_and_control_reqs(self, recv_reqs: List):
        # An AbortReq arrives behind its request on this DP group's own socket;
        # the work channel keeps that order, the broadcast from global rank 0 does not.
        work_reqs = [
            req
            for req in recv_reqs
            if isinstance(
                req,
                (
                    TokenizedGenerateReqInput,
                    TokenizedEmbeddingReqInput,
                    BatchTokenizedGenerateReqInput,
                    BatchTokenizedEmbeddingReqInput,
                    AbortReq,
                ),
            )
        ]
        control_reqs = [
            req
            for req in recv_reqs
            if not isinstance(
                req,
                (
                    TokenizedGenerateReqInput,
                    TokenizedEmbeddingReqInput,
                    BatchTokenizedGenerateReqInput,
                    BatchTokenizedEmbeddingReqInput,
                    AbortReq,
                ),
            )
        ]
        return work_reqs, control_reqs


def _broadcast_bytes_via_shm_exchange(
    payload: Optional[Union[bytes, bytearray, memoryview]],
    *,
    exchange: ShmTagExchange,
    group,
    src_rank: int,
    is_src: bool,
    decode: bool = True,
) -> Optional[Any]:
    """Broadcast raw bytes across a single-host ShmTagExchange via double-buffered SHM,
    falling back to Gloo broadcast for oversized payloads or non-writable SHM."""
    if is_src:
        if not payload:
            exchange.allgather_leader_value(0)
            return None
        size = len(payload)
        if (
            size <= _PAYLOAD_SHM_MAX_SIZE
            and exchange._ensure_payload_shm_sender()
            and size <= exchange._payload_slot_bytes
        ):
            slot = (exchange.seq + 1) & 1
            off = slot * exchange._payload_slot_bytes
            exchange._payload_mv[off : off + size] = payload
            exchange.allgather_leader_value(size | _PAYLOAD_SHM_FLAG)
            return payload
        exchange.allgather_leader_value(size)
        raw = payload if isinstance(payload, bytearray) else bytearray(payload)
        data = torch.frombuffer(raw, dtype=torch.uint8)
        torch.distributed.broadcast(data, src=src_rank, group=group)
        return payload

    hdr = exchange.allgather_leader_value(0)
    if hdr == 0:
        return None
    if hdr & _PAYLOAD_SHM_FLAG:
        size = hdr & (_PAYLOAD_SHM_FLAG - 1)
        exchange._attach_payload_shm_peer()
        slot = exchange.seq & 1
        off = slot * exchange._payload_slot_bytes
        mv = exchange._payload_mv[off : off + size]
        return pickle.loads(mv) if decode else mv
    data = torch.empty(hdr, dtype=torch.uint8)
    torch.distributed.broadcast(data, src=src_rank, group=group)
    mv = memoryview(data.numpy())
    return pickle.loads(mv) if decode else mv


def _broadcast_raw_bytes_via_exchange(
    payload: Optional[Union[bytes, bytearray]],
    *,
    exchange: ShmTagExchange,
    tp_group,
) -> Optional[Union[bytes, bytearray, memoryview]]:
    """Broadcast pre-encoded payload bytes using ShmTagExchange or HierTagExchange."""
    is_src = tp_group.rank == tp_group.ranks[0]
    if getattr(exchange, "supports_payload_shm", False):
        out = _broadcast_bytes_via_shm_exchange(
            payload,
            exchange=exchange,
            group=tp_group.cpu_group,
            src_rank=tp_group.ranks[0],
            is_src=is_src,
            decode=False,
        )
        return payload if is_src else out

    if getattr(exchange, "supports_hier_payload_shm", False):
        link = getattr(exchange, "link", None)
        local = exchange.local
        if is_src:
            if not payload:
                exchange.allgather_leader_value(0)
                return None
            size = len(payload)
            if (
                link is not None
                and size <= _PAYLOAD_SHM_MAX_SIZE
                and local._ensure_payload_shm_sender()
                and size <= local._payload_slot_bytes
            ):
                slot = (local.seq + 1) & 1
                off = slot * local._payload_slot_bytes
                mv = local._payload_mv[off : off + size]
                mv[:] = payload
                exchange.allgather_leader_value(size | _PAYLOAD_SHM_FLAG)
                link.send_raw(mv)
                return payload
            hdr = exchange.allgather_leader_value(size)
        else:
            hdr = exchange.allgather_leader_value(0)
            if hdr == 0:
                return None
            if hdr & _PAYLOAD_SHM_FLAG:
                size = hdr & (_PAYLOAD_SHM_FLAG - 1)
                if exchange.host == 0:
                    local._attach_payload_shm_peer()
                    slot = local.seq & 1
                    off = slot * local._payload_slot_bytes
                    return local._payload_mv[off : off + size]
                if exchange.is_leader:
                    if (
                        local._ensure_payload_shm_sender()
                        and size <= local._payload_slot_bytes
                    ):
                        slot = (local.seq + 1) & 1
                        off = slot * local._payload_slot_bytes
                        mv = local._payload_mv[off : off + size]
                        link.recv_raw_into(mv)
                        local.allgather_leader_value(hdr)
                        return mv
                    buf = bytearray(size)
                    link.recv_raw_into(memoryview(buf))
                    local.allgather_leader_value(size)
                    local_src = torch.distributed.get_process_group_ranks(local.group)[0]
                    data = torch.frombuffer(buf, dtype=torch.uint8)
                    torch.distributed.broadcast(data, src=local_src, group=local.group)
                    return memoryview(buf)
                local_hdr = local.allgather_leader_value(0)
                local_src = torch.distributed.get_process_group_ranks(local.group)[0]
                if local_hdr & _PAYLOAD_SHM_FLAG:
                    local._attach_payload_shm_peer()
                    slot = local.seq & 1
                    off = slot * local._payload_slot_bytes
                    return local._payload_mv[off : off + size]
                data = torch.empty(size, dtype=torch.uint8)
                torch.distributed.broadcast(data, src=local_src, group=local.group)
                return memoryview(data.numpy())
        size = hdr
        if size <= _PAYLOAD_SHM_MAX_SIZE:
            local_payload: Optional[Union[bytes, bytearray, memoryview]] = None
            if exchange.is_leader:
                leader_src = torch.distributed.get_process_group_ranks(
                    exchange.leaders
                )[0]
                if is_src:
                    assert payload is not None
                    raw = payload if isinstance(payload, bytearray) else bytearray(payload)
                    data = torch.frombuffer(raw, dtype=torch.uint8)
                    torch.distributed.broadcast(
                        data, src=leader_src, group=exchange.leaders
                    )
                    local_payload = payload
                else:
                    data = torch.empty(size, dtype=torch.uint8)
                    torch.distributed.broadcast(
                        data, src=leader_src, group=exchange.leaders
                    )
                    local_payload = memoryview(data.numpy())
            local_src = torch.distributed.get_process_group_ranks(local.group)[0]
            out = _broadcast_bytes_via_shm_exchange(
                local_payload,
                exchange=local,
                group=local.group,
                src_rank=local_src,
                is_src=exchange.is_leader,
                decode=False,
            )
            if is_src:
                return payload
            if exchange.is_leader:
                return local_payload
            return out
        # Oversized fallback across full tp_group.cpu_group
        if is_src:
            assert payload is not None
            raw = payload if isinstance(payload, bytearray) else bytearray(payload)
            data = torch.frombuffer(raw, dtype=torch.uint8)
            torch.distributed.broadcast(
                data, src=tp_group.ranks[0], group=tp_group.cpu_group
            )
            return payload
        data = torch.empty(size, dtype=torch.uint8)
        torch.distributed.broadcast(data, src=tp_group.ranks[0], group=tp_group.cpu_group)
        return memoryview(data.numpy())

    raw_bytes = b"" if not (is_src and payload) else bytes(payload)
    size = exchange.allgather([len(raw_bytes)])[0][0]
    if size == 0:
        return None
    if is_src:
        data = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8)
        torch.distributed.broadcast(
            data, src=tp_group.ranks[0], group=tp_group.cpu_group
        )
        return payload
    data = torch.empty(size, dtype=torch.uint8)
    torch.distributed.broadcast(data, src=tp_group.ranks[0], group=tp_group.cpu_group)
    return memoryview(data.numpy())


def _broadcast_via_exchange(
    recv_reqs: Optional[List], *, exchange: ShmTagExchange, tp_group
) -> List:
    """Same result as broadcast_pyobj; uses single-host or 2-level hierarchical
    double-buffered SHM payload exchange when available, falling back cleanly to
    Gloo for oversized payloads or mock exchanges."""
    is_src = tp_group.rank == tp_group.ranks[0]
    payload = (
        pickle.dumps(recv_reqs, protocol=pickle.HIGHEST_PROTOCOL)
        if is_src and recv_reqs
        else None
    )
    out = _broadcast_raw_bytes_via_exchange(
        payload, exchange=exchange, tp_group=tp_group
    )
    if out is None:
        return recv_reqs if (is_src and recv_reqs is not None) else []
    if is_src:
        assert recv_reqs is not None
        return recv_reqs
    return pickle.loads(out)
