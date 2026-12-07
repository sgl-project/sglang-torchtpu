"""TPU prefill/decode disaggregation backend backed by tpu-sync.

Raiden moves KV pages directly between TPU hosts (D2H -> network -> H2D) and
tracks transfer completion itself. SGLang only provides rendezvous: the decode
worker tells the target prefill worker "I want room R, reply to <my endpoint>",
the prefill worker replies with its page block-ids + raiden endpoint (and the
small aux/first-token blob), and the decode worker then issues a raiden pull.

This is the reverse direction from the push-based RDMA backends (mooncake/nixl):
raiden is consumer-pull, so the per-request block-ids flow prefill -> decode
(raiden's ``start_read`` needs the remote block-ids on the consumer side). The
existing ZMQ rank sockets and HTTP bootstrap server from ``CommonKVManager`` are
reused unchanged for the rendezvous.

When decode TP < prefill TP (e.g. 8TP->4TP2DP), a decode rank's kv-head slice
spans several prefill ranks, so a whole-block pull cannot place them.
That case switches to raiden's strided push-resharding. Each prefill source
stages its blocks device->host, then pushes its head-slice strided
into the decode block's sub-region; the decode receiver auto-H2Ds the assembled
host staging into HBM. Schedules are built in ``reshard_schedule.py``.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import inspect
import math
import os
import threading
import time
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Literal,
    Optional,
    Sequence,
    Set,
    Tuple,
)

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import KVArgs, KVPoll, StateType
from sglang.srt.disaggregation.common.conn import (
    CommonKVBootstrapServer,
    CommonKVManager,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.runtime_context import get_disagg, get_schedule
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.network import NetworkAddress
from sglang_tpu.disaggregation.raiden.common import (
    CHUNK_ANNOUNCE_TOKENS,
    DEFAULT_KV_PORT,
    DRAFT_PORT_OFFSET,
    PORTS_PER_RANK,
    QUEST_PORT_OFFSET,
    STATE_PORT_OFFSET,
    SWA_PORT_OFFSET,
    RaidenKVCacheGroups,
    _tcp_endpoint,
    get_raiden_kv_caches,
    kv_layout_of,
    logger,
)
from sglang_tpu.disaggregation.raiden.dram_offload_channel import DramOffloadChannel
from sglang_tpu.disaggregation.raiden.host_pool import (
    WINDOW_SLOTS_PER_FULL_SLOT,
    StagingAdmission,
    auto_rank_budget_bytes,
    node_worker_rank,
    ranks_per_node,
    slot_host_bytes,
    slots_within_budget,
    split_staging_layers,
)
from sglang_tpu.disaggregation.raiden.pool_spans import (
    _BLOCK_MAJOR_KV_RANK,
    _FUSED_KV_RANK,
)
from sglang_tpu.disaggregation.raiden.receiver import (
    RaidenKVReceiver,
    RaidenReceiverMixin,
)
from sglang_tpu.disaggregation.raiden.reshard_schedule import (
    ReshardGeometry,
    head_pair_bytes,
)
from sglang_tpu.disaggregation.raiden.sender import RaidenKVSender, RaidenSenderMixin
from sglang_tpu.disaggregation.raiden.serde import (
    LAYER_MAJOR_KV_LAYOUT,
    PER_LAYER_KV_LAYOUT,
    UNIFIED_SWA_KV_LAYOUT,
    Blocks,
    Chunk,
    MessageTag,
    PullReq,
    ReshardBlocks,
    ReshardChunk,
    ReshardChunkReady,
    ReshardReady,
    ReshardReq,
    RoomFailed,
)
from sglang_tpu.disaggregation.raiden.state import DecodeState, PrefillState
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.kv_pool import (
    TpuLayerMajorMHATokenToKVPool,
    TpuSeqAlongLaneKVPool,
)
from sglang_tpu.unified_kv_pool import TpuUnifiedSWAKVPool

if TYPE_CHECKING:
    from tpu_sync.api.torch.kv_cache_manager import SettledTransfer

# Re-exported so that "from …raiden.conn import X" keeps resolving for the
# callers and tests that predate the split into common/sender/receiver.
__all__ = [
    "CHUNK_ANNOUNCE_TOKENS",
    "DEFAULT_KV_PORT",
    "RaidenKVBootstrapServer",
    "RaidenKVCacheGroups",
    "RaidenKVManager",
    "RaidenKVReceiver",
    "RaidenKVSender",
    "_tcp_endpoint",
    "get_raiden_kv_caches",
    "logger",
]


def _describe_failure(
    *, side: Literal["send", "receive"], transfer: SettledTransfer
) -> str:
    """Why raiden failed ``transfer``, in raiden's field names, leaving out the
    fields it did not report."""
    parts = [f"Raiden {side} failed: req_id={transfer.req_id}"]
    if transfer.code is not None:
        parts.append(f"code={transfer.code}")
    if transfer.phase is not None:
        parts.append(f"phase={transfer.phase}")
    if transfer.peer is not None:
        parts.append(f"peer={transfer.peer}")
    if transfer.elapsed_ns is not None:
        parts.append(f"elapsed_ms={transfer.elapsed_ns / 1e6:.1f}")
    if transfer.reason is not None:
        parts.append(f"reason={transfer.reason}")
    return " ".join(parts)


def _accepts_staging_layers() -> bool:
    """Whether the installed tpu-sync KVCacheManager takes num_staging_layers
    (google/tpu-sync#1402); older wheels only keep full host mirrors."""
    from tpu_sync.api.torch.kv_cache_manager import KVCacheManager

    parameters = inspect.signature(KVCacheManager).parameters.values()
    return any(
        p.name == "num_staging_layers" or p.kind is inspect.Parameter.VAR_KEYWORD
        for p in parameters
    )


class RaidenKVManager(
    RaidenSenderMixin,
    RaidenReceiverMixin,
    CommonKVManager,
):
    """KV manager for the raiden prefill/decode transport.

    FIXME: the ZMQ rendezvous scaffolding here (per-rank listener socket,
    handshake message routing, poll draining) overlaps the tpu backend's
    ``base.py`` control plane. Consolidate onto a shared base so raiden reuses it
    instead of reimplementing the coordination.
    """

    # The legacy transport unless set_kv_caches builds a pipeline transfer.
    _pipeline = None
    # Channel of the KV offload to decode DRAM (dram_offload_channel.py);
    # None unless __init__ finds the switch on.
    dram_offload_channel: Optional[DramOffloadChannel] = None
    _pipeline_enabled = False
    # Host layer buffers per transfer, from SGLANG_TPU_RAIDEN_STAGING_LAYERS.
    _staging_layers_total = 0
    # Whether an engine stages through fewer host buffers than device layers.
    _bounded_staging = False
    _listener_start_read = False
    # Seconds between decode listener sweeps, from
    # SGLANG_RAIDEN_LISTENER_SWEEP_INTERVAL_S.
    _listener_sweep_interval_s = 1.0
    _stop_listener: Optional[threading.Event] = None
    _last_scheduler_drain = float("-inf")
    # Layout tag of the registered KV tensors, sent with every CHUNK and BLOCKS.
    kv_layout: str = PER_LAYER_KV_LAYOUT
    # Shared-buffer Full+SWA pool when --enable-unified-memory is active.
    _unified_swa_pool: Optional[TpuUnifiedSWAKVPool] = None
    # Layer-major pools when SGLANG_TPU_USE_LAYER_MAJOR_KV / STEP_C_KN is active.
    _full_layer_major_pool: Optional[TpuLayerMajorMHATokenToKVPool] = None
    _swa_layer_major_pool: Optional[TpuLayerMajorMHATokenToKVPool] = None
    _seq_along_lane: bool = False
    # Speculative draft engine when target uses TpuUnifiedSWAKVPool.
    _draft_engine: Optional[Any] = None
    _draft_kv_caches: Tuple[Any, ...] = ()
    _draft_is_swa: bool = False
    _draft_swa_sidecar: Optional[Any] = None
    _draft_engine_max_blocks = 0
    draft_raiden_endpoint: Optional[str] = None
    # Quest k_summary engine for full-attention pages when SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K > 0.
    _quest_engine: Optional[Any] = None
    _quest_kv_caches: Tuple[Any, ...] = ()
    _quest_engine_max_blocks = 0
    quest_raiden_endpoint: Optional[str] = None
    # State engine: one row per request for GDN, or multi-page request rings for DSV4.
    _state_engine: Optional[Any] = None
    _state_kv_caches: Tuple[Any, ...] = ()
    _state_type: StateType = StateType.MAMBA
    _state_max_blocks: int = 1
    _state_engine_max_blocks = 0
    _committed_state_row: Optional[Callable[[int], int]] = None
    _read_state_meta: Optional[Callable[[Sequence[int]], bytes]] = None
    _write_state_meta: Optional[Callable[[Sequence[int]], bytes]] = None
    state_raiden_endpoint: Optional[str] = None
    _saw_chunk_keys: bool = False

    def __init__(
        self,
        args: KVArgs,
        disaggregation_mode: DisaggregationMode,
        server_args: ServerArgs,
        is_mla_backend: Optional[bool] = False,
    ):
        super().__init__(args, disaggregation_mode, server_args, is_mla_backend)

        self._message_handlers = {
            PullReq.TAG: self._on_pull_req,
            Blocks.TAG: self._on_blocks,
            ReshardReq.TAG: self._on_reshard_req,
            ReshardBlocks.TAG: self._on_reshard_blocks,
            ReshardReady.TAG: self._on_reshard_ready,
            Chunk.TAG: self._on_chunk,
            ReshardChunk.TAG: self._on_reshard_chunk,
            ReshardChunkReady.TAG: self._on_reshard_chunk_ready,
            RoomFailed.TAG: self._on_room_failed,
        }
        if tpu_envs.SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM.get():
            self.dram_offload_channel = DramOffloadChannel(self)
            self._message_handlers.update(self.dram_offload_channel.message_handlers())

        self._engine: Optional[Any] = None  # raiden KVCacheManager
        self._swa_engine: Optional[Any] = None
        self._kv_caches: Optional[list] = None
        self._swa_kv_caches: Optional[list] = None
        self.raiden_endpoint: Optional[str] = None
        self.swa_raiden_endpoint: Optional[str] = None
        self._pipeline = None
        # Pipeline stages always transfer by named layer pools; a DP or TP
        # decode opts in to consume from a pipeline prefill.
        self._pipeline_enabled = self.pp_size > 1 or (
            disaggregation_mode == DisaggregationMode.DECODE
            and tpu_envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.get()
        )
        self._pipeline_init_lock = threading.Lock()
        self._pipeline_messages = []
        # Each rank reserves control+data ports for full KV, SWA KV and GDN
        # state. The
        # rank counts every worker on the node -- attention-TP ranks of every
        # context-parallel, attention-DP, and system-DP replica -- so
        # replicas never share a port, an engine id, or a uuid namespace.
        base_port = tpu_envs.SGLANG_RAIDEN_KV_PORT.get()
        self._local_rank = node_worker_rank(
            self.attn_tp_rank,
            self.attn_tp_size,
            self.attn_dp_rank,
            self.attn_dp_size,
            self.system_dp_rank,
            self.attn_cp_rank,
            self.attn_cp_size,
            self.pp_rank,
            self.pp_size,
        )
        self._control_port = base_port + PORTS_PER_RANK * self._local_rank
        self._timeout_s = tpu_envs.SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S.get()
        self._transfer_parallelism = (
            tpu_envs.SGLANG_TPU_RAIDEN_TRANSFER_PARALLELISM.get()
        )
        if self._transfer_parallelism < 1:
            raise ValueError(
                f"{tpu_envs.SGLANG_TPU_RAIDEN_TRANSFER_PARALLELISM.name} must be >= 1"
            )
        # Raiden reads its own TPU_RAIDEN_DYNAMIC_HOST_STAGING when the engine is
        # built in this process. Store the resolved value back so later reads
        # do not mistake the variable set here for the deprecated alias.
        dynamic_host_staging = tpu_envs.SGLANG_RAIDEN_DYNAMIC_HOST_STAGING.get()
        tpu_envs.SGLANG_RAIDEN_DYNAMIC_HOST_STAGING.set(dynamic_host_staging)
        os.environ["TPU_RAIDEN_DYNAMIC_HOST_STAGING"] = (
            "1" if dynamic_host_staging else "0"
        )
        self._dynamic_host_staging = dynamic_host_staging
        self._staging_layers_total = tpu_envs.SGLANG_TPU_RAIDEN_STAGING_LAYERS.get()
        if self._staging_layers_total < 0:
            raise ValueError(
                f"{tpu_envs.SGLANG_TPU_RAIDEN_STAGING_LAYERS.name} must be >= 0"
            )
        # Whether KV moves chunk by chunk as the prefill commits it, or in one
        # transfer after the whole prefill; decided from the KV layout when the
        # pool tensors are handed over.
        self.chunked_transfer = False
        self._saw_chunk_keys = False

        # Completion sets, drained from raiden and keyed by str(room). Persist
        # until clear() so repeated poll() calls before the framework advances
        # keep reporting the same terminal state.
        self._completed_send: Set[str] = set()
        # Raiden's finish time (perf_counter seconds) per sent id, if reported.
        self._send_done_at: Dict[str, float] = {}
        self._completed_recv: Set[str] = set()
        self._failed: Set[str] = set()
        # Transfer ids the engine reported failed. Only these mean raiden has
        # released the transfer's staging; a room failed for a logical reason
        # (abort, timeout, peer death) shares its id with its closing read, so
        # room failure must never read as native settlement.
        self._native_failed: Set[str] = set()
        # Reads registered for the decode to pull, by request id and
        # publish time. This is populated only by prefill managers, but the
        # shared engine-drain path settles it for both manager roles. A lease
        # is the room's claim on its pages: it starts before the (possibly
        # blocking) registration and settles when the engine reports the read
        # served or failed (raiden expires a read nobody pulls at its
        # deadline). Exception: once the room's closing read has settled, its
        # unread chunk leases are dropped early -- see
        # _settle_sender_reads_locked.
        self._send_reads: Dict[int, Set[str]] = {}
        # Chunk read ids dropped early by that exception. Raiden cannot cancel
        # a read, so each still expires natively at its deadline; when
        # poll_stats reports that expiry, the id is removed from here instead
        # of failing the room.
        self._superseded_sender_reads: Set[str] = set()
        # Reads issued and not yet settled, with the host staging pages each
        # holds. Raiden seats a read in pages of the pool it allocated at
        # startup and rejects a read it cannot seat, so the decode side admits
        # a read only while the pool has room for it and leaves the rest in
        # the transfer queue.
        self._pulling: Optional[StagingAdmission] = None
        # Reads of rooms the framework dropped while they were still in
        # flight. Raiden cannot cancel a read, so the read keeps its admission
        # until the engine reports it settled.
        self._pulling_cleared: Set[str] = set()
        # Rooms this side gave up on, by when. The peer (or this side's own
        # compute) may still act on them; frames and send calls for a
        # tombstoned room are dropped, so it cannot be resurrected. Entries
        # age out rather than leaving with the room, because frames can
        # arrive after the room is cleared.
        self._aborted: Dict[int, float] = {}
        # Receiver plans of rooms the framework dropped while their push was
        # still in flight, by request id. Raiden cannot cancel a push and
        # keeps delivering into the plan, so the plan stays registered until
        # the engine reports the push settled.
        self._cleared_plans: Dict[str, int] = {}
        # Sender plans whose D2H stage timed out while the copy was still
        # running, as (uuid, room, future). Unregistering would free the
        # staging under the copy -- and the room's pages are what the copy
        # reads -- so both are kept until the future settles.
        self._stale_plans: List[Tuple[int, int, Any]] = []
        # Engine name ("full" / "swa") -> monotonic time its poll_stats began
        # raising on every poll; an engine is absent while its polls succeed.
        self._engine_poll_failing_since: Dict[str, float] = {}
        self._full_engine_max_blocks = 0
        self._swa_engine_max_blocks = 0
        self._engine_lock = threading.Lock()
        # Serializes every request_status read/update/clear for this manager,
        # so a terminal Failed can never interleave with a progress update.
        self._status_lock = threading.Lock()
        # Orders chunk announcements against the closing reply. Both travel
        # the same socket, so whatever is sent first also arrives first; this
        # lock decides that order, and an announcement that loses the race is
        # skipped -- its pages then ride the closing transfer.
        self._announce_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._drain_lock = threading.Lock()
        self._stop_listener = threading.Event()

        self._prefill: Optional[PrefillState] = None
        self._decode: Optional[DecodeState] = None
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            self._prefill = PrefillState(
                announce_pages=max(
                    1, -(-CHUNK_ANNOUNCE_TOKENS // int(self.kv_args.page_size))
                )
            )
        else:
            # Detects a prefill that stopped answering and fails its rooms.
            self._start_heartbeat_checker_thread()
            self._decode = DecodeState()
            self._listener_start_read = tpu_envs.SGLANG_RAIDEN_LISTENER_START_READ.get()
            self._listener_sweep_interval_s = self._read_listener_sweep_interval()

        # Native I/O tracking stays on the manager: it survives room cleanup.
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            self._reshard_pushes_pending: Dict[int, int] = {}
            # Push (d2h wait + per-layer push_registered_plan) runs off the
            # _listen dispatch thread. raiden runs SyncPush unlocked, so
            # _reshard_push_lock serializes register+push across workers.
            self._push_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=max(1, tpu_envs.SGLANG_RAIDEN_PUSH_WORKERS.get()),
                thread_name_prefix="raiden-reshard-push",
            )
            self._reshard_push_lock = threading.Lock()
        else:
            self._reshard_plans: Dict[int, Dict[str, int]] = {}
        self._listener = threading.Thread(target=self._listen, daemon=True)
        self._listener.start()

    # ----- resharding geometry / host-slot helpers --------------------------

    def _make_geometry(self, src_attn_tp: int, dst_attn_tp: int, *, swa: bool = False):
        """ReshardGeometry for a (src_attn_tp -> dst_attn_tp) transfer, sized from
        the local fused KV tensor (the K+V head-pair granule matches on both
        sides) and the global kv-head count.

        ``swa`` sizes it from the sliding-window sub-pool instead. Its layers
        carry the same kv-head count as the full pool -- windowing bounds how
        many tokens are kept, not how the heads are sharded -- so only the
        head-pair granule is read from the other tensor, and the head-slice math
        is identical. Taking it from the SWA tensor rather than assuming it
        matches keeps the two pools free to differ in dtype or head_dim.
        """
        tensors = self._swa_kv_caches if swa else self._kv_caches
        if not tensors:
            raise RuntimeError(
                "Raiden has no "
                + ("sliding-window" if swa else "full-attention")
                + " KV tensors to build a reshard geometry from"
            )
        tensor = tensors[0]
        # Resharding runs only for unequal attention TP (the pull path serves
        # equal TP), and it slices per-layer heads a bundle row does not expose.
        if len(tensor.shape) == _BLOCK_MAJOR_KV_RANK and src_attn_tp != dst_attn_tp:
            raise ValueError(
                "Raiden push resharding moves per-layer kv-head slices, which a "
                "block-major KV bundle (SGLANG_TPU_USE_BLOCK_MAJOR_KV) does not "
                f"have; got attention TP {src_attn_tp} on prefill and "
                f"{dst_attn_tp} on decode. Run both at equal attention TP or "
                "unset SGLANG_TPU_USE_BLOCK_MAJOR_KV on both."
            )
        if self.kv_layout == LAYER_MAJOR_KV_LAYOUT and src_attn_tp != dst_attn_tp:
            raise ValueError(
                "Raiden push resharding does not support layer-major KV bundles "
                f"(SGLANG_TPU_USE_LAYER_MAJOR_KV) across unequal attention TP "
                f"({src_attn_tp} vs {dst_attn_tp}); run both at equal attention TP."
            )
        is_seq_along_lane = self._seq_along_lane or isinstance(
            getattr(self._unified_swa_pool, "kv_pool", None), TpuSeqAlongLaneKVPool
        )
        if (len(tensor.shape) != _FUSED_KV_RANK or is_seq_along_lane) and (
            src_attn_tp != dst_attn_tp or len(tensor.shape) < _FUSED_KV_RANK
        ):
            raise ValueError(
                "Raiden push resharding requires 5D token-major fused KV tensors, "
                f"got {len(tensor.shape)}D shape {tuple(tensor.shape)} for "
                f"attention TP {src_attn_tp} on prefill and {dst_attn_tp} on decode. "
                "Run both at equal attention TP for blocked MXINT8 or "
                "seq-along-lane KV layouts."
            )
        hp = head_pair_bytes(tensor)
        # Distinct model kv-head count (model_config.get_total_num_kv_heads()),
        # set on both the prefill and decode KVArgs.
        total_kv_heads = int(self.kv_args.total_kv_head_num)
        return ReshardGeometry(src_attn_tp, dst_attn_tp, hp, total_kv_heads)

    # ----- engine lifecycle -------------------------------------------------

    def set_kv_caches(self, kv_caches: RaidenKVCacheGroups) -> None:
        """Hand raiden the per-layer device KV tensors and build the engine.

        Called by prefill.py/decode.py right after construction (the KV pool is
        only available there). Raiden indexes each tensor's major dim as a
        block/page, which matches the TPU fused KV pool layout
        ([num_blocks, page_size, ...]).
        """
        self._kv_caches = list(kv_caches.full)
        self._swa_kv_caches = list(kv_caches.swa)
        self._unified_swa_pool = kv_caches.unified_swa_pool
        self._full_layer_major_pool = kv_caches.full_layer_major_pool
        self._swa_layer_major_pool = kv_caches.swa_layer_major_pool
        self._draft_kv_caches = list(kv_caches.draft)
        self._draft_is_swa = kv_caches.draft_is_swa
        self._draft_swa_sidecar = kv_caches.draft_swa_sidecar
        self._quest_kv_caches = tuple(kv_caches.quest_k_summary)
        self._seq_along_lane = kv_caches.seq_along_lane
        self.kv_layout = (
            UNIFIED_SWA_KV_LAYOUT
            if self._unified_swa_pool is not None
            else (
                LAYER_MAJOR_KV_LAYOUT
                if (
                    self._full_layer_major_pool is not None
                    or self._swa_layer_major_pool is not None
                )
                else kv_layout_of(self._kv_caches)
            )
        )
        if self._prefill is not None and self._full_layer_major_pool is not None:
            page_size = int(getattr(self.kv_args, "page_size", 0) or 1)
            self._prefill.announce_pages = (
                max(1, -(-CHUNK_ANNOUNCE_TOKENS // page_size))
                * self._full_block_multiplier()
            )
        if self._unified_swa_pool is not None:
            page_bytes = sum(int(buf[0].nbytes) for buf in self._kv_caches) or getattr(
                self, "kv_item_lens_sum", 0
            )
            draft_bytes = sum(int(buf[0].nbytes) for buf in self._draft_kv_caches)
            self.kv_item_lens_sum = page_bytes + (
                0 if self._draft_is_swa else draft_bytes
            )
            self.state_item_lens_sum = (
                page_bytes * self._unified_swa_pool.layout.num_swa_groups
                + (draft_bytes if self._draft_is_swa else 0)
            )
        self._state_kv_caches = tuple(kv_caches.state)
        self._state_type = kv_caches.state_type
        self._state_max_blocks = kv_caches.state_max_blocks
        self._committed_state_row = kv_caches.committed_state_row
        self._read_state_meta = kv_caches.read_state_meta
        self._write_state_meta = kv_caches.write_state_meta
        if (
            self._state_kv_caches
            and self._state_type == StateType.MAMBA
            and self._committed_state_row is None
        ):
            raise RuntimeError("Raiden GDN state tensors need a committed-row mapping")
        if kv_caches.num_hidden_full and not self._pipeline_enabled:
            raise NotImplementedError(
                "SGLANG_TPU_PD_DECODE_DRAFT_PREFILL moves the draft hidden rows as a "
                "named layer pool; it needs the Raiden pipeline transfer (a PP "
                "prefill, and SGLANG_RAIDEN_PIPELINE_TRANSFER on the decode)."
            )
        if self._pipeline_enabled:
            if self._unified_swa_pool is not None:
                raise NotImplementedError(
                    "Raiden pipeline transfer does not support TpuUnifiedSWAKVPool "
                    "(--enable-unified-memory); disable pipeline parallelism and "
                    f"{tpu_envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.name}."
                )
            if self._state_kv_caches:
                raise NotImplementedError(
                    "Raiden pipeline transfer does not move GDN (linear-attention) "
                    "state yet; serve hybrid linear-attention models without "
                    "pipeline parallelism or "
                    f"{tpu_envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.name}."
                )
            if self._quest_kv_caches:
                raise NotImplementedError(
                    "Raiden pipeline transfer does not move Quest k_summary caches "
                    "yet; disable pipeline parallelism / "
                    f"{tpu_envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.name} or set "
                    f"{tpu_envs.SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K.name}=0."
                )
            if (
                self._full_layer_major_pool is not None
                or self._swa_layer_major_pool is not None
            ):
                raise NotImplementedError(
                    "Raiden pipeline transfer does not support layer-major KV bundles "
                    f"({tpu_envs.SGLANG_TPU_USE_LAYER_MAJOR_KV.name}); disable pipeline "
                    f"parallelism and {tpu_envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.name}."
                )
            from sglang_tpu.disaggregation.raiden.pool_transfer import (
                RaidenPoolTransfer,
            )

            pipeline = RaidenPoolTransfer(self, kv_caches)
            self._engine = pipeline.engine
            self.raiden_endpoint = pipeline.controller
            self.chunked_transfer = False
            with self._pipeline_init_lock:
                self._pipeline = pipeline
                for message in self._pipeline_messages:
                    pipeline.on_message(message)
                self._pipeline_messages.clear()
            return
        # Full-attention KV moves piece by piece during the prefill. A hybrid
        # model's sliding-window pool holds only the last window, which is
        # settled when the prefill ends, so it rides on the closing read, as
        # does GDN state.
        self.chunked_transfer = True
        if not self._kv_caches:
            raise RuntimeError(
                "Raiden requires at least one full-attention KV cache tensor"
            )
        self._build_engine()

    def _build_engine(self) -> None:
        if self._engine is not None or self._kv_caches is None:
            return
        if self._staging_layers_total and not _accepts_staging_layers():
            # TODO(chenjincheng): Remove once tpu-sync-torch is pinned past
            # google/tpu-sync#1489; this pin predates num_staging_layers.
            logger.warning(
                "%s=%d ignored: the installed tpu-sync-torch KVCacheManager has "
                "no num_staging_layers; keeping full host mirrors.",
                tpu_envs.SGLANG_TPU_RAIDEN_STAGING_LAYERS.name,
                self._staging_layers_total,
            )
            self._staging_layers_total = 0
        max_blocks = self._max_request_blocks() * self._full_block_multiplier()
        if self._unified_swa_pool is not None:
            max_blocks += (
                self._unified_swa_pool.layout.num_swa_groups
                * self._swa_max_request_blocks()
            )
        engines = [(self._kv_caches, max_blocks)]
        if self._swa_kv_caches:
            swa_max_blocks = (
                self._swa_max_request_blocks() * self._swa_block_multiplier()
            )
            engines.append((self._swa_kv_caches, swa_max_blocks))
        if self._draft_kv_caches:
            draft_max_blocks = (
                self._swa_max_request_blocks()
                if self._draft_is_swa
                else self._max_request_blocks()
            )
            engines.append((self._draft_kv_caches, draft_max_blocks))
        layers = split_staging_layers(
            [len(t) for t, _ in engines], self._staging_layers_total
        )
        if self._state_kv_caches:
            # GDN state engines keep every layer.
            state_max_blocks = self._state_max_blocks
            engines.append((list(self._state_kv_caches), state_max_blocks))
            layers.append(len(self._state_kv_caches))
        if self._quest_kv_caches:
            # Quest k_summary is tiny (256 B/page/layer), so keep every layer
            # without reducing staging layers on the primary KV engine.
            quest_max_blocks = (
                self._max_request_blocks() * self._full_block_multiplier()
            )
            engines.append((self._quest_kv_caches, quest_max_blocks))
            layers.append(len(self._quest_kv_caches))
        self._bounded_staging = any(
            n < len(tensors) for (tensors, _), n in zip(engines, layers)
        )
        sizes = self._size_host_staging(engines, layers)
        size_idx = 0
        num_slots, staging_layers = sizes[size_idx]
        size_idx += 1
        self.raiden_endpoint, self._engine = self._start_engine(
            kv_caches=self._kv_caches,
            port=self._control_port,
            max_blocks=max_blocks,
            num_slots=num_slots,
            staging_layers=staging_layers,
        )
        self._full_engine_max_blocks = max_blocks
        pool_pages = num_slots * max_blocks
        swa_pool_pages = None
        state_pool_pages = None
        draft_pool_pages = None
        quest_pool_pages = None
        logger.info(
            "RaidenKVManager rank%d engine up | endpoint=%s kv_tensors=%d "
            "max_blocks=%d num_slots=%d pool_pages=%d chunked=%d parallelism=%d",
            self.attn_tp_rank,
            self.raiden_endpoint,
            len(self._kv_caches),
            max_blocks,
            num_slots,
            pool_pages,
            int(self.chunked_transfer),
            self._transfer_parallelism,
        )
        if self._swa_kv_caches:
            swa_num_slots, swa_staging_layers = sizes[size_idx]
            size_idx += 1
            self.swa_raiden_endpoint, self._swa_engine = self._start_engine(
                kv_caches=self._swa_kv_caches,
                port=self._control_port + SWA_PORT_OFFSET,
                max_blocks=swa_max_blocks,
                num_slots=swa_num_slots,
                staging_layers=swa_staging_layers,
            )
            self._swa_engine_max_blocks = swa_max_blocks
            swa_pool_pages = swa_num_slots * swa_max_blocks
            logger.info(
                "RaidenKVManager rank%d SWA engine up | endpoint=%s "
                "kv_tensors=%d max_blocks=%d num_slots=%d pool_pages=%d",
                self.attn_tp_rank,
                self.swa_raiden_endpoint,
                len(self._swa_kv_caches),
                swa_max_blocks,
                swa_num_slots,
                swa_pool_pages,
            )
        if self._draft_kv_caches:
            draft_num_slots, draft_staging_layers = sizes[size_idx]
            size_idx += 1
            self.draft_raiden_endpoint, self._draft_engine = self._start_engine(
                kv_caches=list(self._draft_kv_caches),
                port=self._control_port + DRAFT_PORT_OFFSET,
                max_blocks=draft_max_blocks,
                num_slots=draft_num_slots,
                staging_layers=draft_staging_layers,
            )
            self._draft_engine_max_blocks = draft_max_blocks
            draft_pool_pages = draft_num_slots * draft_max_blocks
        if self._state_kv_caches:
            state_num_slots, _ = sizes[size_idx]
            size_idx += 1
            self.state_raiden_endpoint, self._state_engine = self._start_engine(
                kv_caches=list(self._state_kv_caches),
                port=self._control_port + STATE_PORT_OFFSET,
                max_blocks=state_max_blocks,
                num_slots=state_num_slots,
            )
            self._state_engine_max_blocks = state_max_blocks
            state_pool_pages = state_num_slots * state_max_blocks
            logger.info(
                "RaidenKVManager rank%d state engine up | endpoint=%s "
                "layers=%d max_blocks=%d num_slots=%d pool_pages=%d",
                self.attn_tp_rank,
                self.state_raiden_endpoint,
                len(self._state_kv_caches),
                state_max_blocks,
                state_num_slots,
                state_pool_pages,
            )
        if self._quest_kv_caches:
            quest_num_slots, quest_staging_layers = sizes[size_idx]
            size_idx += 1
            self.quest_raiden_endpoint, self._quest_engine = self._start_engine(
                kv_caches=list(self._quest_kv_caches),
                port=self._control_port + QUEST_PORT_OFFSET,
                max_blocks=quest_max_blocks,
                num_slots=quest_num_slots,
                staging_layers=quest_staging_layers,
            )
            self._quest_engine_max_blocks = quest_max_blocks
            quest_pool_pages = quest_num_slots * quest_max_blocks
            logger.info(
                "RaidenKVManager rank%d Quest k_summary engine up | endpoint=%s "
                "layers=%d max_blocks=%d num_slots=%d pool_pages=%d",
                self.attn_tp_rank,
                self.quest_raiden_endpoint,
                len(self._quest_kv_caches),
                quest_max_blocks,
                quest_num_slots,
                quest_pool_pages,
            )
        # Each engine's pool is handed out read by read, so the pages the
        # decode may hold in flight are the pages raiden reserved.
        self._pulling = StagingAdmission(
            pool_pages,
            swa_pool_pages,
            state_pool_pages,
            draft_pool_pages,
            quest_pool_pages,
        )

    def _start_engine(
        self,
        *,
        kv_caches: List[Any],
        port: int,
        max_blocks: int,
        num_slots: int,
        staging_layers: Optional[int] = None,
    ) -> Tuple[str, Any]:
        """Endpoint and raiden engine serving kv_caches on control port port."""
        # TPU-only import, deferred so the disaggregation module imports cleanly
        # on hosts without tpu_sync. Raiden owns the transport, host staging,
        # D2H/H2D DMA, and completion tracking; it indexes each KV tensor's major
        # dim as a page, matching the TPU fused KV pool ([num_blocks, page, ...]).
        from tpu_sync.api.torch.kv_cache_manager import KVCacheManager

        endpoint = NetworkAddress(host=self.local_ip, port=port).to_host_port_str()
        options = {}
        if _accepts_staging_layers():
            options["num_staging_layers"] = staging_layers
        engine = KVCacheManager(
            kv_caches=kv_caches,
            node_id=self._local_rank,
            local_control_port=port,
            max_blocks=max_blocks,
            num_slots=num_slots,
            timeout_s=self._timeout_s,
            parallelism=self._transfer_parallelism,
            **options,
        )
        return endpoint, engine

    def _size_host_staging(
        self, engines: List[Tuple[List[Any], int]], layers: List[int]
    ) -> List[Tuple[int, int]]:
        """Size all engine staging pools within this rank's host-memory budget.

        Each engine's slot cost is its host layer buffer count multiplied by
        max_blocks and the widest layer's bytes per page.

        Fixed-slot engines receive the same number of slots. Dynamic staging
        assigns WINDOW_SLOTS_PER_FULL_SLOT slots to each remaining engine for
        every full-attention slot. Choose the largest full-attention slot count
        whose combined allocation fits the rank budget, and cap every engine at
        _slot_ceiling, which is the most slots a rank can claim.

        Args:
            engines: (KV tensors, max_blocks per slot) pairs, with full attention
                first, followed by any sliding-window or state engines.
            layers: Host layer buffer counts for the engines, in matching order.

        Returns:
            A list of (slot count, host layer buffer count) pairs in engine order.
            Every engine gets at least one slot, even over the budget.

        Example:
            With a 64 GiB node budget and eight local ranks, each rank gets 8 GiB.
            For Muse Spark with two full-attention buffers and six SWA buffers:
                Full slot: 2 * 1120 pages * 128 KiB = 280 MiB.
                SWA slot:  6 *    9 pages * 128 KiB = 6.75 MiB.
            Fixed-slot mode fits floor(8192 / 286.75) = 28 slots per engine,
            returning [(28, 2), (28, 6)].
        """
        slot_bytes = []
        for (tensors, max_blocks), num_layers in zip(engines, layers):
            slot_bytes.append(slot_host_bytes(tensors, max_blocks, num_layers))

        other_slots_per_full_slot = 1
        if self._dynamic_host_staging:
            other_slots_per_full_slot = WINDOW_SLOTS_PER_FULL_SLOT

        is_full_engine = [
            i == 0
            or (tensors is self._draft_kv_caches and not self._draft_is_swa)
            or (tensors is self._quest_kv_caches)
            for i, (tensors, _) in enumerate(engines)
        ]
        full_slot_bytes = sum(
            sb for sb, is_full in zip(slot_bytes, is_full_engine) if is_full
        )
        other_slot_bytes_per_group = sum(
            sb for sb, is_full in zip(slot_bytes, is_full_engine) if not is_full
        )
        other_slot_bytes = other_slots_per_full_slot * other_slot_bytes_per_group
        local_ranks = ranks_per_node(
            self.attn_tp_size,
            self.attn_dp_size,
            self.system_dp_size,
            self.server_args.nnodes,
            self.attn_cp_size,
            self.pp_size,
        )
        ceiling = self._slot_ceiling()
        budget = auto_rank_budget_bytes(
            base_budget_bytes=self._rank_budget_bytes(),
            local_ranks=local_ranks,
            full_slot_bytes=full_slot_bytes,
            other_slot_bytes_per_group=other_slot_bytes_per_group,
            other_slots_per_full_slot=other_slots_per_full_slot,
            ceiling=ceiling,
            env_is_set=tpu_envs.SGLANG_RAIDEN_HOST_POOL_GB.is_set(),
        )
        full_slots = slots_within_budget(
            budget, full_slot_bytes + other_slot_bytes, ceiling
        )

        other_slots = min(full_slots * other_slots_per_full_slot, ceiling)
        counts = [full_slots if is_full else other_slots for is_full in is_full_engine]
        staging_bytes = sum(c * sb for c, sb in zip(counts, slot_bytes))
        from sglang_tpu.disaggregation.raiden.pool_transfer import (
            warn_if_staging_exceeds_premapped,
        )
        from sglang_tpu.tpu_platform import get_tpu_premapped_buffer_bytes

        premapped_bytes = get_tpu_premapped_buffer_bytes()
        if premapped_bytes is not None and premapped_bytes > 0:
            warn_if_staging_exceeds_premapped(
                staging_bytes=staging_bytes, premapped_bytes=premapped_bytes
            )
        logger.info(
            "RaidenKVManager rank%d host staging | rank_budget=%.2fGB slots=%s "
            "layers=%s of %s",
            self.attn_tp_rank,
            budget / (1024**3),
            counts,
            layers,
            [len(tensors) for tensors, _ in engines],
        )
        return list(zip(counts, layers))

    def _staging_cost(self, pages: int, max_blocks: int) -> int:
        """Host pages a read of ``pages`` pages takes from its engine's pool.

        Per-transfer staging seats exactly the read's pages; fixed slots seat
        every read in a whole slot of ``max_blocks`` pages.
        """
        return pages if self._dynamic_host_staging else max_blocks

    def _max_request_blocks(self) -> int:
        override = tpu_envs.SGLANG_RAIDEN_MAX_BLOCKS.get()
        if override > 0:
            return override
        max_len = (
            self.server_args.context_length
            or tpu_envs.SGLANG_RAIDEN_MAX_MODEL_LEN.get()
        )
        return max(1, math.ceil(max_len / self.kv_args.page_size))

    def _swa_max_request_blocks(self) -> int:
        override = tpu_envs.SGLANG_RAIDEN_SWA_MAX_BLOCKS.get()
        if override > 0:
            return override
        window_size = self.kv_args.sliding_window_size
        if window_size is None or window_size <= 0:
            raise RuntimeError(
                "Raiden SWA KV caches require a positive sliding-window size"
            )
        # SWA transfer payloads round their window start down to a page boundary.
        max_tokens = window_size + self.kv_args.page_size - 1
        return max(1, math.ceil(max_tokens / self.kv_args.page_size))

    def _slot_ceiling(self) -> int:
        """Slots the pool is sized for, at most.

        A read holds its pages from the moment it is issued until its H2D
        lands, and a request keeps one read in flight. The decode admits a
        request into the transfer queue before it joins the running batch, so
        the reach is the batch plus the extra in-transfer slots reserved
        alongside it; a larger pool could never be claimed.
        """
        batch = int(get_schedule().max_running_requests or 64)
        in_transfer = int(get_disagg().disaggregation_decode_extra_slots or 0)
        return max(1, batch + in_transfer)

    def _num_slots(
        self,
        kv_caches: List[Any],
        max_blocks: int,
        engines: int = 1,
        *,
        reserved_bytes: int = 0,
        paired_slot_bytes: int = 0,
    ) -> int:
        """Slots this engine can afford within the host staging budget.

        The per-node budget is split across the ranks resident on this host
        and across the engines this rank builds, less ``reserved_bytes``
        another engine of this rank already took, then divided by what one
        slot costs, plus ``paired_slot_bytes`` when each slot comes with one
        of another engine. Deriving the count keeps a large context length
        from turning into a host allocation that fails at startup -- it
        shrinks the pool instead, down to one slot even when that slot is over
        the budget.
        """
        budget = self._rank_budget_bytes() / max(1, engines) - reserved_bytes
        slot_bytes = slot_host_bytes(kv_caches, max_blocks) + paired_slot_bytes
        slots = slots_within_budget(budget, slot_bytes, self._slot_ceiling())
        logger.info(
            "RaidenKVManager rank%d slot budget | max_blocks=%d slot=%.1fMB "
            "rank_budget=%.1fGB slots=%d",
            self.attn_tp_rank,
            max_blocks,
            slot_bytes / (1024**2),
            budget / (1024**3),
            slots,
        )
        return slots

    def _rank_budget_bytes(self) -> float:
        """This rank's share of the per-node host staging budget."""
        local_ranks = ranks_per_node(
            self.attn_tp_size,
            self.attn_dp_size,
            self.system_dp_size,
            self.server_args.nnodes,
            self.attn_cp_size,
            self.pp_size,
        )
        budget_gb = tpu_envs.SGLANG_RAIDEN_HOST_POOL_GB.get()
        return budget_gb * 1024**3 / local_ranks

    def _ensure_engine(self) -> Any:
        if self._engine is None:
            with self._engine_lock:
                self._build_engine()
        if self._engine is None:
            raise RuntimeError(
                "Raiden engine not initialized: set_kv_caches() must be called "
                "with the KV pool tensors before any transfer."
            )
        return self._engine

    @staticmethod
    def _norm_req_id(rid: str) -> str:
        # Resharded (push) transfers surface as "resharded_transfer_<room>" from
        # poll_stats; strip the prefix so completion maps back to str(room).
        prefix = "resharded_transfer_"
        return rid[len(prefix) :] if rid.startswith(prefix) else rid

    @staticmethod
    def _swa_req_id(room: int) -> str:
        return f"swa:{room}"

    @staticmethod
    def _state_req_id(room: int) -> str:
        return f"state:{room}"

    @staticmethod
    def _draft_req_id(room: int) -> str:
        return f"draft:{room}"

    @staticmethod
    def _quest_req_id(room: int) -> str:
        return f"quest:{room}"

    @classmethod
    def _room_of(cls, rid: str) -> Optional[int]:
        """The room of a whole ("<room>"), sliding-window ("swa:<room>"), GDN
        state ("state:<room>"), draft ("draft:<room>"), quest ("quest:<room>")
        or chunk ("<room>#<k>") transfer id, resharded or not; None for any other id."""
        room = (
            cls._norm_req_id(rid)
            .removeprefix("swa:")
            .removeprefix("state:")
            .removeprefix("draft:")
            .removeprefix("quest:")
        )
        room = room.partition("#")[0]
        return int(room) if room.isdecimal() else None

    def _is_room_transfer(self, key: str, room: int) -> bool:
        """Whether key is a whole, sliding-window, state, draft, quest or chunk id of room."""
        return key in (
            str(room),
            self._swa_req_id(room),
            self._state_req_id(room),
            self._draft_req_id(room),
            self._quest_req_id(room),
        ) or key.startswith(f"{room}#")

    def _side_reads_done(self, room: int, done: Set[str]) -> bool:
        """Whether the room's sliding-window, state, draft and quest reads, where their
        engines exist, are in done."""
        return (
            (self._swa_engine is None or self._swa_req_id(room) in done)
            and (self._state_engine is None or self._state_req_id(room) in done)
            and (self._draft_engine is None or self._draft_req_id(room) in done)
            and (self._quest_engine is None or self._quest_req_id(room) in done)
        )

    @staticmethod
    def _tail_after(blocks: List[int], announced: int) -> Tuple[int, List[int]]:
        """Pages the closing message of a chunked transfer still has to move.

        The last chunk's pages carry no announcement of their own; they travel
        with the closing message under the room's own id. That transfer is also
        what tells the prefill the request is done, so when the last step added
        no pages the final page is moved again rather than leaving the sender
        waiting on an id nobody quotes.
        """
        start, tail = announced, blocks[announced:]
        if not tail and blocks:
            start, tail = len(blocks) - 1, blocks[-1:]
        return start, tail

    @contextlib.contextmanager
    def batched_poll(self):
        """Drain engines once across a batch (possibly nested) of poll() calls."""
        prev = getattr(self, "_in_batched_poll", False)
        if not prev:
            self._drain_engine()
            self._in_batched_poll = True
        try:
            yield
        finally:
            self._in_batched_poll = prev

    def _drain_engine(self) -> None:
        """Take the engines' settled transfers into the room tables.

        The scheduler's poll and the listener's stall sweep both drain here;
        the lock keeps two callers from interleaving one engine's poll with
        the bookkeeping of another. Host reads of the DRAM offload channel
        drain only here, on the scheduler: HiCache's wrapper owns their
        native reports, and the listener sweep must not poll it.
        """
        if self.dram_offload_channel is not None:
            self.dram_offload_channel.drain_host_reads()
        self._last_scheduler_drain = time.monotonic()
        with self._drain_lock:
            self._drain_engine_serialized()

    def _try_drain_engine(self) -> bool:
        """Drain settled transfers unless another caller is already draining.

        Used by the decode listener sweep so a scheduler blocked inside a
        native poll or unregister cannot stall listener message dispatch.
        """
        if not self._drain_lock.acquire(blocking=False):
            return False
        try:
            self._drain_engine_serialized()
        finally:
            self._drain_lock.release()
        return True

    def _drain_engine_serialized(self) -> None:
        if self._pipeline is not None:
            sent, received, failed = self._pipeline.poll()
            with self._state_lock:
                self._completed_send.update(sent)
                self._completed_recv.update(received)
                self._native_failed.update(failed)
                self._failed.update(failed)
            self._log_settled_transfers(sent=sent, received=received)
            return
        engines = (
            ("full", self._engine),
            ("swa", self._swa_engine),
            ("state", self._state_engine),
            ("draft", self._draft_engine),
            ("quest", self._quest_engine),
        )
        if all(engine is None for _, engine in engines):
            return
        for name, engine in engines:
            if engine is None:
                continue
            status = self._poll_engine_status(name=name, engine=engine)
            if status is None:
                continue
            done_send, done_recv, failed = status
            if done_send or done_recv or failed:
                with self._state_lock:
                    for t in done_send:
                        rid = self._norm_req_id(t.req_id)
                        if "#" in rid:
                            self._saw_chunk_keys = True
                        self._completed_send.add(rid)
                        if t.completed_ns is not None:
                            self._send_done_at[rid] = t.completed_ns / 1e9
                    for t in done_recv:
                        rid = self._norm_req_id(t.req_id)
                        if "#" in rid:
                            self._saw_chunk_keys = True
                        self._completed_recv.add(rid)
                    norm_failed = set()
                    for t in failed:
                        rid = self._norm_req_id(t.req_id)
                        if "#" in rid:
                            self._saw_chunk_keys = True
                        norm_failed.add(rid)
                    superseded = self._superseded_sender_reads
                    real_failed = norm_failed - superseded
                    superseded -= norm_failed
                    self._native_failed.update(real_failed)
                    self._failed.update(real_failed)
                    failures, later_failures = self._record_native_failures_locked(
                        t for t in failed if self._norm_req_id(t.req_id) in real_failed
                    )
                    self._release_pull_slots_locked()
                    self._settle_sender_reads_locked()
                    settled_plans = self._settled_cleared_plans_locked()
                for uuid in settled_plans:
                    self._unregister_plan(uuid)
                self._log_settled_transfers(
                    sent=[self._norm_req_id(t.req_id) for t in done_send],
                    received=[self._norm_req_id(t.req_id) for t in done_recv],
                )
                for failure in failures:
                    logger.error(
                        "RaidenKVManager rank%d %s", self.attn_tp_rank, failure
                    )
                for failure in later_failures:
                    logger.debug(
                        "RaidenKVManager rank%d %s", self.attn_tp_rank, failure
                    )
        if self._stale_plans:
            with self._state_lock:
                settled_stale = [e for e in self._stale_plans if e[2].is_ready()]
                for entry in settled_stale:
                    self._stale_plans.remove(entry)
            for uuid, _room, _fut in settled_stale:
                self._unregister_plan(uuid)

    def _record_native_failures_locked(
        self, failed: Iterable[SettledTransfer]
    ) -> Tuple[List[str], List[str]]:
        """Describe each transfer raiden failed, and record each room's
        earliest description as its failure reason, unless the room was
        cleared: a later request reusing the room id would adopt the record.
        Returns the rooms' earliest descriptions, then their later ones."""
        side = "send" if self._prefill is not None else "receive"
        earliest: Dict[int | str, str] = {}
        later = []
        # A room's later failures may only be symptoms of its first one.
        ordered = sorted(
            failed, key=lambda t: (t.completed_ns is None, t.completed_ns or 0)
        )
        for transfer in ordered:
            failure = _describe_failure(side=side, transfer=transfer)
            room = self._room_of(transfer.req_id)
            key = transfer.req_id if room is None else room
            if key in earliest:
                later.append(failure)
                continue
            earliest[key] = failure
            with self._status_lock:
                live = room is not None and room in self.request_status
            if live:
                with self.failure_lock:
                    self.failure_records.setdefault(room, failure)
        return list(earliest.values()), later

    def _log_settled_transfers(
        self, *, sent: Iterable[str], received: Iterable[str]
    ) -> None:
        # Per-transfer, per-rank lines are DEBUG: at INFO they dominate server
        # logs (several lines per request on every rank). Failures stay ERROR.
        for rid in sent:
            logger.debug(
                "RaidenKVManager rank%d prefill read served | req_id=%s",
                self.attn_tp_rank,
                rid,
            )
        for rid in received:
            logger.debug(
                "RaidenKVManager rank%d decode pull done | req_id=%s",
                self.attn_tp_rank,
                rid,
            )

    def _poll_engine_status(
        self, *, name: str, engine: Any
    ) -> Tuple[List[Any], List[Any], List[Any]] | None:
        """One engine's sent, received and failed transfers, or None if the
        poll raised.

        Runs inside ``_drain_engine_serialized`` on both the scheduler's poll
        and the decode listener's stall sweep. In the scheduler's poll, an
        escaping exception takes down every request on this worker. Raiden
        raises from ``poll_stats_with_details`` only before it takes any
        completion, so a failed poll loses nothing and the next one reports
        it. Raiden's transfer deadlines are reported through it too: once
        polls have failed for longer than one deadline no transfer can settle,
        and that raises ``RuntimeError`` (fatal on the scheduler's poll;
        logged and retried on the listener sweep until the scheduler polls).
        """
        try:
            stats = engine.poll_stats_with_details()
        except Exception as e:
            now = self._monotonic()
            since = self._engine_poll_failing_since.setdefault(name, now)
            if now - since > self._timeout_s:
                raise RuntimeError(
                    f"Raiden {name} engine poll_stats has raised on every poll "
                    f"for {now - since:.0f}s, past the {self._timeout_s:.0f}s "
                    "transfer deadline; no transfer can settle"
                ) from e
            if since == now:
                logger.error(
                    "RaidenKVManager rank%d %s engine poll_stats raised, "
                    "retrying on later polls: %s",
                    self.attn_tp_rank,
                    name,
                    e,
                )
            return None
        if self._engine_poll_failing_since.pop(name, None) is not None:
            logger.info(
                "RaidenKVManager rank%d %s engine poll_stats recovered",
                self.attn_tp_rank,
                name,
            )
        return stats.sent, stats.received, stats.failed

    def send_done_time(self, room: int) -> Optional[float]:
        """Raiden's finish time for the room's send, or None if not reported."""
        rids = [str(room)]
        if self._swa_engine is not None:
            rids.append(self._swa_req_id(room))
        if self._state_engine is not None:
            rids.append(self._state_req_id(room))
        if self._draft_engine is not None:
            rids.append(self._draft_req_id(room))
        if self._quest_engine is not None:
            rids.append(self._quest_req_id(room))
        times = [self._send_done_at.get(rid) for rid in rids]
        return None if None in times else max(times)

    def _unregister_plan(self, uuid: int) -> None:
        """Drops a receiver plan whose push has settled.

        Raiden drops a timed-out plan itself, so one it no longer knows has
        already been dropped -- which is also why this can sweep both engines
        unconditionally: a hybrid room registers the same uuid on each, and on
        an engine that never held it the drop is the same no-op as for a plan
        raiden already reaped.
        """
        for engine in (self._engine, self._swa_engine, self._quest_engine):
            if engine is None:
                continue
            try:
                engine.unregister_active_plan(uuid)
            except RuntimeError as e:
                if "not registered" not in str(e):
                    raise

    def _reap_stale_plan(self, uuid: int, room: int, fut) -> None:
        """Waits out a parked plan's copy, then drops the plan.

        The request that parked it is already failed and may be the last one
        served, so reclaiming cannot ride on another request's poll.
        """
        while True:
            with self._state_lock:
                if (uuid, room, fut) not in self._stale_plans:
                    return  # a completion sweep already reclaimed it
                if fut.is_ready():
                    self._stale_plans.remove((uuid, room, fut))
                    break
            time.sleep(0.05)
        self._unregister_plan(uuid)

    def check_status(self, bootstrap_room: int) -> KVPoll:
        with self._status_lock:
            return super().check_status(bootstrap_room)

    def update_status(self, bootstrap_room: int, status: KVPoll) -> None:
        """Make CommonKVManager's sticky terminal transition atomic for Raiden."""
        with self._status_lock:
            return super().update_status(bootstrap_room, status)

    def clear_status(self, bootstrap_room: int) -> None:
        """Serialize room cleanup with every Raiden status transition."""
        with self._status_lock:
            return super().clear_status(bootstrap_room)

    def _mark_aborted_locked(self, room: int) -> None:
        now = time.time()
        self._aborted[room] = now
        horizon = 4 * max(getattr(self, "waiting_timeout", 300.0) or 300.0, 150.0)
        for r, at in list(self._aborted.items()):
            if now - at > horizon:
                del self._aborted[r]

    def is_aborted(self, room: int) -> bool:
        with self._state_lock:
            return room in self._aborted

    def _fail_room_locked(
        self, room: int, reason: str, *, preserve_reason: bool = False
    ) -> None:
        """Publish a room failure while holding ``_state_lock``.

        ``clear_room`` takes the same lock while removing both the transfer
        marker and its diagnostic. Keeping the failure record write inside
        this transaction means a poll can never observe ``_failed`` before
        its reason exists, and a late writer cannot recreate a record after
        clear.
        """
        if preserve_reason:
            with self.failure_lock:
                self.failure_records.setdefault(room, reason)
        else:
            self.record_failure(room, reason)
        self._failed.add(str(room))

    def _fail_room_unless_failed_locked(self, room: int, reason: str) -> None:
        """Fail ``room`` for a local abort or a peer rank's failure, keeping
        the reason of any failure that came first. A failed pipeline transfer
        has no recorded reason, and the prefill drops the room's ``_failed``
        ids right after this call, so such a room gets the reason
        ``failure_exception`` would fall back to."""
        if self._is_failed_locked(room):
            reason = (
                "Raiden send failed"
                if self._prefill is not None
                else "Raiden receive failed"
            )
        self._fail_room_locked(room, reason, preserve_reason=True)

    def _handle_node_failure(self, failed_bootstrap_addr: str) -> None:
        """Fail the rooms of a prefill the heartbeat declared down and close
        this rank's sockets to it, so later sends open fresh ones instead of
        queueing on a dead peer."""
        with self.connection_lock:
            stale = set()
            for key, infos in self.connection_pool.items():
                if not key.startswith(failed_bootstrap_addr):
                    continue
                for info in infos:
                    ip, port = info.get("rank_ip"), info.get("rank_port")
                    if ip and port:
                        stale.add(NetworkAddress(ip, int(port)).to_tcp())
        # Native admission and progress publication use _state_lock. Publish
        # the heartbeat failure under that same lock so update_status cannot
        # observe the old state, lose a race to Failed, and then revive the
        # room with a later Transferring write.
        with self._state_lock:
            super()._handle_node_failure(failed_bootstrap_addr)
        for endpoint in stale:
            self._disconnect_endpoint(endpoint)

    def _on_heartbeat_success(self, bootstrap_addr: str) -> None:
        """Drop settled rooms from the room tracker, which otherwise keeps
        one entry per request served by ``bootstrap_addr`` for the process
        lifetime and is only consumed when that prefill dies."""
        tracked = self.addr_to_rooms_tracker[bootstrap_addr].copy()
        for room in tracked:
            if room not in self.request_status:
                self.addr_to_rooms_tracker[bootstrap_addr].discard(room)

    def _send_multipart_locked(
        self, endpoint: str, parts: List[bytes], is_ipv6: bool = False
    ):
        """Sends on the endpoint's cached socket, re-fetching a socket that
        was disconnected between the lookup and the send.

        A peer declared dead has its socket closed and dropped from the
        cache; a sender that looked its socket up just before that would
        otherwise send on the closed object. Under the send lock the socket
        is only used while it is still the cached one.

        A bracketed endpoint (see ``_tcp_endpoint``) is an IPv6 peer, and the
        socket has to opt into IPv6: libzmq accepts a connect to an IPv6
        literal on an IPv4-only socket, then fails the resolve in its I/O
        thread and, with reconnects disabled, never retries -- the PUSH
        socket queues every message and delivers none, so the rendezvous
        stalls silently until the disaggregation timeouts fire.
        """
        is_ipv6 = is_ipv6 or endpoint.startswith("tcp://[")
        while True:
            sock = self._connect(endpoint, is_ipv6=is_ipv6)
            with self._socket_send_locks[endpoint]:
                with self._socket_lock:
                    if self._socket_cache.get(endpoint) is not sock:
                        continue
                sock.send_multipart(parts)
                return

    def _disconnect_endpoint(self, endpoint: str) -> None:
        """Close and forget the cached PUSH socket for ``endpoint``; the next
        send to it connects anew. Takes the endpoint's send lock so a send in
        progress finishes first."""
        with self._socket_lock:
            sock = self._socket_cache.pop(endpoint, None)
            monitor = self._monitor_cache.pop(endpoint, None)
            send_lock = self._socket_send_locks.get(endpoint)
        if sock is None and monitor is None:
            return
        with send_lock if send_lock is not None else contextlib.nullcontext():
            if sock is not None:
                # libzmq's I/O thread reports a peer drop with a blocking send
                # to the monitor. Once the monitor is closed that send never
                # returns, and no socket of this context delivers again, so
                # the socket stops reporting before either end is closed.
                sock.disable_monitor()
                sock.close(linger=0)
            if monitor is not None:
                monitor.close()

    def register_to_bootstrap(self):
        # Topology/handshake registration is backend-agnostic; raiden adds no
        # new bootstrap fields (its endpoint rides in the per-request reply).
        super().register_to_bootstrap()

    # ----- rendezvous (ZMQ over the existing per-rank PULL socket) -----------

    def _read_listener_sweep_interval(self) -> float:
        """SGLANG_RAIDEN_LISTENER_SWEEP_INTERVAL_S, checked against the chunk
        transfer deadline: a sweep that comes later than the deadline cannot
        save a read the stalled scheduler is holding."""
        interval = tpu_envs.SGLANG_RAIDEN_LISTENER_SWEEP_INTERVAL_S.get()
        if not (math.isfinite(interval) and 0 < interval < self._timeout_s):
            raise ValueError(
                f"{tpu_envs.SGLANG_RAIDEN_LISTENER_SWEEP_INTERVAL_S.name} must be "
                f"> 0 and below {tpu_envs.SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S.name}"
                f" ({self._timeout_s:g} s), got {interval!r}"
            )
        return interval

    def _has_waiting_chunk_pulls(self) -> bool:
        """Whether queued chunk announcements are blocked behind an active pull."""
        decode = self._decode
        pulling = self._pulling
        return (
            self.chunked_transfer
            and decode is not None
            and pulling is not None
            and bool(decode.chunk_queue)
            and bool(len(pulling))
        )

    def _listen(self) -> None:
        # chunked_transfer and _pipeline are only known after set_kv_caches,
        # which runs after this thread starts; _sweep_pulls checks them per sweep.
        sweeps = self._decode is not None and self._listener_start_read
        stop = self._stop_listener
        next_sweep = time.monotonic() + self._listener_sweep_interval_s
        while stop is None or not stop.is_set():
            if sweeps and self._has_waiting_chunk_pulls():
                active_limit = time.monotonic() + min(
                    self._listener_sweep_interval_s, 0.002
                )
                if next_sweep > active_limit:
                    next_sweep = active_limit
            try:
                ready = not sweeps or self.server_socket.poll(
                    max(0, int((next_sweep - time.monotonic()) * 1000))
                )
                if stop is not None and stop.is_set():
                    break
                msg = self.server_socket.recv_multipart() if ready else None
            except Exception as e:
                logger.error("RaidenKVManager listener error: %s", e)
                continue
            if msg is not None:
                try:
                    self._dispatch(msg)
                except Exception as e:
                    logger.error("RaidenKVManager message handling error: %s", e)
            if sweeps and time.monotonic() >= next_sweep:
                now = time.monotonic()
                interval = self._listener_sweep_interval_s
                waiting_chunks = self._has_waiting_chunk_pulls()
                effective_interval = (
                    min(interval, 0.002) if waiting_chunks else interval
                )
                next_sweep = now + effective_interval
                if (
                    not waiting_chunks
                    and now - self._last_scheduler_drain < effective_interval
                ):
                    continue
                try:
                    self._sweep_pulls()
                except Exception as e:
                    logger.error("RaidenKVManager pull sweep error: %s", e)

    def _dispatch(self, msg: List[bytes]) -> None:
        """Route one multipart message from the per-rank PULL socket by its tag."""
        if not msg:
            logger.error("RaidenKVManager received an empty message")
            return
        tag_frame = msg[0]
        if not isinstance(tag_frame, (bytes, bytearray, memoryview)):
            logger.error(
                "RaidenKVManager received a non-bytes message tag: %r", tag_frame
            )
            return
        tag = bytes(tag_frame)
        if not tag:
            logger.error("RaidenKVManager received an empty message tag")
            return
        # CommonKVReceiver still emits ABORT as a positional message.
        if tag == MessageTag.ABORT:
            self._on_abort(msg)
            return
        if tag in (
            MessageTag.PIPELINE_REQ,
            MessageTag.PIPELINE_READY,
            MessageTag.PIPELINE_RELEASE,
        ):
            self._on_pipeline_message(msg)
            return
        handler = self._message_handlers.get(tag)
        if handler is None:
            logger.error("RaidenKVManager unknown message tag: %s", tag)
            return
        handler(msg)

    def _on_pipeline_message(self, msg: List[bytes]) -> None:
        """Hand a frame to the pipeline transfer, or hold it until the pools
        register; a frame the pipeline rejects fails its room."""
        room = int(msg[1])
        try:
            if not self._pipeline_enabled:
                raise ValueError(
                    "Raiden pipeline transfer requires a pipeline-parallel prefill"
                )
            with self._pipeline_init_lock:
                if self._pipeline is None:
                    self._pipeline_messages.append(msg)
                    return
                pipeline = self._pipeline
            pipeline.on_message(msg)
        except Exception as error:
            with self._state_lock:
                self._mark_aborted_locked(room)
                self._fail_room_locked(room, f"Raiden pipeline transfer: {error}")
                self.update_status(room, KVPoll.Failed)
            raise

    @staticmethod
    def _require_frames(msg: List[bytes], tag: MessageTag, n: int) -> None:
        """Validate the frame count of a positional pipeline message."""
        if len(msg) != n:
            raise ValueError(
                f"malformed {tag.name} message: expected {n} frames, got {len(msg)}"
            )

    # ----- prefill side ------------------------------------------------------

    def _full_block_multiplier(self) -> int:
        return (
            int(self._full_layer_major_pool.layer_num)
            if self._full_layer_major_pool is not None
            else 1
        )

    def _swa_block_multiplier(self) -> int:
        return (
            int(self._swa_layer_major_pool.layer_num)
            if self._swa_layer_major_pool is not None
            else 1
        )

    def _full_blocks_from_kv_indices(self, kv_indices) -> List[int]:
        pages = (
            kv_indices.tolist()
            if hasattr(kv_indices, "tolist")
            else [int(x) for x in kv_indices]
        )
        if self._full_layer_major_pool is not None:
            return self._full_layer_major_pool.expand_layer_pages(pages)
        return pages

    def _swa_blocks_from_state_indices(
        self, state_indices: Optional[List]
    ) -> List[int]:
        if not self._swa_kv_caches and self._unified_swa_pool is None:
            return []
        try:
            index = self.kv_args.state_types.index(StateType.SWA)
        except ValueError as exc:
            raise RuntimeError(
                "Raiden has SWA KV tensors but StateType.SWA is not registered"
            ) from exc
        if (
            state_indices is None
            or index >= len(state_indices)
            or state_indices[index] is None
        ):
            raise RuntimeError("Raiden SWA transfer is missing its page indices")
        raw_pages = state_indices[index]
        pages = (
            raw_pages.tolist()
            if hasattr(raw_pages, "tolist")
            else [int(x) for x in raw_pages]
        )
        if self._unified_swa_pool is not None:
            return self._unified_swa_pool.expand_swa_pages(pages)
        if self._swa_layer_major_pool is not None:
            return self._swa_layer_major_pool.expand_layer_pages(pages)
        return pages

    def _draft_swa_blocks_from_state_indices(
        self, state_indices: Optional[List]
    ) -> List[int]:
        if not self._draft_is_swa or not self._draft_kv_caches:
            return []
        try:
            index = self.kv_args.state_types.index(StateType.SWA)
        except ValueError as exc:
            raise RuntimeError(
                "Raiden has draft SWA KV tensors but StateType.SWA is not registered"
            ) from exc
        if (
            state_indices is None
            or index >= len(state_indices)
            or state_indices[index] is None
        ):
            raise RuntimeError("Raiden draft SWA transfer is missing its page indices")
        raw_pages = state_indices[index]
        pages = (
            raw_pages.tolist()
            if hasattr(raw_pages, "tolist")
            else [int(x) for x in raw_pages]
        )
        if self._draft_swa_sidecar is not None:
            return self._draft_swa_sidecar.translate_pages(
                torch.as_tensor(pages, dtype=torch.int64)
            ).tolist()
        return pages

    def _state_rows_from_state_indices(
        self, state_indices: Optional[List]
    ) -> List[int]:
        """The committed state row/pages of the request's state slot."""
        if self._state_engine is None:
            return []
        try:
            index = self.kv_args.state_types.index(self._state_type)
        except ValueError as exc:
            raise RuntimeError(
                f"Raiden has state tensors but {self._state_type} is not registered"
            ) from exc
        if (
            state_indices is None
            or index >= len(state_indices)
            or state_indices[index] is None
        ):
            raise RuntimeError("Raiden state transfer is missing its slot")
        slots = [int(x) for x in np.asarray(state_indices[index]).reshape(-1)]
        if self._state_type == StateType.MAMBA:
            if len(slots) != 1:
                raise RuntimeError(
                    f"Raiden GDN state transfer expects one mamba slot, got {slots}"
                )
            return [self._committed_state_row(slots[0])]
        expected = self._state_engine_max_blocks
        if len(slots) != expected:
            raise RuntimeError(
                f"Raiden state transfer expects {expected} pages, got {len(slots)}"
            )
        return slots

    @staticmethod
    def _monotonic() -> float:
        return time.monotonic()

    # ----- completion queries (drained by poll()) ---------------------------

    def is_send_done(self, room: int) -> bool:
        return str(room) in self._completed_send and self._side_reads_done(
            room, self._completed_send
        )

    def is_recv_done(self, room: int) -> bool:
        if self.chunked_transfer:
            with self._state_lock:
                if room not in self._decode.final_seen or self._decode.chunk_queue.get(
                    room
                ):
                    return False
                done = self._completed_recv
                reads = self._decode.chunk_reads.get(room)
                if reads and not all(rid in done for rid in reads):
                    return False
                return self._side_reads_done(room, done)
        done = self._completed_recv
        return str(room) in done and self._side_reads_done(room, done)

    def is_failed(self, room: int) -> bool:
        """Whether any transfer of the room -- whole, sliding-window, state, or
        one of its chunks -- has failed."""
        with self._state_lock:
            return self._is_failed_locked(room)

    def _is_failed_locked(self, room: int) -> bool:
        failed = self._failed
        if not failed:
            return False
        s_room = str(room)
        if (
            s_room in failed
            or self._swa_req_id(room) in failed
            or self._state_req_id(room) in failed
            or self._draft_req_id(room) in failed
            or self._quest_req_id(room) in failed
        ):
            return True
        chunk_prefix = f"{s_room}#"
        return any(key.startswith(chunk_prefix) for key in failed)

    def room_has_active_io(self, room: int) -> bool:
        """Whether raiden still holds a transfer of the room: an unsettled
        read, or a receive plan a push can still land in.

        While it does, the room's pages must not be handed back -- the
        transfer would write them under their next owner. Raiden's own
        transfer deadline bounds how long this can stay true.
        """
        if self._pipeline is not None:
            return self._pipeline.active(room)
        with self._state_lock:
            if (
                self.dram_offload_channel is not None
                and self.dram_offload_channel.host_read_pending_locked(room)
            ):
                return True
            if self._pulling is not None:
                for key in self._pulling.rooms():
                    if self._is_room_transfer(
                        key, room
                    ) and not self._pull_settled_locked(key):
                        return True
            for req_id in (getattr(self, "_reshard_plans", None) or {}).get(room, {}):
                if (
                    req_id not in self._completed_recv
                    and req_id not in self._native_failed
                ):
                    return True
        return False

    def clear_room(self, room: int) -> None:
        """Forget the room's transfer state.

        An abort tombstone survives the room: frames for it can still arrive
        and must stay rejected. Tombstones age out on their own.
        """
        if self._pipeline is not None:
            self._pipeline.clear(room)
        self._drop_room_state(room, clear_failure_record=True)

    def _drop_room_state(
        self, room: int, *, clear_failure_record: bool = False
    ) -> None:
        room_str = str(room)
        base_keys = (
            room_str,
            self._swa_req_id(room),
            self._state_req_id(room),
            self._draft_req_id(room),
            self._quest_req_id(room),
        )
        chunk_prefix = f"{room_str}#"

        def _matches_room(key: str) -> bool:
            return key in base_keys or key.startswith(chunk_prefix)

        with self._state_lock:
            prefill = self._prefill
            decode = self._decode
            req_to_decode_prefix_len = getattr(self, "req_to_decode_prefix_len", None)
            if req_to_decode_prefix_len is not None:
                req_to_decode_prefix_len.pop(room, None)
            if prefill is not None:
                prefill.reshard_replied_at.pop(room, None)
            reshard_plans = getattr(self, "_reshard_plans", None)
            send_reads = getattr(self, "_send_reads", ())
            decode_chunks = decode.chunk_reads.get(room) if decode is not None else None
            may_have_chunks = (
                getattr(self, "_saw_chunk_keys", False)
                or self.dram_offload_channel is not None
                or (
                    prefill is not None
                    and (room in prefill.chunk_seq or room in prefill.reshard_chunks)
                )
                or (
                    decode is not None
                    and (
                        (
                            decode_chunks is not None
                            and (
                                not isinstance(decode_chunks, (list, tuple, set, frozenset))
                                or any("#" in r for r in decode_chunks)
                            )
                        )
                        or room in decode.reshard_chunk_sources
                    )
                )
                or room in send_reads
                or bool(reshard_plans)
            )
            # A read raiden still holds keeps its admission, and a push it is
            # still delivering keeps its receiver plan, each with the
            # completion that will settle it, until the engine reports it.
            held: Set[str] = set()
            if self.dram_offload_channel is not None:
                held.update(
                    k
                    for k in self.dram_offload_channel.pending_host_reads_locked()
                    if _matches_room(k)
                )
            pulling = self._pulling
            if pulling is not None:
                if len(pulling):
                    pull_candidates = (
                        pulling.rooms()
                        if may_have_chunks
                        else [k for k in base_keys if k in pulling]
                    )
                    for key in pull_candidates:
                        if may_have_chunks and not _matches_room(key):
                            continue
                        if self._pull_settled_locked(key):
                            pulling.release(key)
                            continue
                        self._pulling_cleared.add(key)
                        held.add(key)
                        held.update(self._paired_reads(key))
                # A read of the room still waiting for staging will not ask
                # again; it must not hold the line for the other rooms.
                waiting = pulling.waiting
                if waiting is not None and (
                    waiting in base_keys
                    or (may_have_chunks and waiting.startswith(chunk_prefix))
                ):
                    pulling.forget(waiting)
            settled_plans = []
            plans = reshard_plans.pop(room, {}) if reshard_plans is not None else {}
            for req_id, uuid in plans.items():
                if req_id in self._completed_recv or req_id in self._native_failed:
                    settled_plans.append(uuid)
                    continue
                self._cleared_plans[req_id] = uuid
                held.add(req_id)
            if self._completed_send:
                for k in base_keys:
                    self._completed_send.discard(k)
                if may_have_chunks and self._completed_send:
                    self._completed_send.difference_update(
                        [k for k in self._completed_send if k.startswith(chunk_prefix)]
                    )
            if self._send_done_at:
                for k in base_keys:
                    self._send_done_at.pop(k, None)
                if may_have_chunks and self._send_done_at:
                    for key in [
                        k for k in self._send_done_at if k.startswith(chunk_prefix)
                    ]:
                        del self._send_done_at[key]
            for ids in (self._completed_recv, self._failed, self._native_failed):
                if not ids:
                    continue
                if held:
                    for k in base_keys:
                        if k not in held:
                            ids.discard(k)
                else:
                    for k in base_keys:
                        ids.discard(k)
                if may_have_chunks and ids:
                    ids.difference_update(
                        [
                            k
                            for k in ids
                            if k.startswith(chunk_prefix) and k not in held
                        ]
                    )
            announced = decode.announced_at if decode is not None else None
            if announced:
                for k in base_keys:
                    announced.pop(k, None)
                if announced:
                    stale_announced = [
                        k for k in announced if k.startswith(chunk_prefix)
                    ]
                    for key in stale_announced:
                        del announced[key]
            if self._prefill is not None:
                for table in (
                    self._prefill.held_chunks,
                    self._prefill.send_total,
                    self._prefill.decode_pages,
                    self._prefill.decode_swa_pages,
                    self._prefill.chunk_seq,
                    self._prefill.reshard_chunks,
                    self._prefill.pending_offer,
                    self._prefill.reshard_ready_pages,
                    self._prefill.reshard_chunk_acked,
                    self._prefill.send_blocks,
                    self._prefill.send_block_set,
                    self._prefill.send_swa_blocks,
                    self._prefill.send_draft_swa_blocks,
                    self._prefill.send_state_rows,
                    self._prefill.send_state_meta,
                    self._prefill.send_aux,
                    self._prefill.decode_addr,
                    self._prefill.reshard_req,
                ):
                    table.pop(room, None)
                for table in (
                    self._prefill.replied,
                    self._prefill.reshard_final_pushed,
                    self._prefill.reshard_finalized,
                    self._prefill.reshard_replied,
                    self._prefill.reshard_ready,
                    self._prefill.reshard_pushed,
                ):
                    table.discard(room)
            if self._decode is not None:
                for table in (
                    self._decode.chunk_queue,
                    self._decode.remote_total,
                    self._decode.announced_spans,
                    self._decode.last_announced_at,
                    self._decode.chunk_reads,
                    self._decode.reshard_covered,
                    self._decode.reshard_chunk_registering,
                    self._decode.reshard_chunk_sources,
                    self._decode.local_blocks,
                    self._decode.local_swa_blocks,
                    self._decode.local_draft_swa_blocks,
                    self._decode.local_state_rows,
                    self._decode.decode_aux_index,
                    self._decode.remote_blocks,
                    self._decode.remote_swa_blocks,
                    self._decode.remote_draft_swa_blocks,
                    self._decode.remote_state_rows,
                    self._decode.remote_endpoint,
                    self._decode.remote_swa_endpoint,
                    self._decode.remote_draft_endpoint,
                    self._decode.remote_state_endpoint,
                    self._decode.remote_quest_endpoint,
                    self._decode.page_tags,
                    self._decode.reshard_meta,
                    self._decode.reshard_sources,
                    self._decode.reshard_swa_sources,
                ):
                    table.pop(room, None)
                for table in (
                    self._decode.final_seen,
                    self._decode.reshard_registered,
                ):
                    table.discard(room)
            if self.dram_offload_channel is not None:
                self.dram_offload_channel.forget_room_locked(room)
            if clear_failure_record:
                # Failure publication takes _state_lock before failure_lock as
                # well, so clear and publication have one total order.
                with self.failure_lock:
                    self.failure_records.pop(room, None)
        for uuid in settled_plans:
            self._unregister_plan(uuid)


class RaidenKVBootstrapServer(CommonKVBootstrapServer):
    pass
