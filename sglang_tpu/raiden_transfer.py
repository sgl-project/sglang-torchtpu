"""Raiden-backed TPU<->host KV transfer substrate for HiCache.

torch_tpu has no real streams and no pinned host memory, so the CUDA HiCache
transfer path can't be ported. This module drives tpu-sync's
``KVCacheManager``: ``D2h`` / ``H2d`` do direct PJRT raw-buffer DMA between the
fused device KV buffer and raiden's DMA-pinned host pool, returning a pollable
``RaidenFuture``. A raiden "block" is one page of the fused buffer, and a single
``D2h`` / ``H2d`` call covers all registered layers; raiden issues the copies
on its own background thread, so the call returns before anything is submitted.
Completion is poll-only (``is_ready()``; never ``Await()``, which can deadlock
the running model), and a DMA that completes with an error raises at the poll.
"""

from __future__ import annotations

import logging
import os
import time
from typing import TYPE_CHECKING, Any, List, Literal

from sglang.srt.distributed.parallel_state import get_tensor_model_parallel_rank
from sglang.srt.utils.network import get_free_port
from sglang_tpu.disaggregation.raiden.common import PORTS_PER_RANK
from sglang_tpu.envs import envs
from sglang_tpu.tpu_dma_hicache import NOOP_EVENT, page_major_tensors

if TYPE_CHECKING:
    from sglang_tpu.kv_pool import TpuFusedMHATokenToKVPool

logger = logging.getLogger(__name__)

HostTransferStatus = Literal["sent", "received", "failed"]


def _transfer_parallelism() -> int:
    """Streams per native host-to-host transfer; uses DRAM offload override when
    set so background host transfers can be throttled below live KV transfers."""
    raw = envs.SGLANG_TPU_DRAM_OFFLOAD_TRANSFER_PARALLELISM.get()
    if raw is not None and raw >= 1:
        return raw
    return envs.SGLANG_TPU_RAIDEN_TRANSFER_PARALLELISM.get()


class RaidenFutureEvent:
    """Adapts a raiden ``RaidenFuture`` to the CUDA-event surface HiCache's
    ack queues use (``query`` / ``synchronize`` / ``record`` / ``wait``).

    Only ``query`` and ``synchronize`` carry meaning here; ``record`` / ``wait``
    are no-ops so the object can stand in for a ``device_module.Event`` in
    ``HiCacheAck`` without touching the hardware-agnostic drain logic in
    ``HiRadixCache.writing_check`` / ``loading_check``.
    """

    # Poll interval for the blocking flush path.
    _POLL_INTERVAL_S = 0.0005

    def __init__(self, future):
        self._future = future
        # A poll past this raises like a blocking wait: the copy's pages can be
        # neither reused nor released while it may still land.
        self._poll_deadline = (
            time.monotonic() + envs.SGLANG_TPU_RAIDEN_DMA_TIMEOUT_S.get()
        )

    def _raise_if_failed(self) -> None:
        """Surface a ready DMA's error; ``ok()`` is a non-blocking probe."""
        if not self._future.ok():
            raise RuntimeError(f"raiden DMA failed: {self._future.error_message()}")

    def query(self) -> bool:
        """Non-blocking completion poll. ``True`` once the DMA has landed."""
        if self._future is None:
            return True
        if not self._future.is_ready():
            if time.monotonic() > self._poll_deadline:
                raise TimeoutError(
                    "raiden DMA still pending "
                    f"{envs.SGLANG_TPU_RAIDEN_DMA_TIMEOUT_S.get()}s after issue"
                )
            return False
        self._raise_if_failed()
        return True

    def synchronize(self) -> None:
        """Block until complete by POLLING ``is_ready`` — never ``Await``.

        ``RaidenFuture.Await`` (``PJRT_Event_Await`` / ``xla::Future``
        ``BlockUntilReady``) can deadlock against the live model, so the flush
        primitive polls ``is_ready`` instead of awaiting. A DMA that never lands
        raises ``TimeoutError`` past the deadline rather than spinning forever.
        """
        if self._future is None:
            return
        timeout_s = envs.SGLANG_TPU_RAIDEN_DMA_TIMEOUT_S.get()
        deadline = time.monotonic() + timeout_s
        while not self._future.is_ready():
            if time.monotonic() > deadline:
                raise TimeoutError(f"raiden DMA did not complete within {timeout_s}s")
            time.sleep(self._POLL_INTERVAL_S)
        self._raise_if_failed()

    def record(self, *args, **kwargs) -> None:  # noqa: D401 - event-API no-op
        return None

    def wait(self, *args, **kwargs) -> None:  # noqa: D401 - event-API no-op
        return None


# Above every rank's Raiden KV port block on the node (PORTS_PER_RANK ports
# per worker, well under 64 workers).
HOST_POOL_CONTROL_PORT_OFFSET = PORTS_PER_RANK * 64
# A rank's full KV pool, the sliding-window pool of a hybrid model, and an
# optional windowed draft sidecar pool (DRAFT_SWA).
HOST_POOLS_PER_RANK = 3
_host_pools_built = 0


def _host_pool_worker_rank() -> int:
    """Node-unique worker rank across pipeline stages and attention-TP ranks.

    Under PP>1, TP=1 every stage has TP rank 0; incorporating PP rank keeps
    each stage's host-pool control ports disjoint on a shared host.
    """
    tp_rank = get_tensor_model_parallel_rank()
    try:
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        pp_rank = int(parallel.pp_rank) if int(parallel.pp_size) > 1 else 0
        tp_size = int(parallel.tp_size) if pp_rank > 0 else 1
    except Exception:  # noqa: BLE001 - uninitialized runtime context in unit tests
        return tp_rank
    return pp_rank * tp_size + tp_rank


def host_control_port_candidates():
    """Ports for a host pool's control server: a deterministic one per worker
    rank and host pool above the Raiden KV ports first, then free ephemeral
    ports.

    A port found free by ``get_free_port`` is bound only later, by the native
    constructor, and the kernel can hand it to an outgoing connection in
    between: two of fifteen engine starts in one day failed that way. The
    native server does not refuse a port another manager of this process
    already serves, so two pools offered the same port both bind it and a
    peer's reads reach either manager (seen live on a hybrid model: every
    push failed, "pull already started" or "block not registered").
    """
    global _host_pools_built
    index, _host_pools_built = _host_pools_built, _host_pools_built + 1
    if index < HOST_POOLS_PER_RANK:
        rank = _host_pool_worker_rank()
        yield (
            envs.SGLANG_RAIDEN_KV_PORT.get()
            + HOST_POOL_CONTROL_PORT_OFFSET
            + rank * HOST_POOLS_PER_RANK
            + index
        )
    for _ in range(2):
        yield get_free_port()


def _sort_page_pairs(
    src_pages: List[int], dst_pages: List[int]
) -> tuple[List[int], List[int]]:
    """Sort ``(src_pages, dst_pages)`` pairs together by ascending source page ID.

    Preserves the exact elementwise mapping ``dst[i] <- src[i]`` while bringing
    any ``(s, d)`` and ``(s + 1, d + 1)`` entries next to each other so the DMA
    engine coalesces contiguous source-and-destination runs into bulk transfers.

    Args:
        src_pages: Source page IDs (in pages), one entry per transferred page.
        dst_pages: Destination page IDs (in pages), aligned with ``src_pages``.

    Returns:
        ``(sorted_src, sorted_dst)`` lists of equal length. When ``src_pages``
        is already strictly ascending, returns the original lists untouched.
    """
    n = len(src_pages)
    if n <= 1:
        return src_pages, dst_pages
    if all(src_pages[i] < src_pages[i + 1] for i in range(n - 1)):
        return src_pages, dst_pages
    pairs = sorted(zip(src_pages, dst_pages))
    return [src for src, _ in pairs], [dst for _, dst in pairs]


class RaidenKVTransfer:
    """Owns a raiden ``KVCacheManager`` over a TPU pool's page-major tensors and
    issues page-granular D2H / H2D transfers.

    The device buffers are registered with raiden by raw PJRT pointer; the
    tensor list MUST stay alive for raiden's lifetime or ``D2h``/``H2d`` will
    dereference freed buffers (segfault). We retain it on ``self``.
    """

    def __init__(
        self,
        device_pool: TpuFusedMHATokenToKVPool,
        num_host_pages: int,
        draft_pools: tuple = (),
    ) -> None:
        from tpu_sync.api.torch.kv_cache_manager import KVCacheManager

        self.device_pool = device_pool
        self.num_host_pages = num_host_pages
        # Packed MTP draft pools ride the target's page ids, after its tensors.
        tensors = [
            t for pool in (device_pool, *draft_pools) for t in page_major_tensors(pool)
        ]
        self.layer_num = len(tensors)
        self._device_tensors = [[t] for t in tensors]
        self._host_transfers: dict[str, HostTransferStatus | None] = {}
        # Registered reads the caller stopped waiting for (withdraw_read),
        # until raiden reports them settled.
        self._withdrawn: set[str] = set()
        self._host_control_port = 0
        if not tensors:
            # A pipeline stage with zero full-attention (and draft) layers has
            # no KV page tensors to DMA; keep host page bookkeeping in lockstep
            # with the other stages while treating backup/load as no-ops.
            self._mgr = None
            logger.info(
                "Raiden KV transfer ready (no-op): 0 tensors, %d host pages",
                num_host_pages,
            )
            return
        if len({t.shape[0] for t in tensors}) != 1:
            raise ValueError(
                "Raiden HiCache needs every target and draft page tensor to hold "
                f"the same number of pages; got {sorted({t.shape[0] for t in tensors})}"
            )

        # outer list = raiden "layer" (one per tensor), inner list = shard (one
        # per TPU core here). Keep-alive: the buffers must outlive raiden.
        # raiden issues ``d2h`` / ``h2d`` copies on a background thread only
        # when this variable is set; otherwise the calls block the scheduler
        # thread until every per-layer copy has been submitted. The manager
        # reads it in its constructor.
        os.environ["RAIDEN_ENABLE_ASYNC_DISPATCH"] = "1"

        def build(control_port: int):
            # Local HiCache H2D/D2H KVCacheManager uses the full Raiden
            # transfer parallelism; SGLANG_TPU_DRAM_OFFLOAD_TRANSFER_PARALLELISM
            # caps only host-to-host DRAM offload RDMA pulls in start_read().
            local_parallelism = max(
                1, int(envs.SGLANG_TPU_RAIDEN_TRANSFER_PARALLELISM.get())
            )
            return KVCacheManager(
                self._device_tensors,
                local_control_port=control_port,
                host_blocks_to_allocate=num_host_pages,
                parallelism=local_parallelism,
                timeout_s=float(envs.SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S.get()),
                unsafe_skip_buffer_lock=True,
            )

        # The Python host-pool constructor treats zero as cache-only. Victim
        # transfers need a positive control port on the existing HiCache pool;
        # allocating another manager would serve different host memory.
        self._host_control_port = 0
        if not envs.SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM.get():
            self._mgr = build(0)
        else:
            tried: List[int] = []
            for port in host_control_port_candidates():
                try:
                    self._mgr = build(port)
                except RuntimeError as error:
                    # The native constructor binds the port; another socket may
                    # have taken it since it was picked.
                    if "Failed to bind" not in str(error):
                        raise
                    tried.append(port)
                    logger.warning("host pool control port %d is taken", port)
                    continue
                self._host_control_port = port
                break
            else:
                raise RuntimeError(
                    "no free port for the host pool's control server "
                    f"(tried {tried}); check what listens on them"
                )
        logger.info(
            "Raiden KV transfer ready: %d tensors, %d host pages, %.2f MiB per page",
            self.layer_num,
            num_host_pages,
            sum(t.nbytes // t.shape[0] for t in tensors) / 2**20,
        )

    def backup(
        self, device_page_ids: List[int], host_page_ids: List[int]
    ) -> RaidenFutureEvent:
        """Device->host (D2H): stage device pages into raiden's host pool.

        No device sync precedes the DMA: raiden's D2H reads HBM on a separate
        hardware path that is not ordered against TC compute. Under overlap
        the caller must not issue it while a forward that may write the source
        pages is in flight; the hybrid controller defers write-through behind
        the KV free fence for that.
        """
        n = len(device_page_ids)
        assert n == len(host_page_ids)
        # raiden reads an empty page list as the whole layer buffer.
        if n == 0 or self._mgr is None:
            return NOOP_EVENT
        device_page_ids, host_page_ids = _sort_page_pairs(
            device_page_ids, host_page_ids
        )
        fut = self._mgr.d2h(device_page_ids, host_page_ids, [1] * n)
        return RaidenFutureEvent(fut)

    def load(
        self, host_page_ids: List[int], device_page_ids: List[int]
    ) -> RaidenFutureEvent:
        """Host->device (H2D): load host pages back into the fused KV buffer."""
        n = len(host_page_ids)
        assert n == len(device_page_ids)
        if n == 0 or self._mgr is None:
            return NOOP_EVENT
        host_page_ids, device_page_ids = _sort_page_pairs(
            host_page_ids, device_page_ids
        )
        fut = self._mgr.h2d(host_page_ids, device_page_ids, [1] * n)
        return RaidenFutureEvent(fut)

    def host_control_address(self, local_ip: str) -> str:
        """Reachable pull-serve endpoint, distinct from the block data port."""
        host = f"[{local_ip}]" if ":" in local_ip else local_ip
        return f"{host}:{self._host_control_port}"

    def register_read(self, req_id: str, uuid: int, block_ids: list[int]) -> None:
        """Keep the host source pages pinned until ``poll_transfer`` reports
        terminal."""
        if self._mgr is None:
            raise RuntimeError(
                "Raiden host transfer requires at least one registered tensor"
            )
        if req_id in self._host_transfers or req_id in self._withdrawn:
            raise ValueError(f"Raiden transfer request already tracked: {req_id}")
        self._mgr.register_read(req_id, uuid, list(block_ids), source="host")
        # Another request's poll may have cached this registration's report
        # while the native call released the GIL on the control listener.
        self._host_transfers.setdefault(req_id, None)

    def start_read(
        self,
        req_id: str,
        uuid: int,
        remote_endpoint: str | list[dict[str, Any]],
        remote_block_ids: list[int],
        local_block_ids: list[int],
    ) -> None:
        """Pull a peer's registered host pages into the host pages
        ``local_block_ids``; no H2D copy follows."""
        if self._mgr is None:
            raise RuntimeError(
                "Raiden host transfer requires at least one registered tensor"
            )
        if req_id in self._host_transfers:
            raise ValueError(f"Raiden transfer request already tracked: {req_id}")
        self._mgr.start_read(
            req_id,
            uuid,
            remote_endpoint,
            list(remote_block_ids),
            list(local_block_ids),
            parallelism=_transfer_parallelism(),
            destination="host",
        )
        self._host_transfers.setdefault(req_id, None)

    def poll_transfer(self, req_id: str) -> HostTransferStatus | None:
        """One owner drains native reports and retains every request's result.

        Native terminal reports arrive only after session work has drained.
        A caller's own deadline never authorizes releasing its source pin or
        destination allocation while this method still returns None.
        """
        if self._host_transfers[req_id] is None:
            reports = self._mgr.poll_stats_with_details()
            statuses: tuple[HostTransferStatus, ...] = ("sent", "received", "failed")
            for status, transfers in zip(
                statuses, (reports.sent, reports.received, reports.failed)
            ):
                for transfer in transfers:
                    if transfer.req_id in self._withdrawn:
                        self._withdrawn.discard(transfer.req_id)
                        if status != "failed":
                            logger.warning(
                                "Raiden host transfer %s was read by the peer "
                                "after it was withdrawn",
                                transfer.req_id,
                            )
                        continue
                    self._host_transfers[transfer.req_id] = status
                    if status == "failed":
                        logger.warning(
                            "Raiden host transfer %s failed (%s, %s): %s",
                            transfer.req_id,
                            transfer.code,
                            transfer.phase,
                            transfer.reason,
                        )
        return self._host_transfers[req_id]

    def withdraw_read(self, req_id: str) -> None:
        """Stop tracking a registered read the peer will never start. Raiden
        cannot cancel the registration, so it expires at its deadline; that
        report is dropped then instead of logged as a failed transfer."""
        if self._host_transfers.pop(req_id) is None:
            self._withdrawn.add(req_id)

    def forget_transfer(self, req_id: str) -> None:
        """Drop bookkeeping only after the native session has drained."""
        if self._host_transfers[req_id] is None:
            raise RuntimeError(f"Cannot forget active Raiden transfer: {req_id}")
        del self._host_transfers[req_id]
