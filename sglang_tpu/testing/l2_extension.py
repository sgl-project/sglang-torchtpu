"""Test doubles for the prefill L2 extension into decode DRAM.

Shared by the unit tests of ``sglang_tpu/disaggregation/l2_extension`` and of
its raiden channel. The native transfers here move real bytes between page
arrays, so a spill and a fill can be checked end to end; the network
delivers each message straight to its endpoint's handlers.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest.mock import Mock

import msgspec
import torch

from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang_tpu.disaggregation.l2_extension.decode_slab import DecodeL2Slab, SlabPool
from sglang_tpu.disaggregation.raiden.conn import RaidenKVManager
from sglang_tpu.disaggregation.raiden.l2_extension_channel import L2ExtensionChannel
from sglang_tpu.disaggregation.raiden.serde import PullReq
from sglang_tpu.disaggregation.raiden.state import PrefillState
from sglang_tpu.testing.decode_dram_offload import (
    PAGE,
    ROOM,
    FakeHostPool,
    _bare_decode_manager,
    _bare_prefill_manager,
    supported_engine,
)


class FakeClock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class ByteTransfers:
    """Every fake host pool by its control endpoint, so a read finds the
    registration it names."""

    def __init__(self) -> None:
        self.by_endpoint: Dict[str, FakeByteTransfer] = {}


class FakeByteTransfer:
    """A raiden host pool of ``num_pages`` pages of ``page_bytes`` bytes. A
    registration serves reads of exactly its pages under its uuid; reads
    complete when the test calls ``complete_reads``, which copies the bytes."""

    def __init__(
        self, network: ByteTransfers, endpoint: str, num_pages: int, page_bytes: int = 8
    ) -> None:
        self.endpoint = endpoint
        self.pages = torch.zeros(num_pages, page_bytes, dtype=torch.uint8)
        self.results: Dict[str, Optional[str]] = {}
        self.registrations: Dict[int, Tuple[str, List[int]]] = {}
        self.reads: Dict[str, dict] = {}
        self.register_error: Optional[Exception] = None
        self.read_error: Optional[Exception] = None
        self._network = network
        network.by_endpoint[endpoint] = self

    def host_control_address(self, local_ip: str) -> str:
        return self.endpoint

    def register_read(self, req_id: str, uuid: int, block_ids: List[int]) -> None:
        if self.register_error is not None:
            raise self.register_error
        if req_id in self.results:
            raise ValueError(f"Raiden transfer request already tracked: {req_id}")
        self.registrations[uuid] = (req_id, list(block_ids))
        self.results[req_id] = None

    def start_read(
        self,
        req_id: str,
        uuid: int,
        remote_endpoint: str,
        remote_block_ids: List[int],
        local_block_ids: List[int],
    ) -> None:
        if self.read_error is not None:
            raise self.read_error
        if req_id in self.results:
            raise ValueError(f"Raiden transfer request already tracked: {req_id}")
        self.reads[req_id] = dict(
            uuid=uuid,
            remote_endpoint=remote_endpoint,
            remote=list(remote_block_ids),
            local=list(local_block_ids),
        )
        self.results[req_id] = None

    def complete_reads(self, *, fail: bool = False) -> None:
        """Settle every read in flight: copy the registered source pages, and
        settle the source's registration too."""
        for req_id, read in list(self.reads.items()):
            if self.results[req_id] is not None:
                continue
            source = self._network.by_endpoint.get(read["remote_endpoint"])
            registered = (
                None if source is None else source.registrations.get(read["uuid"])
            )
            ok = not fail and registered is not None and registered[1] == read["remote"]
            if ok:
                self.pages[read["local"]] = source.pages[read["remote"]]
            self.results[req_id] = "received" if ok else "failed"
            if registered is not None:
                source.results[registered[0]] = "sent" if ok else "failed"
                del source.registrations[read["uuid"]]

    def expire_registrations(self) -> None:
        """Raiden expires a registration nobody read at its deadline."""
        for uuid, (req_id, _) in list(self.registrations.items()):
            self.results[req_id] = "failed"
            del self.registrations[uuid]

    def poll_transfer(self, req_id: str) -> Optional[str]:
        return self.results[req_id]

    def forget_transfer(self, req_id: str) -> None:
        if self.results[req_id] is None:
            raise RuntimeError(f"Cannot forget active Raiden transfer: {req_id}")
        del self.results[req_id]
        self.reads.pop(req_id, None)


def host_pool_on(transfer: FakeByteTransfer):
    """A HiCache host pool double (page size 1) whose native transfer is
    ``transfer``."""
    pool = FakeHostPool(len(transfer.pages))
    pool.transfer = transfer
    return pool


class FakeNetwork:
    """Delivers a message to the handlers of the listener it is sent to."""

    def __init__(self) -> None:
        self.handlers: Dict[str, Dict[bytes, Callable]] = {}
        self.sent: List[Tuple[str, Any]] = []
        self.down: set = set()

    def deliver(self, endpoint: str, frames: List[bytes]) -> None:
        self.sent.append((endpoint, frames))
        if endpoint in self.down:
            return
        handlers = self.handlers.get(endpoint)
        if handlers is not None:
            handlers[bytes(frames[0])](frames)


def bare_manager(*, network: FakeNetwork, ip: str, port: int, clock=None):
    """A RaidenKVManager with only what the L2 channel touches, its listener
    at ``tcp://ip:port`` on ``network``."""
    mgr = RaidenKVManager.__new__(RaidenKVManager)
    mgr.attn_tp_rank = 0
    mgr.local_ip = ip
    mgr.rank_port = port
    mgr._state_lock = threading.Lock()
    mgr._aborted = {}
    mgr._prefill = PrefillState(announce_pages=1)
    mgr._decode = None
    mgr._send_reads = {}
    mgr._monotonic = clock or FakeClock()
    mgr._send_multipart_locked = network.deliver
    mgr.l2_extension_channel = L2ExtensionChannel(mgr)
    endpoint = mgr.l2_extension_channel.reply_endpoint()
    network.handlers[endpoint] = mgr.l2_extension_channel.message_handlers()
    return mgr


def fake_slab(
    *,
    network: FakeNetwork,
    transfers: ByteTransfers,
    clock: FakeClock,
    channel: L2ExtensionChannel,
    full_pages: int = 16,
    swa_pages: int = 0,
    shares: int = 2,
    format_tag: str = "model@/abc",
    pd_in_flight: Callable[[], int] = lambda: 0,
    rx_bytes_per_s: float = 1e12,
    epoch: int = 0xD1,
) -> DecodeL2Slab:
    """A decode slab over fake byte pools, bound to ``channel``."""
    host = channel._mgr.local_ip
    full = FakeByteTransfer(transfers, f"{host}:9100", full_pages)
    swa = FakeByteTransfer(transfers, f"{host}:9101", swa_pages) if swa_pages else None
    slab = DecodeL2Slab(
        full=SlabPool(
            transfer=full, num_pages=full_pages, page_bytes=8, endpoint=full.endpoint
        ),
        swa=SlabPool(
            transfer=swa, num_pages=swa_pages, page_bytes=8, endpoint=swa.endpoint
        )
        if swa is not None
        else None,
        shares=shares,
        decode_epoch=epoch,
        decode_endpoint=channel.reply_endpoint(),
        format_tag=format_tag,
        send=channel.send,
        pd_in_flight=pd_in_flight,
        rx_bytes_per_s=rx_bytes_per_s,
        pd_queue_max=1,
        clock=clock,
    )
    channel.bind_slab(slab)
    return slab


def l2_engine():
    """``supported_engine()`` (decode_dram_offload testing) in a setting the
    L2 extension supports: write-through HiCache."""
    engine = supported_engine()
    engine.memory.hicache_write_policy = "write_through"
    return engine


class PythonCoreAsNative:
    """The Python tree core's host tier behind the method set of a native
    core (``NativeHostTierCore``), as rows: what a native core must return."""

    def __init__(self, cache: Any) -> None:
        from sglang_tpu.disaggregation.l2_extension.host_tier import PythonHostTier

        self._cache = cache
        self._tier = PythonHostTier(cache.tree_core)

    @staticmethod
    def _row(node: Any) -> tuple:
        return msgspec.structs.astuple(node)

    def host_tier_nodes(self, node_ids):
        return [self._row(node) for node in self._tier.nodes(node_ids)]

    def host_tier_path(self, node_id):
        return [self._row(node) for node in self._tier.path(node_id)]

    def host_tier_key(self, node_id):
        key = self._tier.key(node_id)
        return list(key.token_ids), key.extra_key, key.cache_salt

    def host_tier_indices(self, node_id, component_type):
        return self._tier.host_indices(node_id, component_type)

    def host_tier_eviction_order(self, component_type, limit):
        return self._tier.eviction_order(component_type, limit)

    def host_tier_mark_first_victim(self, node_id, stamp):
        self._tier.mark_first_victim(node_id, stamp)

    def host_tier_reclaim_device_copies(self, num_tokens):
        from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
            DriveHostEvictionResult,
        )

        result = DriveHostEvictionResult()
        result.tracker[ComponentType.FULL] = self._tier.reclaim_device_copies(
            self._cache, num_tokens
        )
        return result

    def host_tier_record_evictions(self, enabled):
        self.recording = enabled

    def host_tier_take_evictions(self):
        return [self._row(leaf) for leaf in self._tier.take_evictions()]


def validate_l2_engine_as(engine: Any, role: str = "prefill") -> None:
    """Run the L2 extension's startup checks on an ``l2_engine()`` double."""
    from contextlib import ExitStack
    from unittest.mock import patch

    from sglang_tpu.disaggregation.l2_extension import startup_validation

    with ExitStack() as stack:
        for name in ("memory", "disagg", "device", "parallel"):
            stack.enter_context(
                patch(
                    f"sglang.srt.runtime_context.get_{name}",
                    return_value=getattr(engine, name),
                )
            )
        stack.enter_context(
            patch(
                "sglang.srt.configs.hybrid_arch.mambaish_config",
                return_value=engine.mambaish,
            )
        )
        stack.enter_context(
            patch.object(
                startup_validation,
                "_missing_tpu_sync_host_api",
                return_value=engine.missing_api,
            )
        )
        startup_validation.validate_engine_args(role=role, scheduler=engine.scheduler)


def prefill_extension(
    *,
    cache: Any,
    network: FakeNetwork,
    transfers: ByteTransfers,
    page_size: int = 1,
    policy: str = "all",
    format_tag: str = "model@/abc",
    epoch: int = 0xABC,
    native_tier: bool = False,
):
    """A single-rank prefill extension on a fixture cache (decode_dram_offload
    testing's ``full_cache`` / ``hybrid_cache``): its host pools copy real
    bytes, and its channel listens at tcp://10.0.0.1:4000 on ``network``.
    With ``native_tier`` it reads the tree as it reads a native core."""
    from sglang_tpu.disaggregation.decode_dram_offload import radix_host_ops
    from sglang_tpu.disaggregation.decode_dram_offload.rank_lockstep import (
        RankLockstep,
    )
    from sglang_tpu.disaggregation.l2_extension.context import (
        AgreedClock,
        CpuTimes,
        NodeHashes,
        PrefillL2Context,
        TimedLockstep,
    )
    from sglang_tpu.disaggregation.l2_extension.decode_registry import (
        DecodeRegistry,
    )
    from sglang_tpu.disaggregation.l2_extension.hooks import PrefillL2Extension
    from sglang_tpu.disaggregation.l2_extension.host_tier import (
        NativeHostTier,
        host_tier_of,
    )
    from sglang_tpu.disaggregation.l2_extension.remote_index import RemoteIndex
    from sglang_tpu.disaggregation.l2_extension.spill_policy import (
        SpillFilter,
        SpillPolicy,
    )

    mgr = bare_manager(network=network, ip="10.0.0.1", port=4000)
    channel = mgr.l2_extension_channel
    host = radix_host_ops.anchor_host_pool(cache)
    swa = radix_host_ops.swa_host_pool(cache)
    host.transfer = FakeByteTransfer(transfers, "10.0.0.1:7000", host.page_num)
    if swa is not None:
        swa.transfer = FakeByteTransfer(transfers, "10.0.0.1:7001", swa.page_num)
    channel.bind_host_pools(host, swa)
    times = CpuTimes()
    lockstep = TimedLockstep(RankLockstep(), times)
    window_pages = radix_host_ops.window_tokens(cache, page_size) // page_size
    tier = (
        NativeHostTier(PythonCoreAsNative(cache))
        if native_tier
        else host_tier_of(cache.tree_core)
    )
    ctx = PrefillL2Context(
        cache=cache,
        tier=tier,
        host_pool=host,
        page_size=page_size,
        channel=channel,
        lockstep=lockstep,
        registry=DecodeRegistry(
            channel=channel,
            lockstep=lockstep,
            prefill_epoch=epoch,
            format_tag=format_tag,
            clock=mgr._monotonic,
        ),
        index=RemoteIndex(window_pages=window_pages),
        policy=SpillFilter(policy=SpillPolicy(policy), page_size=page_size),
        hashes=NodeHashes(tier=tier, page_size=page_size, times=times),
        clock=AgreedClock(),
        prefill_epoch=epoch,
        times=times,
        swa_host_pool=swa,
        window_pages=window_pages,
    )
    return mgr, PrefillL2Extension(ctx, fill_timeout_s=300.0)


def host_only_path(cache: Any, tokens: List[int], *, window_pages: int = 0):
    """Insert ``tokens`` as a host-only path, as a fill or an evicted branch
    leaves it, with the window of its last ``window_pages`` pages in the SWA
    host pool; returns its last node id."""
    from array import array

    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang_tpu.disaggregation.decode_dram_offload import radix_host_ops
    from sglang_tpu.disaggregation.l2_extension.host_tier import insert_host_path

    page = cache.page_size
    host = radix_host_ops.anchor_host_pool(cache)
    swa = radix_host_ops.swa_host_pool(cache)
    return insert_host_path(
        cache,
        RadixKey(array("q", tokens)),
        host.alloc(len(tokens)),
        page,
        swa_indices=swa.alloc(window_pages * page) if window_pages else None,
    )


@contextmanager
def eviction_hook():
    """The host-leaf eviction hook of l2_extension/hooks.py, installed for
    the duration of the block only."""
    import functools
    from unittest.mock import patch

    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore
    from sglang_tpu.disaggregation.l2_extension import hooks

    upstream = UnifiedTreeCore._evict_host_leaf

    @functools.wraps(upstream)
    def wrapped(core, node, *args, **kwargs):
        return hooks._evict_host_leaf(upstream, core, node, *args, **kwargs)

    with patch.object(UnifiedTreeCore, "_evict_host_leaf", wrapped):
        yield


# ---------------------------------------------------------------------------
# The raiden channel on bare P/D managers
# ---------------------------------------------------------------------------


def with_l2_extension(mgr):
    """Switch the extension on for a bare manager (decode_dram_offload
    testing's): its channel, as the manager's __init__ builds it."""
    mgr.local_ip = "10.0.0.2"
    mgr.rank_port = 5555
    mgr._send_multipart_locked = Mock()
    mgr.l2_extension_channel = L2ExtensionChannel(mgr)
    mgr._message_handlers.update(mgr.l2_extension_channel.message_handlers())
    return mgr


def l2_prefill_manager(*, l2_extension: bool = True):
    mgr = _bare_prefill_manager()
    if l2_extension:
        return with_l2_extension(mgr)
    mgr._send_multipart_locked = Mock()
    return mgr


def l2_decode_manager():
    mgr = with_l2_extension(_bare_decode_manager())
    mgr.kv_args = SimpleNamespace(page_size=PAGE)
    return mgr


def l2_pull_req(*, l2_extension: bool = False):
    return PullReq(
        room=ROOM,
        decode_ip="10.0.0.2",
        decode_port=5555,
        decode_pages=4,
        l2_extension=l2_extension,
    ).to_frames()
