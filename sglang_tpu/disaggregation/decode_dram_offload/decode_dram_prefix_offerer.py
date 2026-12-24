"""Decode side of the recall: offer the pushed prefix this decode holds in its
DRAM (HiCache host pool) back to the prefill that serves the session's next
turn, and keep it pinned until the prefill's read settled.
"""

from __future__ import annotations

import contextlib
from typing import Any, Dict, List

import torch.distributed as dist

from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang_tpu.disaggregation.decode_dram_offload.radix_host_ops import (
    deepest_host_backed_path,
    lock_host_path,
    offer_limit,
    prefix_radix_key,
    unlock_host_path,
)
from sglang_tpu.disaggregation.decode_dram_offload.rank_lockstep import (
    DramOffloadWorkerContext,
)
from sglang_tpu.envs import envs
from sglang_tpu.pd_decode_swa_hicache import swa_window_restore


class DecodeDramPrefixOfferer:
    """Decode side: offer the pushed prefix a request's decode holds in RAM,
    and keep it pinned until queue ownership and the prefill's read end."""

    def __init__(self, ctx: DramOffloadWorkerContext, queue: Any) -> None:
        # ``queue`` is the transfer queue that owns a request once its
        # PULL_REQ is out.
        self._ctx = ctx
        self._queue = queue
        # The host locks of each room's offered path.
        self.offers: Dict[int, List[Any]] = {}
        # Rooms whose request left the queue; their pins wait for the read.
        self._released: set = set()
        # Step counter for cadence-gating settle polls while _released stays
        # non-empty; identical on every TP rank so all ranks poll in lockstep.
        self._unpin_poll_steps: int = 0
        self._unpin_cadence: int = max(
            1, envs.SGLANG_TPU_DECODE_OFFER_UNPIN_CADENCE.get()
        )

    def offer_host_prefix(self, decode_req: Any) -> None:
        """Pin and offer the host-held prefix of a request whose PULL_REQ is
        about to be sent."""
        ctx, req = self._ctx, decode_req.req
        if req.bootstrap_room in self.offers:
            return
        key = prefix_radix_key(
            req=req, num_tokens=offer_limit(req=req, page_size=ctx.page_size)
        )
        # Matching can split radix nodes but never starts a load-back. On a
        # hybrid model it counts the windows in host RAM for this match only.
        with swa_window_restore() if ctx.window_tokens else contextlib.nullcontext():
            match = ctx.cache.match_prefix(MatchPrefixParams(key=key))
        # The deepest matched prefix whose full KV, and window, is whole in
        # host RAM.
        node, pages, swa_pages = deepest_host_backed_path(
            ctx.cache,
            ctx.host_pool,
            match.best_match_node,
            swa_host_pool=ctx.swa_host_pool,
            window_tokens=ctx.window_tokens,
            page_size=ctx.page_size,
        )
        if not ctx.lockstep.agree([len(pages or ()), len(swa_pages)]) or not pages:
            return
        # The prefill reads pages of every node of the path.
        self.offers[req.bootstrap_room] = lock_host_path(ctx.cache, node)
        ctx.channel.offer_resident_prefix(req.bootstrap_room, pages, swa_pages)

    def settle_offers(self, *, allow_unpin: bool = True) -> None:
        """Close the offers of departed requests and unpin those whose read
        settled; every rank, every step.

        Always closes departed offers immediately so late peer pulls cannot
        register relinquished pages. Runs ``unpin_settled_host_offers`` when
        closed offers first await settlement (step 0), then cadence-gates
        repeat polls while reads are still draining to avoid per-step TP8 Gloo
        barriers. When ``allow_unpin`` is False (another control-plane phase
        already owns this decode step), pauses at the due boundary so the Gloo
        barrier runs on the next quiet step rather than stacking barriers or
        waiting another full cadence.
        """
        self.close_departed_offers()
        if not self._released:
            self._unpin_poll_steps = 0
            return
        if self._unpin_poll_steps % self._unpin_cadence == 0:
            if not allow_unpin:
                return
            self.unpin_settled_host_offers()
        if self._released:
            self._unpin_poll_steps += 1
        else:
            self._unpin_poll_steps = 0

    def close_departed_offers(self) -> None:
        """Close the offers of requests that left the transfer queue.

        Queue membership and the deferred releases change in steps every rank
        agrees on, so every rank closes the same rooms in the same step. The
        pages stay pinned until the prefill's native read settles.
        """
        if len(self.offers) == len(self._released):
            return
        owned = {dr.req.bootstrap_room for dr in self._queue.queue.items()}
        owned.update(
            entry[0].req.bootstrap_room
            for entry in self._queue._deferred_releases.items()
        )
        for room in self.offers:
            if room not in owned and room not in self._released:
                # Close before the tree pin goes: a late PULL on the listener
                # must not register pages the queue relinquished.
                self._ctx.channel.release_prefix_offer(room)
                self._released.add(room)

    def unpin_settled_host_offers(self) -> None:
        """Unpin the closed offers whose read settled on every rank."""
        # ``_released`` changes only in rank-agreed steps, so skipping when
        # empty avoids an unnecessary native host-read drain on every step.
        if not self._released:
            return
        ctx = self._ctx
        ctx.channel.drain_host_reads()
        rooms = sorted(self._released)
        settled = ctx.lockstep.reduce(
            [[int(not ctx.channel.host_prefix_pending(room))] for room in rooms],
            dist.ReduceOp.MIN,
        )
        for room, (done,) in zip(rooms, settled):
            if done:
                unlock_host_path(ctx.cache, self.offers.pop(room))
                self._released.remove(room)

    def release_all(self) -> None:
        """Before a cache reset, which core issues only on an idle engine: no
        offer may still be pinned."""
        if self.offers:
            raise RuntimeError("host prefix offers are pinned; the engine is not idle")
