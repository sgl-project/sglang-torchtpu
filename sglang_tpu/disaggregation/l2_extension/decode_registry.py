"""The prefill's view of the decodes it may spill to, agreed by all its ranks.

A prefill rank learns its peer decode ranks from P/D traffic (the decode rank
that sent a room's PULL_REQ) and asks each for a share of its slab
(L2EXT_GRANT_REQ), again every ``HEARTBEAT_S`` to keep it. Which decodes are
usable, and how large their shares are, must be the same on every prefill
rank: a decode counts once every rank holds a share there. A rank whose share
on a decode was issued anew (lease lost, decode restarted) makes every rank
drop what the index stored there.

Agreeing costs one flag per step; the tables are gathered only in a step in
which some rank's view changed.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import msgspec
import torch.distributed as dist

from sglang_tpu.disaggregation.raiden.serde import (
    L2ExtGrant,
    L2ExtGrantReq,
    L2ExtRelease,
)

logger = logging.getLogger(__name__)

# Arbitrary: often enough that a decode restart costs little, rare enough to
# be noise next to P/D traffic. The slab's lease is twelve of these.
HEARTBEAT_S = 10.0
# A share not renewed for six heartbeats counts as lost: its decode is gone or
# cannot be reached.
_STALE_S = 6 * HEARTBEAT_S
# Arbitrary: a decode endpoint that never granted a share in ten minutes is
# dropped (scaled-down or replaced decodes).
_FORGET_S = 600.0
# Arbitrary: a decode on which only some ranks hold a share for this long
# (prefills raced for too few shares) is given back by those ranks, which
# then wait _BACKOFF_S plus up to as much again, by incarnation, before
# asking again, so racing prefills stop colliding.
_PARTIAL_RELEASE_S = 60
_BACKOFF_S = 120.0


class AgreedDecode(msgspec.Struct, frozen=True):
    """A decode every rank holds a share on, with the share sizes all ranks
    can use."""

    decode: int
    num_pages: int
    swa_num_pages: int


class DecodeRegistry:
    def __init__(
        self,
        *,
        channel: Any,
        lockstep: Any,
        prefill_epoch: int,
        format_tag: str,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._channel = channel
        self._lockstep = lockstep
        self._prefill_epoch = prefill_epoch
        self._format_tag = format_tag
        self._clock = clock
        # Endpoint -> (when it was learned, when it was last asked).
        self._endpoints: Dict[str, Tuple[float, float]] = {}
        # This rank's view as of the last agreement, and every rank's
        # grant_epoch per agreed decode then.
        self._published: Dict[int, Tuple[int, int, int]] = {}
        self._agreed_grants: List[Dict[int, int]] = []
        self.agreed: Dict[int, AgreedDecode] = {}
        # Decode -> agreed time since when only some ranks hold a share on it.
        self._partial_since: Dict[int, int] = {}
        # Endpoint -> local time before which this rank does not ask it.
        self._backoff_until: Dict[str, float] = {}

    def learn(self, endpoint: Optional[str]) -> None:
        """A decode rank this rank's P/D traffic reached; asked at once."""
        if endpoint is None or endpoint in self._endpoints:
            return
        now = self._clock()
        self._endpoints[endpoint] = (now, now)
        self._ask(endpoint)

    def heartbeat(self) -> None:
        """Renew every share this rank holds; rank-local, any step."""
        now = self._clock()
        grants = self._channel.grants()
        for endpoint, (learned_at, asked_at) in list(self._endpoints.items()):
            granted = grants.get(endpoint)
            if (granted is None or granted[0].refused) and now - learned_at > _FORGET_S:
                del self._endpoints[endpoint]
                self._channel.forget_grant(endpoint)
                continue
            if now - asked_at >= HEARTBEAT_S and now >= self._backoff_until.get(
                endpoint, 0.0
            ):
                self._endpoints[endpoint] = (learned_at, now)
                self._ask(endpoint)

    def _ask(self, endpoint: str) -> None:
        self._channel.send(
            endpoint,
            L2ExtGrantReq(
                prefill_epoch=self._prefill_epoch,
                reply_endpoint=self._channel.reply_endpoint(),
                format_tag=self._format_tag,
            ),
        )

    def _live_grants(self) -> Dict[int, Tuple[str, L2ExtGrant]]:
        """This rank's usable shares by decode: answered to this incarnation,
        not refused, renewed recently."""
        now = self._clock()
        live = {}
        for endpoint, (grant, received_at) in self._channel.grants().items():
            if (
                endpoint in self._endpoints
                and not grant.refused
                and grant.prefill_epoch == self._prefill_epoch
                and now - received_at <= _STALE_S
            ):
                live[grant.decode_epoch] = (endpoint, grant)
        return live

    def _local_table(self) -> Dict[int, Tuple[int, int, int]]:
        return {
            decode: (grant.grant_epoch, grant.num_pages, grant.swa_num_pages)
            for decode, (_, grant) in self._live_grants().items()
        }

    def changed(self) -> bool:
        """Whether this rank's view differs from the one it last agreed on."""
        return self._local_table() != self._published

    def has_partial(self) -> bool:
        """Whether some decode is held by only some ranks; the same on every
        rank, as of the last agreement."""
        return bool(self._partial_since)

    def resync(self, *, now: int) -> Tuple[List[int], List[AgreedDecode]]:
        """Every rank, in the same step: agree on the usable decodes. Returns
        the decodes whose stored pages are gone (left, or a share issued anew
        on some rank) and the decodes that start empty. ``now`` is the agreed
        clock."""
        table = self._local_table()
        tables = [table]
        group = self._lockstep._group
        if group is not None:
            tables = [None] * dist.get_world_size(group)
            dist.all_gather_object(tables, table, group=group)
        common = sorted(set.intersection(*(set(t) for t in tables)))
        agreed = {
            decode: AgreedDecode(
                decode=decode,
                num_pages=min(t[decode][1] for t in tables),
                swa_num_pages=min(t[decode][2] for t in tables),
            )
            for decode in common
        }
        grants = [{decode: t[decode][0] for decode in common} for t in tables]
        previous = self._agreed_grants
        dropped = [
            decode
            for decode in self.agreed
            if decode not in agreed
            or any(p.get(decode) != g.get(decode) for p, g in zip(previous, grants))
        ]
        added = [
            agreed[decode]
            for decode in common
            if decode not in self.agreed or decode in dropped
        ]
        if dropped or added:
            logger.info(
                "[l2-ext] decodes agreed: %s (dropped %s)",
                [f"{d:x}" for d in common],
                [f"{d:x}" for d in dropped],
            )
        self.agreed = agreed
        self._agreed_grants = grants
        self._published = table
        self._release_partial(tables, common=set(common), now=now)
        return dropped, added

    def _release_partial(self, tables: List[dict], *, common: set, now: int) -> None:
        """Give back the shares of decodes only some ranks have held for too
        long: such a share serves nothing, and it may be the one another
        prefill's ranks miss."""
        partial = set().union(*(set(t) for t in tables)) - common
        self._partial_since = {
            decode: self._partial_since.get(decode, now) for decode in partial
        }
        live = self._live_grants()
        for decode, since in list(self._partial_since.items()):
            if now - since < _PARTIAL_RELEASE_S:
                continue
            del self._partial_since[decode]
            if decode not in live:
                continue
            endpoint, _ = live[decode]
            logger.warning(
                "[l2-ext] decode %x: only some ranks of this prefill hold a share "
                "after %ds; giving this rank's back (raise "
                "SGLANG_L2_EXT_DECODE_SHARES to the number of prefills)",
                decode,
                now - since,
            )
            self._channel.send(
                endpoint,
                L2ExtRelease(
                    prefill_epoch=self._prefill_epoch,
                    reply_endpoint=self._channel.reply_endpoint(),
                ),
            )
            self._channel.forget_grant(endpoint)
            jitter = (self._prefill_epoch % 1000) / 1000 * _BACKOFF_S
            self._backoff_until[endpoint] = self._clock() + _BACKOFF_S + jitter

    def peer(self, decode: int) -> Optional[Tuple[str, L2ExtGrant]]:
        """This rank's endpoint and share on ``decode``, if still live."""
        return self._live_grants().get(decode)

    def decode_of(self, endpoint: Optional[str]) -> int:
        """The decode a rank endpoint belongs to; 0 if unknown here."""
        if endpoint is None:
            return 0
        granted = self._channel.grants().get(endpoint)
        if granted is None or granted[0].refused:
            return 0
        return granted[0].decode_epoch

    def pd_load(self, decode: int) -> int:
        """P/D receives in flight the decode rank reported last."""
        peer = self.peer(decode)
        return 0 if peer is None else peer[1].pd_in_flight

    def release_all(self) -> None:
        """Give every share back; best effort, for a prefill that stops."""
        for endpoint in self._endpoints:
            self._channel.send(
                endpoint,
                L2ExtRelease(
                    prefill_epoch=self._prefill_epoch,
                    reply_endpoint=self._channel.reply_endpoint(),
                ),
            )


def grant_base(grant: L2ExtGrant, *, swa: bool) -> int:
    """First pool page of the share, which a share-relative slot adds to."""
    return grant.swa_first_page if swa else grant.first_page
