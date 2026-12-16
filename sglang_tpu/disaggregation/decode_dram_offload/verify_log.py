"""Verification log of the offload to decode DRAM; off by default
(SGLANG_DRAM_OFFLOAD_VERIFY_LOG=1), rank 0 only, and it changes no decision.

It answers what the cumulative ``[dram-offload] push / recall / landing``
lines cannot: whether the KV the prefill's host tier dropped had been stored on
the decode, and where each transfer spent its time.

- ``[dram-offload] evict-verify``: cumulative tokens and nodes of FULL host
  copies the prefill's tree dropped, by class (``classify_host_drop``), and
  of FULL device copies it demoted or deleted, with the tokens a decode held
  and the tokens of victim-marked nodes.
- ``[dram-offload] push-copy-life``: how long the prefill's copy of a stored
  push lasted, until its eviction or until the session came back.
- ``[dram-offload] gauge``: every interval, what the role holds now.
- ``[dram-offload] recall-exit``: cumulative recalls by outcome.
- ``[dram-offload] push-skip``: cumulative selection steps and candidates the
  pusher passed over, by reason.
- ``[dram-offload] push-start`` / ``push-done``: one line per push.
- ``[dram-offload] recall-done``: one line per offer the puller took, with
  its outcome, whichever way it ended.
- ``[dram-offload] landing-evict``: cumulative tokens and nodes of landed
  prefixes the decode's host tier dropped, by what the room was made for.

Every line is ``key=value`` pairs separated by one space. The cumulative
lines leave out the counters that are still zero.
"""

from __future__ import annotations

import logging
import time
import weakref
from collections import defaultdict
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

import msgspec

from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang_tpu.envs import envs as tpu_envs

logger = logging.getLogger(__name__)

_FULL = ComponentType.FULL

# Classes of a dropped FULL host copy.
DEVICE_RESIDENT = "device_resident"
STORED_ON_DECODE = "stored_on_decode"
PUSH_IN_FLIGHT = "push_in_flight"
NEVER_PUSHED = "never_pushed"

# Why the pusher's selection did not run in a step.
SKIP_NOT_SERVING = "not_serving"
SKIP_INFLIGHT_CAP = "inflight_cap"
SKIP_NO_PRESSURE = "no_pressure"
SKIP_RANK_DISAGREED = "rank_disagreed"
_SELECTION_SKIPS = (
    SKIP_NOT_SERVING,
    SKIP_INFLIGHT_CAP,
    SKIP_NO_PRESSURE,
    SKIP_RANK_DISAGREED,
)

# The tree core's methods that release a node's host copy for good, and
# whether the node keeps its device copy: an evicted host leaf, a host copy
# reclaimed from a node the device still holds (write-back duplicate reclaim),
# and a host-only descendant dropped with its unbacked device ancestor.
_HOST_DROP_SITES = (
    ("_evict_host_leaf", False),
    ("_release_full_host_duplicate", True),
    ("_release_all_component_layers", False),
)

# The tree core's methods that release a node's FULL device copy: a demote
# (the host copy stays) and the deletion of a leaf without a host copy.
_DEVICE_EVICT_SITES = (
    ("_demote", False),
    ("_delete_unbacked_device_leaf", True),
)

# A stage that was not reached.
_NO_TIME = -1.0
# Upper bounds, in seconds, of the buckets of the copy-lifetime histogram.
_LIFE_BUCKETS_S = (10, 30, 60, 120, 300, 600)
# What a host eviction makes room for, when nothing says otherwise: the
# engine's own backups.
CAUSE_OWN = "own"
CAUSE_LANDING = "landing"


def enabled() -> bool:
    return bool(tpu_envs.SGLANG_DRAM_OFFLOAD_VERIFY_LOG.get())


def create(*, rank: Callable[[], int]) -> Optional[DramOffloadVerifyLog]:
    """The engine's verification log: None unless the switch is on and this
    is rank 0. ``rank`` is read only with the switch on."""
    if not enabled() or int(rank()) != 0:
        return None
    return DramOffloadVerifyLog()


def classify_host_drop(
    *,
    device_stays: bool,
    held_to_end: bool = False,
    push_in_flight: bool = False,
    route_known: bool = False,
    pushed_at_this_length: bool = False,
    path_in_host: bool = True,
    window_in_host: bool = True,
    last_skip: Optional[str] = None,
) -> Tuple[str, str]:
    """(class, reason) of a FULL host copy the prefill's tree is dropping.

    - ``device_resident``: the node keeps its device copy; nothing is lost.
    - ``stored_on_decode``: the pusher's record says a decode holds the path
      at least to this node's end (a stored push or a recall).
    - ``push_in_flight``: a push of a path through the node has not settled.
    - ``never_pushed``, with the first reason that applies:
      ``no_route`` (no decode is known for the node as a session leaf: an
      inner node, or a request that never reached its bootstrap commit),
      ``declined`` (pushed at this length and not stored),
      ``path_not_in_host`` / ``window_not_in_host`` (not pushable: an ancestor
      or the window is not a completed host copy), then why the pusher's last
      selection step did not run (``not_serving``, ``inflight_cap``,
      ``no_pressure``, ``rank_disagreed``), else ``not_selected`` (the
      selection ran and took a colder leaf, or the eviction came first).
    """
    if device_stays:
        return DEVICE_RESIDENT, ""
    if held_to_end:
        return STORED_ON_DECODE, ""
    if push_in_flight:
        return PUSH_IN_FLIGHT, ""
    if not route_known:
        return NEVER_PUSHED, "no_route"
    if pushed_at_this_length:
        return NEVER_PUSHED, "declined"
    if not path_in_host:
        return NEVER_PUSHED, "path_not_in_host"
    if not window_in_host:
        return NEVER_PUSHED, "window_not_in_host"
    if last_skip in _SELECTION_SKIPS:
        return NEVER_PUSHED, last_skip
    return NEVER_PUSHED, "not_selected"


def push_decline_reason(
    *,
    prefix_missing: bool,
    no_reply: bool,
    sent: bool,
    local_reply: Optional[bool],
    local_read_ok: Optional[bool],
) -> str:
    """Why a push was not stored, from the ranks' agreed outcome and this
    rank's own view: ``prefix_missing`` (the decode no longer holds the prefix
    a tail push leaves out), ``no_reply`` (the answer timed out), ``not_sent``
    (metadata export, registration or the send failed here),
    ``decode_declined`` (the decode answered not stored), ``read_failed`` (the
    native read of this rank's pages failed), else ``other_rank`` (this rank
    saw a stored push and another one did not)."""
    if prefix_missing:
        return "prefix_missing"
    if no_reply:
        return "no_reply"
    if not sent:
        return "not_sent"
    if local_reply is False:
        return "decode_declined"
    if local_read_ok is False:
        return "read_failed"
    return "other_rank"


def full_host_tokens(node: Any) -> int:
    """Tokens of the node's FULL host copy; 0 without one."""
    host_value = node.component_data[_FULL].host_value
    return 0 if host_value is None else len(host_value)


def full_device_tokens(node: Any) -> int:
    """Tokens of the node's FULL device copy; 0 without one."""
    value = node.component_data[_FULL].value
    return 0 if value is None else len(value)


def is_victim_marked(node: Any) -> bool:
    """Whether the node still carries the stamp of a stored push
    (radix_host_ops.mark_next_victim): the tree's own stamps count up from 0,
    and any access replaces the mark with one of them."""
    return node.last_access_time < 0


def _watch(core: Any, sites: Tuple, on_release: Callable[[Any, bool], None]):
    watched = []
    for name, flag in sites:
        upstream = getattr(core, name, None)
        if upstream is None:
            continue

        def release(node, *args, _upstream=upstream, _flag=flag, **kwargs):
            try:
                on_release(node, _flag)
            except Exception:  # noqa: BLE001 - the log must not change an eviction
                logger.exception("[dram-offload] evict-verify failed to classify")
            return _upstream(node, *args, **kwargs)

        setattr(core, name, release)
        watched.append(name)
    return watched


def watch_host_drops(core: Any, on_drop: Callable[[Any, bool], None]) -> List[str]:
    """Call ``on_drop(node, device_stays)`` before the tree core releases a
    node's host copy, on this core only; returns the methods watched. The
    callback only reads the tree, and a failure of it never reaches the
    eviction."""
    return _watch(core, _HOST_DROP_SITES, on_drop)


def watch_device_evictions(
    core: Any, on_evict: Callable[[Any, bool], None]
) -> List[str]:
    """Call ``on_evict(node, deleted)`` before the tree core releases a node's
    device copy, as ``watch_host_drops`` does for host copies."""
    return _watch(core, _DEVICE_EVICT_SITES, on_evict)


class _PushTrace(msgspec.Struct):
    kind: str
    path_tokens: int
    pushed_tokens: int
    skipped_tokens: int
    swa_tokens: int
    started_at: float
    replied_at: float = _NO_TIME
    sent: bool = True


class _RecallTrace(msgspec.Struct):
    offered_at: float
    offered_tokens: int = 0
    have_tokens: int = 0
    device_resident_tokens: int = 0
    pulled_tokens: int = 0
    swa_tokens: int = 0
    asked_at: float = _NO_TIME
    ready_at: float = _NO_TIME
    read_at: float = _NO_TIME
    settled_at: float = _NO_TIME


def _seconds(start: float, end: float) -> str:
    if start < 0 or end < 0:
        return f"{_NO_TIME:.3f}"
    return f"{max(0.0, end - start):.3f}"


class DramOffloadVerifyLog:
    """One engine's counters and per-transfer traces. Rank-local: nothing
    here is read by a decision of the offload."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        # Cumulative counters of the periodic lines.
        self.evict: Dict[str, int] = defaultdict(int)
        self.skips: Dict[str, int] = defaultdict(int)
        self.recalls: Dict[str, int] = defaultdict(int)
        self.copy_life: Dict[str, int] = defaultdict(int)
        self.landing_evict: Dict[str, int] = defaultdict(int)
        self.last_log: Dict[str, List[float]] = defaultdict(lambda: [0.0])
        # Why the pusher's last selection step did not run; None when it ran.
        self.last_skip: Optional[str] = None
        # What the host eviction under way makes room for.
        self.evict_cause = CAUSE_OWN
        # Nodes above a dropped node a decode held: the decode holds the path
        # to them too. A node split off a held node has no record of its own.
        self._held_above = weakref.WeakSet()
        # Leaf of a stored push -> when its path was victim-marked.
        self._marked_at = weakref.WeakKeyDictionary()
        self._pushes: Dict[int, _PushTrace] = {}
        self._recalls: Dict[int, _RecallTrace] = {}

    @contextmanager
    def evicting_for(self, cause: str) -> Iterator[None]:
        """Host evictions inside are counted as making room for ``cause``."""
        previous, self.evict_cause = self.evict_cause, cause
        try:
            yield
        finally:
            self.evict_cause = previous

    def gauge(
        self, role: str, *, interval_s: float, read: Callable[[], Dict[str, int]]
    ) -> None:
        """Every ``interval_s``: one ``gauge`` line of what ``read`` returns.
        Unlike the cumulative lines, it prints every field."""
        last = self.last_log[f"gauge_{role}"]
        now = self._clock()
        if now - last[0] < interval_s:
            return
        last[0] = now
        try:
            values = read()
        except Exception:  # noqa: BLE001 - the log must not fail a step
            logger.exception("[dram-offload] gauge failed")
            return
        logger.info(
            "[dram-offload] gauge role=%s %s",
            role,
            " ".join(f"{k}={v}" for k, v in values.items()),
        )

    # ----- prefill: dropped host copies -----------------------------------------

    def note_prefill_host_drop(
        self, node: Any, *, device_stays: bool, pusher: Any
    ) -> None:
        tokens = full_host_tokens(node)
        if not tokens:
            return
        facts = {} if device_stays else pusher.host_drop_facts(node)
        if node in self._held_above:
            facts["held_to_end"] = True
        klass, reason = classify_host_drop(
            device_stays=device_stays, last_skip=self.last_skip, **facts
        )
        self.count_host_drop(
            klass, reason, tokens, victim_marked=is_victim_marked(node)
        )
        if device_stays:
            return
        parent = getattr(node, "parent", None)
        if klass == STORED_ON_DECODE and parent is not None:
            self._held_above.add(parent)
        self._end_copy_life(node, "evicted")

    def count_host_drop(
        self, klass: str, reason: str, tokens: int, *, victim_marked: bool = False
    ) -> None:
        evict = self.evict
        evict[f"{klass}_tokens"] += tokens
        evict[f"{klass}_nodes"] += 1
        if reason:
            evict[f"{klass}_{reason}_tokens"] += tokens
            evict[f"{klass}_{reason}_nodes"] += 1
        if klass == DEVICE_RESIDENT:
            return
        evict["lost_tokens"] += tokens
        evict["lost_nodes"] += 1
        if victim_marked:
            evict["lost_victim_marked_tokens"] += tokens
            evict["lost_victim_marked_nodes"] += 1
        if self.evict_cause != CAUSE_OWN:
            evict[f"lost_for_{self.evict_cause}_tokens"] += tokens
            evict[f"lost_for_{self.evict_cause}_nodes"] += 1

    def note_prefill_device_evict(
        self, node: Any, *, deleted: bool, pusher: Any
    ) -> None:
        """A FULL device copy is released: ``deleted`` with its node (no host
        copy), else demoted to its host copy."""
        tokens = full_device_tokens(node)
        if not tokens:
            return
        what = "device_deleted" if deleted else "device_demoted"
        evict = self.evict
        evict[f"{what}_tokens"] += tokens
        evict[f"{what}_nodes"] += 1
        if node in self._held_above or pusher.held_to_end(node):
            evict[f"{what}_held_tokens"] += tokens
            evict[f"{what}_held_nodes"] += 1
        if is_victim_marked(node):
            evict[f"{what}_victim_marked_tokens"] += tokens
            evict[f"{what}_victim_marked_nodes"] += 1

    # ----- prefill: life of the copy of a stored push -----------------------------

    def note_stored_push(self, leaf: Any) -> None:
        self._marked_at[leaf] = self._clock()

    def note_reaccess(self, nodes: Iterable[Any]) -> None:
        """A request's path runs through ``nodes``: the copies of stored
        pushes among them were used again."""
        for node in nodes:
            self._end_copy_life(node, "reaccessed")

    def _end_copy_life(self, node: Any, how: str) -> None:
        marked_at = self._marked_at.pop(node, None)
        if marked_at is None:
            return
        seconds = max(0.0, self._clock() - marked_at)
        life = self.copy_life
        life[f"{how}_n"] += 1
        life[f"{how}_sum_s"] += int(round(seconds))
        for bound in _LIFE_BUCKETS_S:
            if seconds < bound:
                life[f"{how}_lt{bound}s"] += 1
                return
        life[f"{how}_ge{_LIFE_BUCKETS_S[-1]}s"] += 1

    def marked_copies(self) -> int:
        """Stored pushes whose prefill copy is neither evicted nor used again."""
        return len(self._marked_at)

    # ----- prefill: the pusher's selection ----------------------------------------

    def note_selection(self, skip: Optional[str]) -> None:
        """One selection step: ``skip`` is why it did not run, None if it ran."""
        self.last_skip = skip
        self.skips["steps"] += 1
        if skip is not None:
            self.skips[f"step_{skip}"] += 1

    def note_selection_outcome(self, *, picked: bool, agreed: bool) -> None:
        """A selection step that ran: whether this rank picked a leaf and
        whether every rank picked the same one."""
        if not picked:
            self.skips["step_no_candidate"] += 1
        elif not agreed:
            self.last_skip = SKIP_RANK_DISAGREED
            self.skips[f"step_{SKIP_RANK_DISAGREED}"] += 1

    def note_candidate_skip(self, reason: str) -> None:
        """A tracked leaf the selection passed over in one step."""
        self.skips[f"candidate_{reason}"] += 1

    # ----- prefill: one line per push ---------------------------------------------

    def push_started(
        self,
        seq: int,
        *,
        tail: bool,
        path_tokens: int,
        pushed_tokens: int,
        skipped_tokens: int,
        swa_tokens: int,
        inflight: int,
    ) -> None:
        trace = _PushTrace(
            kind="tail" if tail else "whole",
            path_tokens=path_tokens,
            pushed_tokens=pushed_tokens,
            skipped_tokens=skipped_tokens,
            swa_tokens=swa_tokens,
            started_at=self._clock(),
        )
        self._pushes[seq] = trace
        logger.info(
            "[dram-offload] push-start seq=%d kind=%s path_tokens=%d "
            "pushed_tokens=%d skipped_tokens=%d swa_tokens=%d inflight=%d",
            seq,
            trace.kind,
            path_tokens,
            pushed_tokens,
            skipped_tokens,
            swa_tokens,
            inflight,
        )

    def push_not_sent(self, seq: int) -> None:
        trace = self._pushes.get(seq)
        if trace is not None:
            trace.sent = False

    def push_replied(self, seq: int) -> None:
        """This rank has the decode's answer, or gave up waiting for it."""
        trace = self._pushes.get(seq)
        if trace is not None and trace.replied_at < 0:
            trace.replied_at = self._clock()

    def push_done(
        self,
        seq: int,
        *,
        stored: bool,
        prefix_missing: bool = False,
        no_reply: bool = False,
        local_reply: Optional[bool] = None,
        local_read_ok: Optional[bool] = None,
    ) -> None:
        """The push left its slot: every rank agreed on its outcome."""
        trace = self._pushes.pop(seq, None)
        if trace is None:
            return
        now = self._clock()
        reason = (
            "stored"
            if stored
            else push_decline_reason(
                prefix_missing=prefix_missing,
                no_reply=no_reply,
                sent=trace.sent,
                local_reply=local_reply,
                local_read_ok=local_read_ok,
            )
        )
        logger.info(
            "[dram-offload] push-done seq=%d kind=%s outcome=%s reason=%s "
            "path_tokens=%d pushed_tokens=%d skipped_tokens=%d swa_tokens=%d "
            "reply_s=%s release_s=%s total_s=%s",
            seq,
            trace.kind,
            "stored" if stored else "declined",
            reason,
            trace.path_tokens,
            trace.pushed_tokens,
            trace.skipped_tokens,
            trace.swa_tokens,
            _seconds(trace.started_at, trace.replied_at),
            _seconds(trace.replied_at, now),
            _seconds(trace.started_at, now),
        )

    # ----- prefill: one line per recall -------------------------------------------

    def recall_offer_seen(self, room: int) -> None:
        self._recalls.setdefault(room, _RecallTrace(offered_at=self._clock()))

    def recall_proposed(
        self,
        room: int,
        *,
        offered_tokens: int,
        have_tokens: int = 0,
        device_resident_tokens: int = 0,
    ) -> None:
        trace = self._recalls.get(room)
        if trace is not None:
            trace.offered_tokens = offered_tokens
            trace.have_tokens = have_tokens
            trace.device_resident_tokens = device_resident_tokens

    def recall_asked(self, room: int, *, pulled_tokens: int, swa_tokens: int) -> None:
        trace = self._recalls.get(room)
        if trace is not None:
            trace.pulled_tokens = pulled_tokens
            trace.swa_tokens = swa_tokens
            trace.asked_at = self._clock()

    def recall_ready(self, room: int) -> None:
        trace = self._recalls.get(room)
        if trace is not None and trace.ready_at < 0:
            trace.ready_at = self._clock()

    def recall_read_started(self, room: int) -> None:
        trace = self._recalls.get(room)
        if trace is not None:
            trace.read_at = self._clock()

    def recall_settled(self, room: int) -> None:
        trace = self._recalls.get(room)
        if trace is not None and trace.settled_at < 0:
            trace.settled_at = self._clock()

    def recall_open(self, room: int) -> bool:
        return room in self._recalls

    def recall_done(self, room: int, *, outcome: str, adopted_tokens: int = 0) -> None:
        """The offer's recall ended: ``inserted``, or why nothing was
        inserted. Counted, and logged, once per offer."""
        trace = self._recalls.pop(room, None)
        if trace is None:
            return
        self.recalls[outcome] += 1
        now = self._clock()
        logger.info(
            "[dram-offload] recall-done room=%s outcome=%s offered_tokens=%d "
            "have_tokens=%d pulled_tokens=%d swa_tokens=%d "
            "device_resident_tokens=%d adopted_tokens=%d ask_s=%s ready_s=%s "
            "start_s=%s read_s=%s commit_s=%s total_s=%s",
            room,
            outcome,
            trace.offered_tokens,
            trace.have_tokens,
            trace.pulled_tokens,
            trace.swa_tokens,
            trace.device_resident_tokens,
            adopted_tokens,
            _seconds(trace.offered_at, trace.asked_at),
            _seconds(trace.asked_at, trace.ready_at),
            _seconds(trace.ready_at, trace.read_at),
            _seconds(trace.read_at, trace.settled_at),
            _seconds(trace.settled_at, now),
            _seconds(trace.offered_at, now),
        )

    # ----- decode: dropped landed prefixes ----------------------------------------

    def note_decode_host_drop(self, node: Any, *, device_stays: bool) -> None:
        """The decode's tree holds only what prefills pushed to it, so every
        host copy it drops is a landed prefix: ``evicted_landed`` when the
        copy was the only one, ``reclaimed_duplicate`` when the decode's
        device still holds the node (the host copy of a prefix this decode
        loaded back for a request of its own)."""
        tokens = full_host_tokens(node)
        if not tokens:
            return
        what = "reclaimed_duplicate" if device_stays else "evicted_landed"
        for key in (what, f"{what}_for_{self.evict_cause}"):
            self.landing_evict[f"{key}_tokens"] += tokens
            self.landing_evict[f"{key}_nodes"] += 1
