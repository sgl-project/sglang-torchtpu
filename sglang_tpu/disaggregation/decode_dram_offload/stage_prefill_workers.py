"""Prefill side of the offload under pipeline parallelism: what each stage
votes and what all stages do on a verdict (stage_agreement.py).

Each stage runs one ``StagePushCore`` and one ``StageRecallCore``. They hold
the decisions only; what a decision does to the tree, the host pool and the
wire is behind ``ops`` (stage_prefill_ops.py), so this module has no torch
and its test drives a simulated ring of stages.

Push, per branch:
    every stage proposes its coldest pushable leaf  ->  all proposed the same:
    each locks the path, registers its pages and sends its share to the decode
    rank that hosts its pool  ->  every stage knows its outcome: the branch is
    stored only if no stage failed.

Recall, per request in bootstrap:
    every stage holds the decode's offer of the same length  ->  each checks
    whether its tree lacks the prefix and how much of it its host pool holds;
    if any lacks it, all pull the pages past the shortest held prefix  ->  every
    stage's read settled: all insert the prefix, or none does and the prefill
    computes the prompt.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, Iterable

from sglang_tpu.disaggregation.decode_dram_offload.stage_agreement import (
    Verdict,
    Votes,
)

# Arbitrary, as in prefill_dram_victim_pusher: pushes in flight at once.
MAX_INFLIGHT = 4
# Verdicts repeat for about one loop; this many keys is far more than a loop.
_REMEMBERED = 256


class _Recent:
    """The last keys acted on, so a repeated verdict is applied once."""

    def __init__(self) -> None:
        self._keys: OrderedDict[str, None] = OrderedDict()

    def first_time(self, key: str) -> bool:
        if key in self._keys:
            return False
        self._keys[key] = None
        if len(self._keys) > _REMEMBERED:
            self._keys.popitem(last=False)
        return True


@dataclass
class _Push:
    # This stage could not register or send its share.
    failed_here: bool


class StagePushCore:
    """``ops``:
    pick() -> Optional[(key, leaf)]: this stage's coldest pushable leaf now,
        and a key that is equal on stages that picked the same branch at the
        same length; None when it would not push (not serving, no host
        pressure, nothing pushable).
    still_pushable(leaf) -> bool: from the tree alone.
    begin(leaf, seq) -> bool: lock the path, then register this stage's pages
        and send its share; False if the registration or the send failed.
    outcome(seq) -> Optional[bool]: None until this stage's registration is
        settled and the decode answered or the wait ran out; then whether
        this stage's share was stored.
    finish(seq, stored): unlock; ``stored`` is the same on every stage.
    """

    def __init__(self, ops: Any) -> None:
        self._ops = ops
        self._pushes: Dict[int, _Push] = {}
        self._proposed: OrderedDict[str, Any] = OrderedDict()
        self._begun = _Recent()
        self._next_seq = 1
        self.stats = dict.fromkeys(("started", "stored", "declined", "stale"), 0)

    def has_pushes_in_flight(self) -> bool:
        return bool(self._pushes)

    def votes(self, votes: Votes) -> None:
        if len(self._pushes) < MAX_INFLIGHT:
            picked = self._ops.pick()
            if picked is not None:
                key, leaf = picked
                self._proposed[key] = leaf
                self._proposed.move_to_end(key)
                if len(self._proposed) > _REMEMBERED:
                    self._proposed.popitem(last=False)
                votes.all_of.add(f"push?{key}")
        for seq, push in self._pushes.items():
            outcome = False if push.failed_here else self._ops.outcome(seq)
            if outcome is not None:
                votes.all_of.add(f"push!{seq}")
                if not outcome:
                    votes.any_of.add(f"push-{seq}")

    def settle(self, verdict: Verdict) -> None:
        for seq in sorted(self._pushes):
            if f"push!{seq}" in verdict.all_of:
                stored = f"push-{seq}" not in verdict.any_of
                del self._pushes[seq]
                self.stats["stored" if stored else "declined"] += 1
                self._ops.finish(seq, stored)
        for name in sorted(verdict.all_of):
            if not name.startswith("push?") or not self._begun.first_time(name):
                continue
            # Every stage cast this key, so every stage holds its leaf.
            leaf = self._proposed.pop(name[5:], None)
            if (
                leaf is None
                or len(self._pushes) >= MAX_INFLIGHT
                or not self._ops.still_pushable(leaf)
            ):
                self.stats["stale"] += 1
                continue
            seq = self._next_seq
            self._next_seq += 1
            self.stats["started"] += 1
            self._pushes[seq] = _Push(failed_here=not self._ops.begin(leaf, seq))


@dataclass
class _Recall:
    pages: int
    # "eval": each stage says whether it lacks the prefix. "pull": reading.
    phase: str
    lacks_here: bool = False
    # Pages of the prefix this stage holds in host RAM, from its start.
    held_here: int = 0
    # Pages read once pulling: the offer past the prefix every stage holds.
    pull_pages: int = 0
    failed_here: bool = False


class StageRecallCore:
    """``ops``:
    offer(room) -> int: pages the decode offered this stage for the room, 0
        if none arrived (yet).
    lacks(room, pages) -> bool: whether this stage's tree does not hold the
        offered prefix; from the tree alone.
    held(room, pages, lacks) -> int: pages of the offered prefix, from its
        start, this stage holds in host RAM; from the tree alone.
    start(room, pages, first_page) -> bool: keep this stage's own prefix
        [0, first_page), reserve host pages for the rest and ask the hosting
        decode rank for this stage's share of them; False if it could not
        (also when it no longer holds that prefix).
    outcome(room) -> Optional[bool]: None until this stage's read settled or
        was refused; then whether the pages arrived. Drives the read.
    commit(room): insert the read prefix into the tree and pin it for the
        request. abandon(room): give the reserved pages back.
    resolve(room): the room may leave bootstrap.
    """

    def __init__(self, ops: Any, *, max_inflight_pages: int) -> None:
        self._ops = ops
        self._max_inflight_pages = max_inflight_pages
        self._recalls: Dict[int, _Recall] = {}
        self._done = _Recent()
        self.stats = dict.fromkeys(
            (
                "offers",
                "pulls",
                "pulled_pages",
                "kept_pages",
                "held",
                "over_budget",
                "failed",
            ),
            0,
        )

    def has_recalls_in_flight(self) -> bool:
        return any(recall.phase == "pull" for recall in self._recalls.values())

    def _inflight_pages(self) -> int:
        return sum(r.pull_pages for r in self._recalls.values() if r.phase == "pull")

    def votes(self, votes: Votes, rooms: Iterable[int]) -> None:
        for room in rooms:
            if room not in self._recalls:
                pages = self._ops.offer(room)
                if pages:
                    votes.all_of.add(f"recall?{room}:{pages}")
        for room, recall in self._recalls.items():
            if recall.phase == "eval":
                votes.all_of.add(f"recall={room}")
                if recall.lacks_here:
                    votes.any_of.add(f"recall+{room}")
                # Every stage reads the same pages: the smallest of these.
                votes.any_of.add(f"recall@{room}:{recall.held_here}")
                continue
            outcome = False if recall.failed_here else self._ops.outcome(room)
            if outcome is not None:
                votes.all_of.add(f"recall!{room}")
                if not outcome:
                    votes.any_of.add(f"recall-{room}")

    def settle(self, verdict: Verdict) -> None:
        for room in sorted(self._recalls):
            recall = self._recalls[room]
            if recall.phase == "eval" and f"recall={room}" in verdict.all_of:
                self._decide_pull(
                    room,
                    recall,
                    f"recall+{room}" in verdict.any_of,
                    self._agreed_first_page(room, recall, verdict),
                )
            elif recall.phase == "pull" and f"recall!{room}" in verdict.all_of:
                del self._recalls[room]
                if f"recall-{room}" in verdict.any_of:
                    self.stats["failed"] += 1
                    self._ops.abandon(room)
                else:
                    self.stats["pulls"] += 1
                    self.stats["pulled_pages"] += recall.pull_pages
                    self.stats["kept_pages"] += recall.pages - recall.pull_pages
                    self._ops.commit(room)
                self._ops.resolve(room)
        for name in sorted(verdict.all_of):
            if not name.startswith("recall?") or not self._done.first_time(name):
                continue
            room, pages = (int(x) for x in name[7:].split(":"))
            if room in self._recalls:
                continue
            self.stats["offers"] += 1
            lacks = bool(self._ops.lacks(room, pages))
            self._recalls[room] = _Recall(
                pages=pages,
                phase="eval",
                lacks_here=lacks,
                held_here=int(self._ops.held(room, pages, lacks)),
            )

    @staticmethod
    def _agreed_first_page(room: int, recall: _Recall, verdict: Verdict) -> int:
        """The first page all stages read: the shortest host prefix any stage
        reported. A stage that holds more reads pages it has; its insert frees
        those."""
        prefix = f"recall@{room}:"
        held = [
            int(name[len(prefix) :])
            for name in verdict.any_of
            if name.startswith(prefix)
        ]
        return max(0, min([*held, recall.pages - 1])) if held else 0

    def _decide_pull(
        self, room: int, recall: _Recall, lacking: bool, first_page: int = 0
    ) -> None:
        pull_pages = recall.pages - first_page
        if not lacking:
            self.stats["held"] += 1
        elif self._inflight_pages() + pull_pages > self._max_inflight_pages:
            self.stats["over_budget"] += 1
        else:
            recall.phase = "pull"
            recall.pull_pages = pull_pages
            recall.failed_here = not self._ops.start(room, recall.pages, first_page)
            return
        del self._recalls[room]
        self._ops.resolve(room)

    def open_rooms(self) -> Iterable[int]:
        return list(self._recalls)


class StagePrefillWorkers:
    """One stage's two workers behind the two calls the hooks make."""

    def __init__(self, push: StagePushCore, recall: StageRecallCore) -> None:
        self.push = push
        self.recall = recall

    def cast(self, rooms: Iterable[int]) -> Votes:
        votes = Votes()
        self.recall.votes(votes, rooms)
        self.push.votes(votes)
        return votes

    def apply(self, verdict: Verdict) -> None:
        self.recall.settle(verdict)
        self.push.settle(verdict)

    def busy(self) -> bool:
        return self.push.has_pushes_in_flight() or self.recall.has_recalls_in_flight()

    def counters(self) -> Dict[str, int]:
        return {
            **{f"push_{k}": v for k, v in self.push.stats.items()},
            **{f"recall_{k}": v for k, v in self.recall.stats.items()},
        }
