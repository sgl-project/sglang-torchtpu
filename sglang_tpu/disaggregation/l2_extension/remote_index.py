"""The prefill's index of its pages in decode DRAM.

Every page is keyed by a hash chain over the path's tokens: page ``i``'s hash
covers pages ``0..i`` and the request's cache namespace (``extra_key``,
``cache_salt``), so equal hashes mean equal KV at the same position. A
segment is one spilled radix node's run of pages, stored on one decode in
slots of this prefill's share there, with the sliding window that ends at the
segment's end on a hybrid model. A lookup walks a prompt's hashes past what is
local and stops at the deepest segment end it can resume from.

The index is replicated: every rank applies the same updates in the same
order (outcomes the ranks agreed on), so a lookup gives the same plan on each.
Slot ids are relative to the share; each rank adds its own share's base.
"""

from __future__ import annotations

import collections
import hashlib
from array import array
from typing import Dict, List, Optional, Sequence, Tuple

import msgspec

_HASH_BYTES = 16


def chain_root(extra_key: Optional[str], cache_salt: Optional[str]) -> int:
    """The hash a path's first page chains from."""
    payload = msgspec.msgpack.encode((extra_key, cache_salt))
    return int.from_bytes(
        hashlib.blake2b(payload, digest_size=_HASH_BYTES).digest(), "little"
    )


def chain_hashes(
    tokens: Sequence[int], *, page_size: int, start: int
) -> Tuple[List[int], int]:
    """The hash of each whole page of ``tokens``, chained from ``start``; and
    the last hash (``start`` for no page)."""
    hashes = []
    h = start
    for lo in range(0, len(tokens) - page_size + 1, page_size):
        page = array("q", tokens[lo : lo + page_size]).tobytes()
        h = int.from_bytes(
            hashlib.blake2b(
                h.to_bytes(_HASH_BYTES, "little") + page, digest_size=_HASH_BYTES
            ).digest(),
            "little",
        )
        hashes.append(h)
    return hashes, h


class Segment(msgspec.Struct):
    """One spilled run of pages on one decode."""

    decode: int
    # Path page index of the first page, and the hash of each page.
    first_page: int
    hashes: List[int]
    # Share-relative slots of the pages, and of the window that ends at the
    # segment's end ([] when none was spilled).
    slots: List[int]
    swa_slots: List[int]
    # Opaque page metadata (host_page_metadata.py), restored on a fill.
    metadata: List[bytes]
    swa_metadata: List[bytes]
    # Pages still indexed to this segment; its slots are freed at zero.
    live: int = 0
    # Fills reading the slots now: never evicted then.
    pins: int = 0
    filled: bool = False

    @property
    def end_page(self) -> int:
        return self.first_page + len(self.hashes)


class FillPlan(msgspec.Struct, frozen=True):
    """Where pages [first_page, end_page) of a prompt live on one decode, and
    the window that ends at end_page."""

    decode: int
    first_page: int
    end_page: int
    slots: List[int]
    swa_slots: List[int]
    metadata: List[bytes]
    swa_metadata: List[bytes]
    segments: List[Segment]


class _Share:
    """This prefill's slots on one decode: free lists and segments in least
    recently used order. ``generation`` tells shares of one decode apart."""

    def __init__(self, num_pages: int, swa_num_pages: int, generation: int) -> None:
        self.generation = generation
        self.num_pages = num_pages
        self.swa_num_pages = swa_num_pages
        self.free = list(range(num_pages))
        self.swa_free = list(range(swa_num_pages))
        self.segments: collections.OrderedDict[int, Segment] = collections.OrderedDict()

    def used(self) -> int:
        return self.num_pages - len(self.free)


class RemoteIndex:
    def __init__(self, *, window_pages: int) -> None:
        # Pages of the window a hybrid model resumes with; 0 on other models.
        self._window_pages = window_pages
        self._pages: Dict[int, Tuple[Segment, int]] = {}
        self._shares: Dict[int, _Share] = {}
        self._generations = 0
        self.stats = dict.fromkeys(
            ("remote_evicted_segments", "never_filled_segments", "dropped_segments"),
            0,
        )

    # ----- decodes ------------------------------------------------------------

    def decodes(self) -> List[int]:
        return list(self._shares)

    def add_decode(self, decode: int, *, num_pages: int, swa_num_pages: int) -> None:
        self._generations += 1
        self._shares[decode] = _Share(num_pages, swa_num_pages, self._generations)

    def drop_decode(self, decode: int) -> int:
        """Forget everything stored on ``decode``; returns its segments."""
        share = self._shares.pop(decode, None)
        if share is None:
            return 0
        for segment in share.segments.values():
            self._unindex(segment)
        self.stats["dropped_segments"] += len(share.segments)
        return len(share.segments)

    def share_id(self, decode: int) -> Optional[int]:
        """Generation of this prefill's current share on ``decode``, never
        reused: slots of an older share must not be freed into a newer one."""
        share = self._shares.get(decode)
        return None if share is None else share.generation

    def clear_segments(self, decode: int) -> None:
        """Forget every segment on ``decode`` and free its slots; slots held
        outside the index (spills in flight, quarantine) stay out."""
        share = self._shares[decode]
        for segment in list(share.segments.values()):
            self._unindex(segment)

    def free_pages(self, decode: int) -> Tuple[int, int]:
        share = self._shares[decode]
        return len(share.free), len(share.swa_free)

    def used_pages(self, decode: int) -> int:
        return self._shares[decode].used()

    def num_segments(self) -> int:
        return sum(len(share.segments) for share in self._shares.values())

    # ----- slots ----------------------------------------------------------------

    def alloc(
        self, decode: int, pages: int, swa_pages: int
    ) -> Optional[Tuple[List[int], List[int]]]:
        """Slots for a new segment, evicting the share's least recently used
        segments as needed; None if even that cannot make room."""
        share = self._shares[decode]
        if pages > share.num_pages or swa_pages > share.swa_num_pages:
            return None
        for segment in list(share.segments.values()):
            if len(share.free) >= pages and len(share.swa_free) >= swa_pages:
                break
            if segment.pins == 0:
                self.stats["remote_evicted_segments"] += 1
                self.stats["never_filled_segments"] += int(not segment.filled)
                self._unindex(segment)
        if len(share.free) < pages or len(share.swa_free) < swa_pages:
            return None
        slots, share.free = share.free[:pages], share.free[pages:]
        swa_slots, share.swa_free = (
            share.swa_free[:swa_pages],
            share.swa_free[swa_pages:],
        )
        return slots, swa_slots

    def free(self, decode: int, slots: List[int], swa_slots: List[int]) -> None:
        share = self._shares.get(decode)
        if share is not None:
            share.free.extend(slots)
            share.swa_free.extend(swa_slots)

    # ----- segments ---------------------------------------------------------------

    def commit(self, segment: Segment) -> None:
        """Index a spilled segment; its pages win over older copies."""
        share = self._shares.get(segment.decode)
        if share is None:
            # The decode left while the spill was in flight.
            return
        for offset, h in enumerate(segment.hashes):
            old = self._pages.get(h)
            if old is not None:
                self._release_page(old[0])
            self._pages[h] = (segment, offset)
            segment.live += 1
        share.segments[id(segment)] = segment

    def contains(self, hashes: Sequence[int]) -> bool:
        return all(h in self._pages for h in hashes)

    def resumes_at(self, end_hash: int) -> bool:
        """Whether a prompt can resume where the page ``end_hash`` ends: a
        segment ends there, with its window on a hybrid model."""
        entry = self._pages.get(end_hash)
        if entry is None:
            return False
        if not self._window_pages:
            return True
        segment, offset = entry
        return offset == len(segment.hashes) - 1 and len(segment.swa_slots) == min(
            segment.end_page, self._window_pages
        )

    def decode_of(self, page_hash: int) -> int:
        """The decode holding the page; 0 if none does."""
        entry = self._pages.get(page_hash)
        return 0 if entry is None else entry[0].decode

    def touch(self, segments: Sequence[Segment]) -> None:
        for segment in segments:
            share = self._shares.get(segment.decode)
            if share is not None and id(segment) in share.segments:
                share.segments.move_to_end(id(segment))

    def drop_segments(self, segments: Sequence[Segment]) -> None:
        """Forget segments whose pages are local again: the tier is exclusive.
        Whole segments go, since the part of one before a fill's first page
        is local too and could not be resumed from on its own."""
        for segment in segments:
            self._unindex(segment)

    def _release_page(self, segment: Segment) -> None:
        segment.live -= 1
        if segment.live == 0:
            share = self._shares.get(segment.decode)
            if share is not None and share.segments.pop(id(segment), None) is not None:
                share.free.extend(segment.slots)
                share.swa_free.extend(segment.swa_slots)

    def _unindex(self, segment: Segment) -> None:
        for h in segment.hashes:
            entry = self._pages.get(h)
            if entry is not None and entry[0] is segment:
                del self._pages[h]
                segment.live -= 1
        share = self._shares.get(segment.decode)
        if share is not None and share.segments.pop(id(segment), None) is not None:
            share.free.extend(segment.slots)
            share.swa_free.extend(segment.swa_slots)

    # ----- lookup -----------------------------------------------------------------

    def lookup(
        self, hashes: Sequence[int], *, first_page: int, min_end_page: int
    ) -> Optional[FillPlan]:
        """Where pages [first_page, R) of a prompt whose page hashes are
        ``hashes`` live, for the deepest R >= ``min_end_page`` that is a
        resume point: a segment end with its window on a hybrid model, any
        page on another. All of [first_page, R) must be on one decode."""
        entries = []
        decode = None
        for h in hashes[first_page:]:
            entry = self._pages.get(h)
            if entry is None or (decode is not None and entry[0].decode != decode):
                break
            decode = entry[0].decode
            entries.append(entry)
        end = first_page + len(entries)
        while end >= max(min_end_page, first_page + 1):
            segment, offset = entries[end - first_page - 1]
            resumable = not self._window_pages or (
                offset == len(segment.hashes) - 1
                and len(segment.swa_slots) == min(end, self._window_pages)
            )
            if resumable:
                return self._plan(entries[: end - first_page], first_page, end)
            end -= 1
        return None

    def _plan(self, entries, first_page: int, end: int) -> FillPlan:
        last = entries[-1][0]
        segments = []
        for segment, _ in entries:
            if not segments or segments[-1] is not segment:
                segments.append(segment)
        return FillPlan(
            decode=last.decode,
            first_page=first_page,
            end_page=end,
            slots=[segment.slots[offset] for segment, offset in entries],
            swa_slots=list(last.swa_slots) if self._window_pages else [],
            metadata=_rows([segment.metadata, offset] for segment, offset in entries),
            swa_metadata=list(last.swa_metadata) if self._window_pages else [],
            segments=segments,
        )


def _rows(entries) -> List[bytes]:
    """Each page's metadata row; [] when no page has one."""
    rows = [metadata[offset] if metadata else b"" for metadata, offset in entries]
    return rows if any(rows) else []
