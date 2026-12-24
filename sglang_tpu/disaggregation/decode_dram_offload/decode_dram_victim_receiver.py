"""Decode side of the push: land the branches prefills offload to this decode.

The decode does not cache the requests it serves; its radix tree holds only
the sessions prefills push to it. Every ``_CADENCE`` scheduler iterations its
ranks agree on the offers all of them received, allocate host pages and start
host reads. Once every rank's read settled, the session is inserted as a
host-only path and the prefill is told whether it was stored (VICTIM_ACK).

A tail push (VICTIM_TAIL_PUSH) leaves out a prefix this decode is known to
hold. Its ranks then agree that each still holds it, host-lock it for the read
and read only the pushed pages; a prefix any rank lost declines the push.
"""

from __future__ import annotations

import logging
import time
from array import array
from typing import Any, Callable, Dict, List, Optional, Tuple

import msgspec
import torch
import torch.distributed as dist

from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang_tpu.disaggregation.decode_dram_offload.prefill_dram_victim_pusher import (
    MAX_INFLIGHT,
    log_offload_stats,
    victim_transfer_id,
)
from sglang_tpu.disaggregation.decode_dram_offload.radix_host_ops import (
    host_backed_prefix,
    host_page_ids,
    insert_host_prefix,
    lock_host_path,
    unlock_host_path,
)
from sglang_tpu.disaggregation.decode_dram_offload.rank_lockstep import (
    DramOffloadWorkerContext,
    alloc_host_pages_agreed,
    push_manifest,
)
from sglang_tpu.envs import envs as tpu_envs

logger = logging.getLogger(__name__)

# Decode iterations between victim-landing agreement rounds. At ~10-20ms per
# decode step, 64 steps is ~0.6-1.3s — well within the 60s push ACK timeout and
# 15s unagreed timeout, while cutting steady-state Gloo all-reduce frequency 4x.
# An unagreed push is dropped only once it has waited past both
# ``_MAX_UNAGREED_ROUNDS`` rounds and ``_MAX_UNAGREED_S`` seconds: a PP prefill
# delivers its stages staggered across pipeline wave latencies (0.5-5s), which
# outlasts 8 idle decode rounds (~0.1s).
_CADENCE = 64
_MAX_UNAGREED_ROUNDS = 8
_MAX_UNAGREED_S = 15.0


def _landing_cadence() -> int:
    raw = tpu_envs.SGLANG_TPU_DRAM_OFFLOAD_DECODE_LANDING_CADENCE.get()
    return _CADENCE if raw is None else max(1, raw)


def _max_inflight() -> int:
    raw = tpu_envs.SGLANG_TPU_DRAM_OFFLOAD_MAX_INFLIGHT.get()
    return MAX_INFLIGHT if raw is None else max(1, raw)


_STAGE_FULL = 0
_STAGE_SWA = 1
_STAGE_DRAFT_SWA = 2
_STAGE_DONE = 3


class _DramLanding(msgspec.Struct):
    push: Any
    indices: Any
    # Host pages reserved for the window of a hybrid model.
    swa_indices: Any = None
    # The native reads that started for the current stage, into ``indices`` or
    # ``swa_indices``. Stages advance sequentially (Full -> SWA -> DRAFT_SWA)
    # so Decode never fires 3 concurrent host-pool TCP bursts at once.
    read_ids: List[str] = msgspec.field(default_factory=list)
    stage: int = _STAGE_FULL
    # A rank's read did not start: the pages wait for the reads that did,
    # then are freed.
    failed: bool = False
    # A tail push: this decode's host indices of the prefix it leaves out, and
    # the host locks that keep that prefix until the landing settles.
    reused: Any = None
    locks: List[Any] = msgspec.field(default_factory=list)
    # Listener-prebuilt array('q') of push.tokens so MainThread never converts
    # 100k-600k Python ints during victim admit or finish.
    token_array: Any = None


class DecodeDramVictimReceiver:
    """Lands the sessions prefills push into this decode's host pool."""

    def __init__(
        self,
        ctx: DramOffloadWorkerContext,
        *,
        unagreed_timeout_s: float = _MAX_UNAGREED_S,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._channel = ctx.channel
        self._cache = ctx.cache
        self._page_size = ctx.page_size
        self._host_pool = ctx.host_pool
        self._swa_host_pool = ctx.swa_host_pool
        self._window_tokens = ctx.window_tokens
        self._lockstep = ctx.lockstep
        self._unagreed_timeout_s = float(unagreed_timeout_s)
        self._monotonic = monotonic
        self._iterations = 0
        self._rounds = 0
        # (round, monotonic_s) a received push was first seen at, by (prefill, seq).
        self._first_seen: Dict[Tuple[str, int], Tuple[int, float]] = {}
        # Cached agreement manifest per received push (avoids rehashing up to
        # 1M tokens every _CADENCE decode iterations during PP arrival skew).
        self._manifests: Dict[Tuple[str, int], Tuple[Any, ...]] = {}
        self._landings: Dict[Tuple[str, int], _DramLanding] = {}
        self.stats = dict.fromkeys(
            (
                "received",
                "granted",
                "no_room",
                "landed",
                "landed_tokens",
                "reused_tokens",
                "prefix_missing",
                "failed",
                "dropped",
            ),
            0,
        )
        self._last_log = [0.0]

    def has_host_landings(self) -> bool:
        return bool(self._landings)

    def release_all(self) -> None:
        """Before a cache reset, which core issues only on an idle engine: no
        landing may be in flight."""
        if self._landings:
            raise RuntimeError("victim pushes are landing; the engine is not idle")
        self._first_seen.clear()
        self._manifests.clear()
        self._channel.clear_host_metadata()

    @staticmethod
    def _phase_offsets(cadence: int) -> Tuple[int, int, int]:
        """Return ``(stage_cadence, admit_phase, finish_phase)`` for ``cadence``.

        When ``cadence > 8`` (e.g. default 64 or 16), place ``victim_admit`` at
        ``cadence - 6`` (mod 4 == 2, mod 8 == 2) and ``victim_finish`` at ``6``
        (mod 4 == 2, mod 8 == 6). Both stay completely off Decode's 4-step
        polling/prealloc/unpin slots (mod 4 == 0, 1, 3) and never collide with
        each other while still cleaning up failed-to-start landings within one
        cadence window.
        """
        stage_cadence = min(cadence, 8)
        if cadence > 8:
            return stage_cadence, cadence - 6, 6
        return stage_cadence, 0, 0

    def will_act_next_step(self) -> bool:
        """Deterministic TP-lockstep prediction of whether the next ``advance``
        call will run ``_admit_agreed_pushes`` or ``finish_agreed_landings``."""
        next_iter = self._iterations + 1
        cadence = _landing_cadence()
        stage_cadence, admit_phase, finish_phase = self._phase_offsets(cadence)
        if next_iter % cadence == admit_phase:
            return True
        return bool(self._landings) and (next_iter % stage_cadence == finish_phase)

    def advance(self) -> None:
        """Every decode iteration, every rank; acts once per landing cadence."""
        self._iterations += 1
        cadence = _landing_cadence()
        stage_cadence, admit_phase, finish_phase = self._phase_offsets(cadence)
        if self._iterations % cadence != admit_phase:
            # While a staged landing is in flight (lockstep identical across all
            # ranks), advance Full -> SWA -> DRAFT_SWA on a shorter cadence so
            # sequential staging does not add multi-second idle waits.
            if self._landings and self._iterations % stage_cadence == finish_phase:
                self.finish_agreed_landings(max_finish=1)
            return
        self._rounds += 1
        self._admit_agreed_pushes(max_admit=1)
        # When cadence <= stage_cadence and admit/finish share phase 0 (tiny
        # cadences < 8), run finish on the admit step; otherwise staggered
        # off-cadence ticks already advance and finish landings without stacking
        # admit + finish Gloo barriers and radix writes in the same decode step.
        if cadence <= stage_cadence and admit_phase == finish_phase:
            self.finish_agreed_landings(max_finish=1)
        log_offload_stats(self.stats, "landing", self._last_log)

    def _admit_agreed_pushes(self, *, max_admit: Optional[int] = None) -> None:
        received = {
            key: push
            for key, push in self._channel.received_pushes().items()
            if key not in self._landings
        }
        now = self._monotonic()
        # Prune local tracking for any key already removed outside this round.
        for key in list(self._first_seen):
            if key not in received:
                self._first_seen.pop(key, None)
                self._manifests.pop(key, None)
        for key in received:
            if key not in self._first_seen:
                self._first_seen[key] = (self._rounds, now)
                self.stats["received"] += 1
        # A victim push can reach consensus only when every decode rank holds
        # at least one pending push. Voting with an int64 MIN gate
        # (``lockstep.all``) instead of MAX avoids an expensive
        # ``dist.all_gather_object`` across PP arrival skew, while still
        # expiring orphaned local pushes past their deadline.
        if not self._lockstep.all(bool(received)):
            self._expire_unagreed_pushes(now)
            return
        precomputed_fn = getattr(self._channel, "precomputed_push_manifest", None)
        manifests: Dict[Tuple[Any, ...], Tuple[str, int]] = {}
        for key, push in received.items():
            manifest = self._manifests.get(key)
            if manifest is None:
                if callable(precomputed_fn):
                    candidate = precomputed_fn(key)
                    # Guard against unittest MagicMock channels returning mocks.
                    if isinstance(candidate, tuple):
                        manifest = candidate
                if manifest is None:
                    manifest = (
                        *key,
                        *push_manifest(
                            push.tokens,
                            push.extra_key,
                            push.cache_salt,
                            len(push.blocks),
                            len(push.swa_blocks),
                            push.first_page,
                        ),
                    )
                self._manifests[key] = manifest
            manifests[manifest] = key
        common = self._lockstep.common_to_all_ranks(list(manifests))
        if max_admit is not None and len(common) > max_admit:
            # Refresh first-seen timestamps for deferred agreed pushes so they
            # wait cleanly for the next cadence round instead of expiring while
            # paced behind earlier admissions.
            for deferred_manifest in common[max_admit:]:
                self._first_seen[manifests[deferred_manifest]] = (self._rounds, now)
            common = common[:max_admit]
        precomputed_tokens_fn = getattr(
            self._channel, "precomputed_push_token_array", None
        )
        for manifest in common:
            key = manifests[manifest]
            token_array = None
            if callable(precomputed_tokens_fn):
                candidate = precomputed_tokens_fn(key)
                if isinstance(candidate, array) and candidate.typecode == "q":
                    token_array = candidate
            push = self._channel.take_push(key)
            self._first_seen.pop(key, None)
            self._manifests.pop(key, None)
            outcome = (
                "no_room"
                if len(self._landings) >= _max_inflight()
                else self._reserve_host_pages_and_read(
                    key, push, token_array=token_array
                )
            )
            if outcome != "granted":
                self.stats[outcome] += 1
                self._ack_prefill(
                    push, stored=False, prefix_missing=outcome == "prefix_missing"
                )
        self._expire_unagreed_pushes(now)

    def _expire_unagreed_pushes(self, now: float) -> None:
        for key, (first_round, first_at) in list(self._first_seen.items()):
            if (
                self._rounds - first_round > _MAX_UNAGREED_ROUNDS
                and now - first_at >= self._unagreed_timeout_s
            ):
                self._first_seen.pop(key)
                self._manifests.pop(key, None)
                if self._channel.take_push(key) is not None:
                    self.stats["dropped"] += 1
                    logger.warning(
                        "[dram-offload] landing dropped unagreed push %s after "
                        "%d rounds (%.1fs)",
                        key,
                        self._rounds - first_round,
                        now - first_at,
                    )

    def _ack_prefill(
        self, push: Any, *, stored: bool, prefix_missing: bool = False
    ) -> None:
        self._channel.send_victim_ack(
            endpoint=push.ack_endpoint,
            seq=push.seq,
            stored=stored,
            prefix_missing=prefix_missing,
        )

    def _held_prefix(
        self, push: Any, token_array: Optional[array] = None
    ) -> Optional[Tuple[Any, torch.Tensor]]:
        """For a tail push, (the last node of the prefix it leaves out, this
        rank's host indices of that prefix) once every rank holds it, else
        None. The prefix usually ends inside a node; matching splits it there
        on every rank alike, as the agreed pushes run in the same order."""
        reused_tokens = push.first_page * self._page_size
        if token_array is not None:
            key = RadixKey(
                token_array,
                extra_key=push.extra_key,
                limit=reused_tokens,
                cache_salt=push.cache_salt,
            )
        else:
            key = RadixKey(
                array("q", push.tokens[:reused_tokens]),
                extra_key=push.extra_key,
                cache_salt=push.cache_salt,
            )
        self._cache.match_prefix(MatchPrefixParams(key=key))
        node, have, indices = host_backed_prefix(
            self._cache, key, reused_tokens, self._page_size
        )
        if not self._lockstep.all(have >= reused_tokens):
            return None
        return node, torch.cat(indices)[:reused_tokens]

    def _reserve_host_pages_and_read(
        self,
        key: Tuple[str, int],
        push: Any,
        *,
        token_array: Optional[array] = None,
    ) -> str:
        """Reserve host pages for the push's full KV and, on a hybrid model,
        its window, then start the native reads into them. A tail push first
        host-locks the prefix it leaves out, so making room cannot evict it.
        Returns "granted", "no_room" or "prefix_missing"."""
        reused, locks = None, []
        if push.first_page:
            held = self._held_prefix(push, token_array=token_array)
            if held is None:
                return "prefix_missing"
            node, reused = held
            locks = lock_host_path(self._cache, node)
        num_tokens = len(push.tokens) - (0 if reused is None else len(reused))
        swa_tokens = len(push.swa_blocks) * self._page_size
        self._make_host_room(num_tokens, swa_tokens)
        allocated = alloc_host_pages_agreed(
            lockstep=self._lockstep,
            pools=[(self._host_pool, num_tokens), (self._swa_host_pool, swa_tokens)],
        )
        if allocated is None:
            unlock_host_path(self._cache, locks)
            return "no_room"
        indices, swa_indices = allocated
        landing = _DramLanding(
            push=push,
            indices=indices,
            swa_indices=swa_indices,
            reused=reused,
            locks=locks,
            token_array=token_array,
        )
        has_draft_swa = getattr(self._channel, "has_draft_swa", False) is True
        draft_addr = getattr(push, "draft_swa_address", "")
        draft_ok = (
            not push.swa_blocks
            or (has_draft_swa and bool(draft_addr))
            or (not has_draft_swa and not draft_addr)
        )
        # Stage pool reads sequentially (Full -> SWA -> DRAFT_SWA) to prevent
        # concurrent multi-pool host TCP bursts from stalling Decode result-copy.
        if push.blocks:
            landing.stage = _STAGE_FULL
            started = draft_ok and self._start_full_read(landing)
        elif push.swa_blocks:
            landing.stage = _STAGE_SWA
            started = draft_ok and self._start_window_read(landing)
        else:
            landing.stage = _STAGE_DONE
            started = draft_ok
        # A rank whose read started cannot release its live destination, so
        # all ranks keep their allocations until the started reads settle.
        landing.failed = not self._lockstep.all(started)
        self._landings[key] = landing
        self.stats["granted"] += 1
        return "granted"

    def _make_host_room(self, num_tokens: int, swa_tokens: int) -> None:
        """Evict until every rank has room for the push in each host pool. The
        manifest agreement made the push's tokens and blocks the same on every
        rank; collective maxima find the room any rank is short of."""
        pool, swa_pool = self._host_pool, self._swa_host_pool
        short, swa_short = self._lockstep.reduce(
            [
                [
                    max(0, num_tokens - pool.available_size()),
                    max(0, swa_tokens - swa_pool.available_size()) if swa_tokens else 0,
                ]
            ],
            dist.ReduceOp.MAX,
        )[0]
        if short:
            self._cache.evict_host(short, ComponentType.FULL)
            if swa_short:
                # Removing a full host leaf also frees its SWA pages. Recheck
                # every rank before evicting additional windows.
                swa_short = self._lockstep.reduce(
                    [[max(0, swa_tokens - swa_pool.available_size())]],
                    dist.ReduceOp.MAX,
                )[0][0]
        if swa_short:
            self._cache.evict_host(swa_short, ComponentType.SWA)

    def _start_full_read(self, landing: _DramLanding) -> bool:
        """Read the pushed full pages into the landing's full pages."""
        push = landing.push
        read_id = victim_transfer_id(push.prefill, push.seq)
        started = self._channel.start_host_read(
            read_id,
            push.uuid,
            push.address,
            list(push.blocks),
            host_page_ids(self._host_pool, landing.indices),
        )
        if started:
            landing.read_ids.append(read_id)
        return started

    def _start_window_read(self, landing: _DramLanding) -> bool:
        """Read the pushed window pages into the landing's SWA pages; the
        prefill registered them under the push's UUID on its SWA pool."""
        push = landing.push
        read_id = victim_transfer_id(push.prefill, push.seq, swa=True)
        started = self._channel.start_host_read(
            read_id,
            push.uuid,
            push.swa_address,
            list(push.swa_blocks),
            host_page_ids(self._swa_host_pool, landing.swa_indices),
            swa=True,
        )
        if started:
            landing.read_ids.append(read_id)
        return started

    def _start_draft_window_read(self, landing: _DramLanding) -> bool:
        """Read the pushed windowed draft sidecar pages into the landing's
        DRAFT_SWA host pool (sharing page ids with SWA)."""
        push = landing.push
        read_id = victim_transfer_id(push.prefill, push.seq, draft_swa=True)
        started = self._channel.start_host_read(
            read_id,
            push.uuid,
            push.draft_swa_address,
            list(push.swa_blocks),
            host_page_ids(self._swa_host_pool, landing.swa_indices),
            draft_swa=True,
        )
        if started:
            landing.read_ids.append(read_id)
        return started

    def finish_agreed_landings(self, *, max_finish: Optional[int] = None) -> None:
        """Insert, or free, the landings whose read settled on every rank, and
        tell the prefill; a paused engine's tick calls this alone."""
        if not self._landings:
            return
        self._channel.drain_host_reads()
        has_draft_swa = getattr(self._channel, "has_draft_swa", False) is True
        keys = sorted(self._landings)
        rows = []
        for key in keys:
            landing = self._landings[key]
            received = self._channel.poll_host_reads(landing.read_ids)
            rows.append(
                [
                    int(received is not None),
                    int(received is True and not landing.failed),
                    int(not has_draft_swa),
                ]
            )
        agreed = self._lockstep.reduce(rows, dist.ReduceOp.MIN)
        finished = 0
        for key, (settled, received, no_rank_has_draft_swa) in zip(keys, agreed):
            if not settled:
                continue
            landing = self._landings[key]
            any_has_draft_swa = no_rank_has_draft_swa == 0
            if received and landing.stage == _STAGE_FULL and landing.push.swa_blocks:
                self._channel.forget_host_reads(landing.read_ids)
                landing.read_ids.clear()
                landing.stage = _STAGE_SWA
                started = self._start_window_read(landing)
                landing.failed = not self._lockstep.all(started)
                continue
            if (
                received
                and landing.stage == _STAGE_SWA
                and landing.push.swa_blocks
                and any_has_draft_swa
            ):
                self._channel.forget_host_reads(landing.read_ids)
                landing.read_ids.clear()
                landing.stage = _STAGE_DRAFT_SWA
                started = (not has_draft_swa) or self._start_draft_window_read(landing)
                landing.failed = not self._lockstep.all(started)
                continue
            if max_finish is not None and finished >= max_finish:
                break
            finished += 1
            landing = self._landings.pop(key)
            self._channel.forget_host_reads(landing.read_ids)
            if received:
                # KV has settled; metadata is committed before the tree makes
                # these pages available to a subsequent prefix offer.
                restored = False
                try:
                    self._channel.restore_host_metadata(
                        host_page_ids(self._host_pool, landing.indices),
                        landing.push.page_metadata,
                    )
                    self._channel.restore_host_metadata(
                        host_page_ids(self._swa_host_pool, landing.swa_indices)
                        if landing.swa_indices is not None
                        else [],
                        landing.push.swa_page_metadata,
                        swa=True,
                    )
                    if landing.swa_indices is not None and (
                        getattr(self._channel, "has_draft_swa", False) is True
                    ):
                        self._channel.restore_host_metadata(
                            host_page_ids(self._swa_host_pool, landing.swa_indices),
                            getattr(landing.push, "draft_swa_page_metadata", ()),
                            draft_swa=True,
                        )
                    restored = True
                except Exception:  # noqa: BLE001 - decline on every rank
                    logger.exception("Cannot restore victim push host metadata")
                received = self._lockstep.all(restored)
            if received:
                stored = self._insert_host_only_branch(landing)
            else:
                self._free_landing(landing)
                self.stats["failed"] += 1
                stored = False
            unlock_host_path(self._cache, landing.locks)
            self._ack_prefill(landing.push, stored=stored)

    def _free_landing(self, landing: _DramLanding) -> None:
        # The reused prefix belongs to the tree; only the landing's pages go.
        self._host_pool.free(landing.indices)
        if landing.swa_indices is not None:
            self._swa_host_pool.free(landing.swa_indices)

    def _insert_host_only_branch(self, landing: _DramLanding) -> bool:
        push = landing.push
        reused = landing.reused
        indices = (
            landing.indices if reused is None else torch.cat([reused, landing.indices])
        )
        token_array = (
            landing.token_array
            if landing.token_array is not None
            else array("q", push.tokens)
        )
        inserted, prefix_len = insert_host_prefix(
            self._cache,
            RadixKey(
                token_array,
                extra_key=push.extra_key,
                cache_salt=push.cache_salt,
            ),
            indices,
            self._page_size,
            swa_indices=landing.swa_indices,
            reused_tokens=0 if reused is None else len(reused),
        )
        if inserted is None:
            self.stats["dropped"] += 1
            return False
        self.stats["landed"] += 1
        self.stats["landed_tokens"] += len(push.tokens) - prefix_len
        if reused is not None:
            self.stats["reused_tokens"] += len(reused)
        return True
