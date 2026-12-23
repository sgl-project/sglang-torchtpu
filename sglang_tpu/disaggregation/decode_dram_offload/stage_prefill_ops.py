"""What a pipeline stage's push and recall decisions do to its tree, its host
pools and the wire (the ``ops`` of stage_prefill_workers.py).

Kept thin: every decision is in stage_prefill_workers.py, which runs without
torch. A method named there as "from the tree alone" must read nothing that
differs between stages at the same micro-batch slot.

Simpler than the tensor-parallel workers in three places, each a follow-up:
a recall reads the whole offered prefix even when the stage holds part of it;
a stored branch is not made the next eviction victim; a pair with the switch
on for one role only is not failed by name.
"""

from __future__ import annotations

import collections
import hashlib
import logging
import time
import weakref
from array import array
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import msgspec

from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.unified_cache.cache_action import BackupKV
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang_tpu.disaggregation.decode_dram_offload import (
    offload_trace,
    prefill_dram_victim_pusher,
)
from sglang_tpu.disaggregation.decode_dram_offload.prefill_dram_victim_pusher import (
    victim_transfer_id,
)
from sglang_tpu.disaggregation.decode_dram_offload.radix_host_ops import (
    covered_pages,
    host_page_ids,
    host_pages,
    insert_host_prefix,
    is_live_host_backed_leaf,
    leaf_of,
    lock_host_path,
    offer_limit,
    path_is_host_backed,
    path_token_count,
    path_nodes,
    path_token_array,
    prefix_radix_key,
    unlock_host_path,
    window_host_pages,
)
from sglang_tpu.disaggregation.decode_dram_offload.rank_lockstep import (
    DramOffloadWorkerContext,
)
from sglang_tpu.disaggregation.decode_dram_offload.recall_time import PullTime
from sglang_tpu.disaggregation.decode_dram_offload.stage_layout_store import (
    _page_digests,
)
from sglang_tpu.disaggregation.decode_dram_offload.stage_pool_builder import (
    stage_pool_layout,
)
from sglang_tpu.envs import envs as tpu_envs

logger = logging.getLogger(__name__)

# Arbitrary: page records the byte check keeps, oldest dropped first.
_VERIFY_RECORDS = 200_000


class PageByteCheck:
    """Optional end-to-end check (SGLANG_PD_OFFLOAD_VERIFY_PAGES): what a stage
    reads back from decode DRAM must be bytes this stage pushed for the same
    tokens. A page is named by its tokens and everything before them; several
    contents can be valid for one name, since the same prefix computed in
    other chunks gives other bytes and the decode keeps the first it stored."""

    def __init__(self, page_size: int) -> None:
        self._page_size = page_size
        self._pushed: collections.OrderedDict[bytes, set] = collections.OrderedDict()
        self.stats = dict.fromkeys(
            ("verified_pages", "mismatched_pages", "unknown_pages"), 0
        )

    @staticmethod
    def _content(pool: Any, page_ids: List[int]) -> Optional[List[bytes]]:
        """A digest of each host page over all its tensors; None when the
        pool's manager cannot hand out block bytes."""
        transfer = pool.transfer
        read = getattr(getattr(transfer, "_mgr", None), "read_block_bytes", None)
        if read is None:
            return None
        digests = []
        try:
            for page in page_ids:
                digest = hashlib.blake2b(digest_size=16)
                for layer in range(transfer.layer_num):
                    digest.update(read(layer, int(page)))
                digests.append(digest.digest())
        except Exception as exc:  # noqa: BLE001 - a debugging aid must not fail a push
            logger.warning("[dram-offload] cannot read host block bytes: %s", exc)
            return None
        return digests

    def _names(
        self, scope: Any, tokens: List[int], kind: str, count: int
    ) -> List[bytes]:
        """The names of the last ``count`` whole pages of ``tokens``."""
        names = _page_digests((scope, kind), tokens, self._page_size)
        return names[len(names) - count :] if count else []

    def record(
        self, scope: Any, tokens: List[int], pool: Any, pages: List[int], kind: str
    ) -> None:
        """At a push: ``pages`` hold the last ``len(pages)`` pages of ``tokens``."""
        contents = self._content(pool, pages)
        if contents is None:
            return
        for name, content in zip(
            self._names(scope, tokens, kind, len(pages)), contents
        ):
            self._pushed.setdefault(name, set()).add(content)
            self._pushed.move_to_end(name)
        while len(self._pushed) > _VERIFY_RECORDS:
            self._pushed.popitem(last=False)

    def verify(
        self, scope: Any, tokens: List[int], pool: Any, pages: List[int], kind: str
    ) -> int:
        """At a recall, before the pages join the tree; returns the pages
        whose bytes were never pushed under that name."""
        contents = self._content(pool, pages)
        if contents is None:
            return 0
        names = self._names(scope, tokens, kind, len(pages))
        mismatched = 0
        for index, (name, content) in enumerate(zip(names, contents)):
            pushed = self._pushed.get(name)
            if pushed is None:
                self.stats["unknown_pages"] += 1
            elif content in pushed:
                self.stats["verified_pages"] += 1
            else:
                mismatched += 1
                self.stats["mismatched_pages"] += 1
                logger.error(
                    "[dram-offload] recalled %s page %d of %d is not what this "
                    "stage pushed for those tokens",
                    kind,
                    index,
                    len(names),
                )
        return mismatched


def _lay_out_windows(windows: List[Tuple[int, List[int]]]) -> List[int]:
    """The SWA host pages of a push that brings ``windows``, each (pages of
    the branch it ends after, its pages): the window page of every page of
    the branch that a window covers, in the order of the branch and each
    once. Windows that overlap name the same host page for a page they
    share, and a host read names a page once."""
    by_page: Dict[int, int] = {}
    for end, pages in windows:
        for page, host_page in zip(range(end - len(pages), end), pages):
            by_page.setdefault(page, host_page)
    return [by_page[page] for page in sorted(by_page)]


def _with_windows(key: str, ends: Tuple[int, ...]) -> str:
    """The stages must bring the same windows of a branch: part of its key."""
    if not ends:
        return key
    return f"{key}:w{hashlib.blake2b(repr(ends).encode(), digest_size=4).hexdigest()}"


def _pool_of(swa: bool, draft: bool) -> Dict[str, bool]:
    """The channel's name of a stage's host pool: the full or the window pool,
    or the draft sidecar that follows it."""
    if draft:
        return dict(draft=True) if swa else dict(draft_full=True)
    return dict(swa=swa)


# Arbitrary: pushes of a branch at one length after the decode declined it.
_MAX_RETRIES = 2
# Arbitrary: how much an estimate that kept a recall from starting shrinks,
# so that a slow spell does not end the recalls for good.
_ESTIMATE_DECAY = 0.8
# Arbitrary: far more recalled requests than wait for their admission at once.
_REMEMBERED_RECALLS = 4096

# Arbitrary: how long a stage waits for the decode's READY before it gives a
# pull up; well past one control round trip.
_READY_TIMEOUT_S = 30.0


# Tokens between two windows pushed from inside a branch. A request that
# parts from the branch computes at most this much, and a node, again. The
# stages' nodes end every 2048 tokens (seen), and the stages resume at any of
# those ends from their own host RAM: at 4096 a recalled session resumed 2048
# tokens earlier (128000 of 131072 shared tokens, against 130048 locally).
# A window is two pages on gpt-oss, so every node end costs 6% more pages.
_WINDOW_SPACING_TOKENS = 2048
# The lead: the tokens of a stage's host pool, counted from its cold end,
# that are kept free or on the decode already. It must hold what arrives
# between two pushes: the prompts that finish together and the recalls that
# land together (a pulled session of 600K tokens lands in seconds). At a
# quarter of a pool of 15 prompts with 8 served at a time, the next 8 evicted
# three finished prompts that were not yet within the lead (seen: one session
# computed again in each of three rounds). What finishes together is what
# the chips hold, so the lead is the chip pool, and no more than this share
# of the host pool (arbitrary: a pool smaller than two chip pools keeps half
# of itself warm).
#
# Not more than that: a session within the lead is in host RAM and on the
# decode at once. With the lead at half of a pool of 10.6M tokens under 64
# lanes, every finished turn was within it (seen: pushed 13 s after its
# turn, 99% of what the store offered back was still here), each turn of a
# session of 500K tokens landed 2,000 pages again, and the store turned over
# 30 times in 45 minutes: it evicted a session 74 s after its push, before
# host RAM dropped it (129 s), and held nothing host RAM did not. In a
# replay of that run's arrivals the store adds 0.2 to 0.6 points of found
# prompt tokens at that lead and 5 to 6 at the chip pool (2.8M).
_PUSH_LEAD_POOL_FRACTION = 0.5
# Arbitrary: how many of the coldest host-backed leaves a stage looks at for
# its proposals of a slot; what eviction left of one session is several.
_PICK_FROM_COLDEST = 16
# Arbitrary: how many of the coldest leaves a stage walks to find the ones
# within its lead. Half of an AgentX replay's sessions are shorter than 13K
# tokens, so the cold half of a pool can be more than a hundred branches.
_LEAD_FROM_COLDEST = 256


class _Candidate(msgspec.Struct):
    leaf: Any
    num_tokens: int
    # With a trace: the session's name (offload_trace.sid).
    sid: str = ""
    # For a fork (a shared prefix, pushed ahead of the branches below it):
    # the decode ranks of one of those branches. None for a leaf.
    fork_peers: Any = None
    # The pages after which the windows inside the branch end, as proposed.
    window_ends: Tuple[int, ...] = ()
    # The branch is on the device: its push first copies it to host RAM.
    staged: bool = False


class _PushState(msgspec.Struct):
    leaf: Any
    locks: List[Any]
    sent_at: float
    read_ids: List[str]
    registered: bool
    # With a trace: the session's name, and why this stage's share failed.
    sid: str = ""
    why: str = ""
    # The path tokens the locks keep in host RAM (for the trace).
    tokens: int = 0
    # The session was only on the device, where it still is.
    staged: bool = False


class StagePushOps:
    """Push side of one stage."""

    def __init__(
        self,
        ctx: DramOffloadWorkerContext,
        *,
        stage: int,
        stages: int,
        serving: Callable[[], bool],
        byte_check: Optional[PageByteCheck] = None,
        draft_pools: Tuple[Any, Any] = (None, None),
    ) -> None:
        self._ctx = ctx
        self._stage = stage
        self._stages = stages
        self._serving = serving
        self._byte_check = byte_check
        # This stage's draft sidecar pools (draft KV, draft window); their
        # pages have the ids of the full and window pages they belong to.
        self._draft_pool, self._draft_swa_pool = draft_pools
        self._draft_layout = (
            stage_pool_layout(self._draft_pool, stage=stage, stages=stages)
            if self._draft_pool is not None
            else None
        )
        self._draft_swa_layout = (
            stage_pool_layout(
                self._draft_swa_pool, stage=stage, stages=stages, window=True
            )
            if self._draft_swa_pool is not None
            else None
        )
        self._layout = stage_pool_layout(ctx.host_pool, stage=stage, stages=stages)
        self._swa_layout = (
            stage_pool_layout(
                ctx.swa_host_pool, stage=stage, stages=stages, window=True
            )
            if ctx.swa_host_pool is not None
            else None
        )
        # The same on every stage: the first room this prefill bootstrapped.
        # Independent prefills and restarts cannot alias push labels on a decode.
        self._namespace: Optional[str] = None
        # Leaf -> the decode ranks that served it: (ranks, {rank: endpoint}).
        self._routes = weakref.WeakKeyDictionary()
        self._pushed_len = weakref.WeakKeyDictionary()
        self._pushes: Dict[int, _PushState] = {}
        # Nodes of the paths the decode holds: of a stored push, until a
        # request takes the branch back. A leaf among them is what eviction
        # left of such a path; its pages are on the decode already.
        self._covered = weakref.WeakSet()
        # Leaf -> how many requests took it back from the decode.
        self._taken_back = weakref.WeakKeyDictionary()
        # The decodes this stage told its pool layouts.
        self._announced: set = set()
        self._push_while_idle = tpu_envs.SGLANG_PD_OFFLOAD_PUSH_WHILE_IDLE.get()
        self._stage_idle = tpu_envs.SGLANG_PD_OFFLOAD_STAGE_IDLE_DEVICE_SESSIONS.get()
        # Leaf id -> (leaf, host locks) of the copies ``_copy_chip_prefix`` made
        # of the beginning of its path.
        self._prefix_pins: dict[int, tuple[Any, list[Any]]] = {}
        self.stats = dict.fromkeys(
            (
                "staged",
                "staging_failed",
                # Nodes copied to host RAM for a branch whose beginning was on
                # the chips alone.
                "prefix_copies",
                # Leaves passed over, each time a stage looked for a push.
                "skipped_in_use",
                "not_resumable",
                "retried",
                "stored_tokens",
                # Host eviction of this stage: tokens the decode holds, and the
                # ones it took with no copy left anywhere.
                "evicted_stored_tokens",
                "evicted_unstored_tokens",
                # Longest time the scheduler thread spent on one push, in ms.
                "pick_max_ms",
                "begin_max_ms",
            ),
            0,
        )
        # Leaf -> pushes at its length the decode declined.
        self._declined = weakref.WeakKeyDictionary()
        self._max_pinned_tokens = int(
            tpu_envs.SGLANG_PD_OFFLOAD_PUSH_PIN_FRACTION.get() * ctx.host_pool.size
        )
        # Leaf -> (path tokens, key, trace name) of its last proposal.
        self._keys = weakref.WeakKeyDictionary()
        self._traced_keys: set = set()
        # A hybrid model resumes only where a window ends, and a pushed
        # branch brings one window, at its end: a prefix that branches share
        # is pushed by itself first, or no other branch could resume from it.
        # With the windows inside a branch pushed along (below), any length
        # they end at is resumable and the prefix needs no push of its own.
        self._window_checkpoints = (
            bool(ctx.window_tokens)
            and tpu_envs.SGLANG_PD_OFFLOAD_WINDOW_CHECKPOINTS.get()
        )
        self._push_forks = bool(ctx.window_tokens) and not self._window_checkpoints
        self._tracer = ctx.tracer

    # ----- tracking, from the hooks ------------------------------------------------

    def note_decode_of(self, req: Any, *, recalled: bool) -> None:
        """At a request's bootstrap commit, in the same slot on every stage."""
        if self._namespace is None:
            self._namespace = f"{req.bootstrap_room:x}"
        peers = self._ctx.channel.stage_decode_peers(req.bootstrap_room)
        if peers is not None:
            req._pd_victim_decode_peer = peers
            self._announce_layouts(peers)
        self.track_host_leaf(req, on_decode=recalled, bootstrap=True)

    def _announce_layouts(self, peers: Tuple[int, Dict[int, str]]) -> None:
        """Tell a decode this stage's pool layouts at the first request it
        serves, once: it builds its stage pools then. Built at the first
        push, the allocation stalled its loop for seconds mid-traffic."""
        ranks, endpoints = peers
        if len(endpoints) < ranks:
            return
        decode = tuple(sorted(endpoints.items()))
        if decode in self._announced:
            return
        ctx = self._ctx
        if ctx.channel.send_stage_push(
            peers=peers,
            prefill=self._namespace,
            seq=0,
            stage=self._stage,
            stages=self._stages,
            tokens=[],
            blocks=[],
            swa_blocks=[],
            # Nonzero: the message carries this stage's part, with no page.
            uuid=1,
            extra_key=None,
            cache_salt=None,
            window_pages=ctx.window_tokens // ctx.page_size,
            layout=self._layout,
            swa_layout=self._swa_layout,
            draft_layout=self._draft_layout,
            draft_swa_layout=self._draft_swa_layout,
            announce=True,
        ):
            self._announced.add(decode)
        # No answer comes to an announcement.
        ctx.channel.forget_victim(0)

    def track_host_leaf(
        self, req: Any, *, on_decode: bool = False, bootstrap: bool = False
    ) -> None:
        peers = getattr(req, "_pd_victim_decode_peer", None)
        node_id = req.last_node
        match = None
        if node_id is None:
            # Matching can split a node, so every stage matches, peers or not.
            key = RadixKey(
                array("q", req.origin_input_ids),
                extra_key=req.extra_key,
                cache_salt=req.cache_salt,
            ).page_aligned(self._ctx.page_size)
            match = self._ctx.cache.match_prefix(MatchPrefixParams(key=key))
            node_id = match.best_match_node
        if bootstrap and self._tracer is not None:
            prefill_dram_victim_pusher.trace_bootstrap(
                self._tracer, req, match, recalled=on_decode, peer=peers is not None
            )
        node = leaf_of(self._ctx.cache, node_id)
        if node is not None and bootstrap:
            # The request takes its branch back. The decode's store extends
            # this host pool and is no copy of it: what it offered a request,
            # recalled or not, it drops first when it needs room. So the branch
            # counts as held here alone and is pushed again before it leaves;
            # a push of what the store still has moves only its new end.
            pushed = self._pushed_len.pop(node, None) is not None
            self._covered.difference_update(path_nodes(self._ctx.cache, node))
            if pushed or on_decode:
                # Pushed again with the content and length of an earlier
                # push (a recalled branch is a new node with both), it is a
                # new proposal: a key whose verdict keeps coming is applied
                # once.
                self._taken_back[node] = self._taken_back.get(node, 0) + 1
        if node is not None and peers is not None:
            self._routes[node] = peers

    def release_all(self) -> None:
        if self._pushes:
            raise RuntimeError("stage pushes are in flight; the engine is not idle")
        self._drop_prefix_pins(keep=())
        self._routes.clear()
        self._pushed_len.clear()
        self._covered.clear()
        self._keys.clear()
        self._declined.clear()
        self._taken_back.clear()

    # ----- ops ---------------------------------------------------------------------

    def _under_host_pressure(self) -> bool:
        """Whether to push now. Ahead of the first eviction: a push takes a
        ring for its verdict and seconds for its pages, and until it settles
        its path is locked, so that eviction takes the next session instead.
        Begun with the lead (``_lead``) still free, it is stored before the
        pool is full."""
        ctx = self._ctx
        lead, _ = self._lead()
        return ctx.host_pool.available_size() < lead or (
            ctx.swa_host_pool is not None
            and ctx.swa_host_pool.available_size()
            < prefill_dram_victim_pusher._PUSH_SWA_FREE_WINDOWS * ctx.window_tokens
        )

    def _lead(self) -> Tuple[int, int]:
        """(tokens, windows) of the host pools that are kept either free or
        on the decode already, counted from the cold end."""
        ctx = self._ctx
        # Set, the lead in tokens; unset, what the chips hold, at most a
        # share of the pool, or the floor for prompts of a few thousand
        # tokens. The chip pool is read when asked: it can be resized.
        tokens = tpu_envs.SGLANG_PD_OFFLOAD_PUSH_FREE_TOKENS.get() or max(
            prefill_dram_victim_pusher._PUSH_FULL_FREE_TOKENS,
            min(
                int(_PUSH_LEAD_POOL_FRACTION * ctx.host_pool.size),
                int(ctx.cache.token_to_kv_pool_allocator.size_full),
            ),
        )
        if ctx.swa_host_pool is None or not ctx.window_tokens:
            return tokens, 0
        # The same share of the window pool as of the full pool: the windows
        # of what arrives.
        share = min(_PUSH_LEAD_POOL_FRACTION, tokens / ctx.host_pool.size)
        windows = max(
            prefill_dram_victim_pusher._PUSH_SWA_FREE_WINDOWS,
            int(share * ctx.swa_host_pool.size) // ctx.window_tokens,
        )
        return tokens, windows

    def _copy_chip_prefix(self, leaf: Any) -> bool:
        """Whether nodes of the path of ``leaf`` are being copied to host RAM.

        Under write_back a node has a host copy once it left the chips, so the
        end of a cold branch is in host RAM while the beginning a warmer
        branch shares is on the chips alone: the branch is not whole in host
        RAM, and host eviction would take its end with no push. Those nodes
        are copied as the copy-ahead window copies its victims: issued here,
        finished by the step's poll, which finishes the same acks on every
        stage, and nothing waits. The copies stay pinned while the leaf is
        about to leave, since host eviction reclaims first the host copy of
        what is on the chips too. Only into free room: a copy that had to
        make room would evict the coldest leaf, this one."""
        cache = self._ctx.cache
        if not getattr(cache, "is_write_back", False):
            return False
        under_way, on_chips = False, []
        for node in path_nodes(cache, leaf):
            data = node.component_data[ComponentType.FULL]
            if data.host_value is not None:
                under_way = under_way or node.write_through_pending_id is not None
            elif data.value is None or node.write_through_pending_id is not None:
                return False
            else:
                on_chips.append(node)
        if not on_chips:
            return under_way
        tokens = sum(len(node.key) for node in on_chips)
        if tokens > self._ctx.host_pool.available_size():
            return under_way
        locks = self._prefix_pins.setdefault(leaf.id, (leaf, []))[1]
        # From the root: a backup follows its parent's.
        for node in reversed(on_chips):
            written = cache._execute_and_commit_kv_backup(
                BackupKV(node_ids=[node.id]), write_back=False
            )
            if written is None or node.id not in cache.ongoing_write_through:
                break
            locks.append((node.id, cache.inc_host_lock_ref(node.id).to_dec_params()))
            self.stats["prefix_copies"] += 1
            under_way = True
        cache.flush_pending_backups()
        return under_way

    def _drop_prefix_pins(self, keep: Sequence[Any]) -> None:
        """Unpin the copies made for the leaves that are not in ``keep``."""
        if not self._prefix_pins:
            return
        kept = {leaf.id for leaf in keep}
        for leaf_id in [i for i in self._prefix_pins if i not in kept]:
            unlock_host_path(self._ctx.cache, self._prefix_pins.pop(leaf_id)[1])

    def _own_tokens(self, leaf: Any) -> int:
        """Tokens of the path of ``leaf`` no other branch shares: what host
        eviction frees with it."""
        tokens = 0
        for node in path_nodes(self._ctx.cache, leaf):
            if len(node.children) > 1:
                break
            tokens += len(node.key)
        return tokens

    def _about_to_leave(self, cold: List[Tuple[Any, bool]]) -> List[Any]:
        """The leaves to push now, of ``cold`` (coldest first, with whether
        the decode holds each): those host eviction reaches before the lead
        (``_lead``) is freed. The decode's store extends this pool and is no
        copy of it, so a branch is pushed when it is about to leave host RAM
        and not while it is warm here: pushed warm, the branches the prefill
        still held took the store (seen: 70% of the tokens the store offered
        back were in the prefill's own pools, and prompts of 600K tokens
        left the store within minutes of their push). What the decode
        already holds of the cold end is room that needs no push."""
        ctx = self._ctx
        lead, window_lead = self._lead()
        room = ctx.host_pool.available_size()
        windows = (
            ctx.swa_host_pool.available_size() // ctx.window_tokens
            if window_lead
            else 0
        )
        stride = getattr(ctx.cache.tree_core, "swa_resume_stride", 0)
        leaves: List[Any] = []
        # Every slot walks this list.
        for node, held in cold[:_LEAD_FROM_COLDEST]:
            if room >= lead and windows >= window_lead:
                break
            tokens = self._own_tokens(node)
            if not held:
                whole = self._held_whole(node)
                if whole is not None and self._pushed_len.get(node) == whole:
                    # Declined for good at this length: eviction takes it,
                    # and no push makes room of it.
                    continue
                leaves.append(node)
            room += tokens
            windows += 1 + (tokens // stride if stride else 0)
        return leaves

    def _pages_of(self, node: Any) -> Optional[Tuple[array, List[int], List[int]]]:
        """(path tokens, host pages, window pages) of a leaf held whole in
        host RAM, else None."""
        ctx = self._ctx
        path = path_token_array(ctx.cache, node)
        pages = host_pages(ctx.cache, ctx.host_pool, node)
        if pages is None:
            return None
        swa_pages = window_host_pages(
            ctx.cache,
            ctx.swa_host_pool,
            node,
            tokens=len(path),
            window_tokens=ctx.window_tokens,
        )
        if swa_pages is None:
            return None
        return path, pages, swa_pages

    def _gate(self, state: str, **fields: Any) -> None:
        """Trace why this stage proposes no push, once per change."""
        self._tracer.emit_on_change(
            "push",
            state,
            "push_gate",
            state=state,
            host_free=self._ctx.host_pool.available_size(),
            pushes_inflight=len(self._pushes),
            **fields,
        )

    def _key_of(self, node: Any, length: int) -> Tuple[str, str]:
        """(the key that names the branch across stages, its trace name). The
        content is hashed once per node and length, not on every slot."""
        cached = self._keys.get(node)
        if cached is None or cached[0] != length:
            path = path_token_array(self._ctx.cache, node)
            digest = hashlib.blake2b(
                repr((node.key.extra_key, node.key.cache_salt)).encode(), digest_size=16
            )
            digest.update(path)
            name = digest.hexdigest()
            sid = offload_trace.sid(path) if self._tracer is not None else ""
            cached = (length, f"{name}:{length}", sid)
            self._keys[node] = cached
        # A push after a decline is a new proposal: a key whose verdict keeps
        # coming is applied once.
        tries = self._declined.get(node, 0)
        taken = self._taken_back.get(node, 0)
        key = cached[1] + (f":t{taken}" if taken else "")
        return key + (f":r{tries}" if tries else ""), cached[2]

    def _held_whole(self, node: Any) -> Optional[int]:
        """The tokens of a leaf's path when it is whole in host RAM with its
        window, else None. Walks the nodes only: a branch of a million tokens
        has thousands of pages, and this runs for the coldest leaves in every
        slot while the host pool is full."""
        ctx = self._ctx
        if not path_is_host_backed(ctx.cache, node):
            return None
        tokens = path_token_count(ctx.cache, node)
        if ctx.window_tokens and not path_is_host_backed(
            ctx.cache,
            node,
            component=ComponentType.SWA,
            tail_tokens=min(tokens, ctx.window_tokens),
        ):
            return None
        return tokens

    def _windows_inside(self, leaf: Any) -> List[Tuple[int, List[int]]]:
        """(pages it ends after, its SWA host pages) of every window that
        ends at a node end inside the path of ``leaf`` and is whole in host
        RAM, at least ``_WINDOW_SPACING_TOKENS`` or one
        to a resume stride apart, and of every one that ends inside the
        window at the end of the branch. A hybrid model
        resumes only where a window ends: pushed with the branch, these let
        a request that shares only its beginning resume from it. The
        prefill keeps upstream's window of every evicted node, so they are
        there to send; none can be computed later from the pages alone.

        Those inside the last window are where the turn before ended: the
        next turn shares the prompt up to its last pages, not to its end,
        so it leaves the branch there, and with the window at the end alone
        it found none on all of the branch (seen live: prompts of up to
        373K tokens computed whole). They share their pages with the window
        at the end (``_lay_out_windows``), so all of them together cost
        less than one window."""
        ctx = self._ctx
        if not self._window_checkpoints:
            return []
        # One for every stretch in which the prefill itself keeps a window (the
        # last of the stretch), or the first branches would take every window
        # of the decode's store.
        stride = getattr(ctx.cache.tree_core, "swa_resume_stride", 0)
        found, in_last_window, depth, last = [], [], 0, 0
        nodes = path_nodes(ctx.cache, leaf)
        total = sum(len(node.key) for node in nodes)
        for node in reversed(nodes[1:]):
            depth += len(node.key)
            if depth < ctx.window_tokens:
                continue
            near_end = total - depth < ctx.window_tokens
            if not near_end and not stride and depth - last < _WINDOW_SPACING_TOKENS:
                continue
            pages = host_pages(
                ctx.cache,
                ctx.swa_host_pool,
                node,
                component=ComponentType.SWA,
                tail_tokens=ctx.window_tokens,
            )
            if pages is None:
                continue
            if near_end:
                in_last_window.append((depth // ctx.page_size, pages))
                continue
            if stride and found and (depth - 1) // stride == (last - 1) // stride:
                found.pop()
            found.append((depth // ctx.page_size, pages))
            last = depth
        return found + in_last_window

    def _in_use(self, node: Any) -> bool:
        """Whether a running request holds the leaf: a tree lock, taken and
        released in the same iteration on every stage."""
        return node.component_data[ComponentType.FULL].lock_ref > 0

    def _deepest_resume_point(self, leaf: Any) -> Optional[Tuple[Any, int]]:
        """(node, tokens) of the deepest node above ``leaf`` a request could
        resume from out of this stage's host RAM and that the decode does not
        hold; None if there is none."""
        for node in path_nodes(self._ctx.cache, leaf)[1:]:
            if self._decode_holds(node):
                return None
            tokens = self._held_whole(node)
            if tokens is not None:
                return None if self._pushed_len.get(node) == tokens else (node, tokens)
        return None

    def _decode_holds(self, node: Any) -> bool:
        """Whether the node is on a path the decode holds. A split puts a new
        node above the old one, which keeps its place in ``_covered``: the
        new one is the beginning of the same path."""
        if node in self._covered:
            return True
        if any(child in self._covered for child in node.children.values()):
            self._covered.add(node)
            return True
        return False

    def _unpushed_fork(self, leaf: Any) -> Optional[Tuple[Any, int]]:
        """(node, tokens) of the shallowest node above ``leaf`` where branches
        part, whose path the decode does not hold and which is whole in host
        RAM with the window that ends there; None if there is none. The
        shallowest first: a deeper one pushed first would bring the pages of
        this one without its window, and it would be left without for good."""
        found = None
        for node in path_nodes(self._ctx.cache, leaf)[1:]:
            if len(node.children) < 2 or self._decode_holds(node):
                continue
            tokens = self._held_whole(node)
            if tokens is not None and self._pushed_len.get(node) != tokens:
                found = (node, tokens)
        return found

    def _timed(self, name: str, started: float) -> None:
        ms = round(1e3 * (time.monotonic() - started), 1)
        self.stats[name] = max(self.stats[name], ms)

    def note_host_eviction(self, node: Any) -> None:
        """Host eviction takes ``node``: does the decode hold those tokens?"""
        held = "evicted_stored_tokens" if self._decode_holds(node) else None
        self.stats[held or "evicted_unstored_tokens"] += len(node.key)

    def pick(self, limit: int = 1) -> List[Tuple[str, _Candidate]]:
        started = time.monotonic()
        picked = self._pick(limit)
        self._timed("pick_max_ms", started)
        return picked

    def _pick(self, limit: int) -> List[Tuple[str, _Candidate]]:
        """Up to ``limit`` branches to push, coldest first. More than the
        coldest: host eviction takes the coldest leaf next, and a verdict
        comes a ring later, so the coldest alone is proposed, shortened,
        proposed again and lost, while the sessions behind it wait their
        turn. Proposed together, those are in flight before eviction reaches
        them."""
        traced = self._tracer is not None
        # An idle engine pushes too: its ring steps all the same, and what
        # the load left in a full host pool is evicted first when the load
        # comes back, by then too late to push (seen: three sessions sat
        # unpushed through 41 idle seconds and were pushed as they returned).
        # It ends by itself: a branch is pushed once at a length.
        if self._namespace is None or not (self._push_while_idle or self._serving()):
            if traced:
                self._gate("not_serving")
            return []
        if not self._under_host_pressure():
            if traced:
                self._gate("no_host_pressure")
            return []
        busy = {push.leaf for push in self._pushes.values()}
        cache = self._ctx.cache
        # (leaf, whether the decode holds it or is being sent it) of all that
        # host eviction can take.
        cold = []
        for node, (ranks, endpoints) in list(self._routes.items()):
            pushable = is_live_host_backed_leaf(cache, node)
            if pushable is None:
                self._routes.pop(node, None)
            if not pushable or len(endpoints) < ranks:
                continue
            if node in busy:
                cold.append((node, True))
                continue
            if self._in_use(node):
                # Its request is still being prefilled or sent. Pushed at this
                # length the branch would be of no use: a hybrid model resumes
                # only at the window that ends at its final length, and the
                # early lengths took the pushes and the decode's windows (seen:
                # recalls of 512 to 1,024 tokens). The tree keeps what a
                # request uses, so nothing is lost by waiting.
                self.stats["skipped_in_use"] += 1
                continue
            # A leaf the decode holds is not pushed: it would read no page
            # of it, and the push would only keep the path host-locked until
            # the unread registration's native deadline (seen: 120 s for each
            # of 9 such pushes).
            cold.append((node, node in self._covered))
        # Coldest first, the order in which eviction takes them.
        cold.sort(key=lambda entry: entry[0].last_access_time)
        picked: List[Tuple[str, _Candidate]] = []
        short_of_room = 0
        start = 0
        # Every slot walks this list: only the coldest few are looked at.
        leaves = self._about_to_leave(cold)[:_PICK_FROM_COLDEST]
        self._drop_prefix_pins(keep=leaves)
        while start < len(leaves) and len(picked) < limit:
            # Leaves of one access time are ordered by content, which is the
            # same on every stage.
            end = start + 1
            stamp = leaves[start].last_access_time
            while end < len(leaves) and leaves[end].last_access_time == stamp:
                end += 1
            group = []
            for node in leaves[start:end]:
                tokens = self._held_whole(node)
                if tokens is None and self._copy_chip_prefix(node):
                    # Whole in host RAM once those copies land.
                    continue
                if tokens is None:
                    # The window at its end is gone from host RAM, or pages of
                    # its tail: the deepest length it can still resume from.
                    resume = self._deepest_resume_point(node)
                    if resume is None:
                        self.stats["not_resumable"] += 1
                        continue
                    peers, (node, tokens) = self._routes[node], resume
                    key, sid = self._key_of(node, tokens)
                    if node in busy or any(key == k for k, _ in group + picked):
                        continue
                    ends = tuple(end for end, _ in self._windows_inside(node))
                    group.append(
                        (
                            _with_windows(key, ends),
                            _Candidate(node, tokens, sid, peers, window_ends=ends),
                        )
                    )
                    continue
                if self._pushed_len.get(node) == tokens:
                    continue
                fork = self._unpushed_fork(node) if self._push_forks else None
                if fork is not None:
                    peers, (node, tokens) = self._routes[node], fork
                    key, sid = self._key_of(node, tokens)
                    if node in busy or any(key == k for k, _ in group + picked):
                        continue
                    group.append((key, _Candidate(node, tokens, sid, peers)))
                    continue
                key, sid = self._key_of(node, tokens)
                ends = tuple(end for end, _ in self._windows_inside(node))
                key = _with_windows(key, ends)
                group.append((key, _Candidate(node, tokens, sid, window_ends=ends)))
            for key, candidate in sorted(group, key=lambda entry: entry[0]):
                if len(picked) == limit:
                    break
                if not self.has_room(candidate, [c for _, c in picked]):
                    short_of_room += 1
                    continue
                picked.append((key, candidate))
            start = end
        if (
            self._stage_idle
            and not picked
            and not short_of_room
            and not self._pushes
            and not self._serving()
        ):
            # Nothing in host RAM is left to push and no request is served.
            staged = self._device_candidate()
            if staged is not None:
                picked.append(staged)
        if traced:
            keys = {key for key, _ in picked}
            for key, candidate in picked:
                if key not in self._traced_keys:
                    self._tracer.emit(
                        "push_proposed",
                        sid=candidate.sid,
                        len=candidate.num_tokens,
                        key=key,
                        fork=candidate.fork_peers is not None,
                        staged=candidate.staged,
                        host_free=self._ctx.host_pool.available_size(),
                    )
            self._traced_keys = keys
            if not picked:
                self._gate(
                    "waits_for_push_in_flight" if short_of_room else "nothing_pushable",
                    routes=len(self._routes),
                )
            else:
                self._tracer.emit_on_change(
                    "push", "proposing", "push_gate", state="proposing"
                )
        return picked

    def _on_device_or_host(self, node: Any) -> Optional[int]:
        """The tokens of a leaf's path when every node of it has a device or
        a settled host copy and the leaf's is on the device only, else None."""
        full = node.component_data[ComponentType.FULL]
        if full.value is None or full.host_value is not None:
            return None
        tokens = 0
        for part in path_nodes(self._ctx.cache, node):
            data = part.component_data[ComponentType.FULL]
            if part.write_through_pending_id is not None:
                return None
            if data.value is None and data.host_value is None:
                return None
            tokens += len(part.key)
        return tokens

    def _device_candidate(self) -> Optional[Tuple[str, _Candidate]]:
        """The coldest session that is only on the device, to copy to host
        RAM and push; from the tree alone, the same on every stage."""
        core = self._ctx.cache.tree_core
        found = []
        for node, (ranks, endpoints) in list(self._routes.items()):
            try:
                if core.node_by_id(node.id) is not node:
                    continue
            except KeyError:
                self._routes.pop(node, None)
                continue
            if node.children or node in self._covered or len(endpoints) < ranks:
                continue
            tokens = self._on_device_or_host(node)
            if tokens is None or self._pushed_len.get(node) == tokens:
                continue
            found.append((node.last_access_time, tokens, node))
        if not found:
            return None
        stamp = min(entry[0] for entry in found)
        # Leaves of one access time are ordered by content.
        keyed = []
        for _, tokens, node in (entry for entry in found if entry[0] == stamp):
            key, sid = self._key_of(node, tokens)
            keyed.append((key + ":s", _Candidate(node, tokens, sid, staged=True)))
        return min(keyed, key=lambda entry: entry[0])

    def _stage_to_host(self, node: Any) -> Optional[List[Any]]:
        """Copy a device branch to host RAM, as a device eviction's write-back
        would, keeping it on the device; the host locks of its path, or None
        if host RAM had no room. A copy is locked as soon as it is made: host
        eviction reclaims first the host copy of an unlocked node that is on
        the device too, and the next node's copy would take this one's."""
        cache = self._ctx.cache
        path = path_nodes(cache, node)[::-1]
        locks = []

        def lock(part: Any) -> None:
            locks.append((part.id, cache.inc_host_lock_ref(part.id).to_dec_params()))

        waiting = []
        for part in path:
            if part.component_data[ComponentType.FULL].host_value is not None:
                lock(part)
            else:
                waiting.append(part)
        for part in waiting:
            if not cache.backup_node_for_write_back(part.id):
                unlock_host_path(cache, locks)
                return None
            lock(part)
        return locks

    def has_room(
        self, candidate: _Candidate, beside: Sequence[_Candidate] = ()
    ) -> bool:
        """Whether a push of the candidate can begin now beside the pushes in
        flight (the same on every stage) and those of ``beside``.

        Not while its path shares, with one of them, pages the decode does
        not hold yet: the decode declines a branch that meets a landing, and
        the declined push's registration stays unread until its deadline.

        Not over the share of the host pool that pushes may keep locked
        together: host eviction skips a locked page, so with most of the
        pool locked it takes warmer sessions and a write-back that finds no
        room drops its subtree. One push may always run."""
        others = [(push.leaf, push.tokens) for push in self._pushes.values()]
        others += [(other.leaf, other.num_tokens) for other in beside]
        if not others:
            return True
        if self._byte_check is not None:
            # The page check digests every pushed page when a push begins, in
            # the scheduler thread: about 2 s a stage for a 139k-token branch
            # (seen), and a verdict reaches the next stage after that. Two
            # pushes in the ring together reached the last stage more than
            # 20 s after the first stage's header, and the decode had dropped
            # them. With the check on, one push at a time.
            return False
        pinned = sum(tokens for _, tokens in others)
        if pinned + candidate.num_tokens > self._max_pinned_tokens:
            return False
        landing = {
            node
            for leaf, _ in others
            for node in path_nodes(self._ctx.cache, leaf)
            if not self._decode_holds(node)
        }
        return not any(
            node in landing for node in path_nodes(self._ctx.cache, candidate.leaf)
        )

    def still_pushable(self, candidate: _Candidate) -> bool:
        why = self._why_not_pushable(candidate)
        if why and self._tracer is not None:
            self._tracer.emit(
                "push_stale", sid=candidate.sid, len=candidate.num_tokens, reason=why
            )
        return not why

    def _why_not_pushable(self, candidate: _Candidate) -> str:
        """Empty when the candidate is the branch it was proposed as."""
        node = candidate.leaf
        if candidate.staged:
            try:
                if self._ctx.cache.tree_core.node_by_id(node.id) is not node:
                    return "leaf_evicted"
            except KeyError:
                return "leaf_evicted"
            if node.children:
                return "leaf_extended"
            if self._on_device_or_host(node) != candidate.num_tokens:
                return "left_the_device"
            if self._pushed_len.get(node) == candidate.num_tokens:
                return "already_pushed"
            return ""
        live = is_live_host_backed_leaf(self._ctx.cache, node)
        if candidate.fork_peers is not None:
            # A fork has branches below it; one that lost them all is a leaf.
            if live is None:
                return "fork_evicted"
        elif not live:
            if live is None:
                return "leaf_evicted"
            return "leaf_extended" if node.children else "leaf_not_in_host"
        tokens = self._held_whole(node)
        if tokens is None:
            return "path_not_whole_in_host"
        if tokens != candidate.num_tokens:
            return "length_changed"
        if candidate.window_ends != tuple(e for e, _ in self._windows_inside(node)):
            return "windows_changed"
        # Its push began at an earlier verdict for the same key.
        if self._pushed_len.get(node) == candidate.num_tokens:
            return "already_pushed"
        return ""

    def begin(self, candidate: _Candidate, seq: int) -> bool:
        started = time.monotonic()
        sent = self._begin(candidate, seq)
        self._timed("begin_max_ms", started)
        return sent

    def _begin(self, candidate: _Candidate, seq: int) -> bool:
        ctx, node = self._ctx, candidate.leaf
        locks = None
        if candidate.staged:
            # Not again at this length, copied or not.
            self._pushed_len[node] = candidate.num_tokens
            locks = self._stage_to_host(node)
            held = None if locks is None else self._pages_of(node)
            if held is None:
                self.stats["staging_failed"] += 1
                self._pushes[seq] = _PushState(
                    leaf=node,
                    locks=locks or [],
                    sent_at=time.monotonic(),
                    read_ids=[],
                    registered=False,
                    sid=candidate.sid,
                    staged=True,
                    why="no_host_room" if locks is None else "not_whole_in_host",
                )
                return False
            self.stats["staged"] += 1
        path, pages, swa_pages = self._pages_of(node)
        # The windows that end inside the branch, and the one at its end.
        inside = self._windows_inside(node) if swa_pages else []
        windows = _lay_out_windows(inside + [(len(pages), swa_pages)])
        window_ends = [end for end, _ in inside] + [len(pages)] if inside else []
        # Not again at this length, stored or not.
        self._pushed_len[node] = len(path)
        push = _PushState(
            leaf=node,
            locks=lock_host_path(ctx.cache, node) if locks is None else locks,
            sent_at=time.monotonic(),
            read_ids=[],
            registered=False,
            sid=candidate.sid,
            tokens=len(path),
            staged=candidate.staged,
        )
        self._pushes[seq] = push
        # The push holds the path now.
        pins = self._prefix_pins.pop(node.id, None)
        if pins is not None:
            unlock_host_path(ctx.cache, pins[1])
        if self._tracer is not None:
            self._tracer.emit(
                "push_begun",
                seq=seq,
                sid=push.sid,
                len=len(path),
                pages=len(pages),
                swa_pages=len(windows),
                windows=len(inside) + bool(swa_pages),
                # Of those, the ones that end inside the last window.
                in_last_window=sum(
                    (len(pages) - end) * ctx.page_size < ctx.window_tokens
                    for end, _ in inside
                ),
                pushes_inflight=len(self._pushes),
            )
        uuid = prefill_dram_victim_pusher._transfer_uuid(self._namespace, seq)
        # (window, draft sidecar, page ids): a sidecar is registered at the
        # ids of the pool it follows, under the same UUID.
        kinds = [(False, False, pages), (True, False, windows)]
        if self._draft_pool is not None:
            kinds.append((False, True, pages))
        if self._draft_swa_pool is not None:
            kinds.append((True, True, windows))
        for swa, draft, part in kinds:
            if not part:
                continue
            read_id = victim_transfer_id(self._namespace, seq, swa=swa) + (
                ":draft" if draft else ""
            )
            if not ctx.channel.register_host_read(
                read_id, uuid, part, **_pool_of(swa, draft)
            ):
                push.why = "registration_failed"
                return False
            push.read_ids.append(read_id)
        push.registered = True
        if self._byte_check is not None:
            scope = (node.key.extra_key, node.key.cache_salt)
            if self._draft_pool is not None:
                self._byte_check.record(scope, path, self._draft_pool, pages, "draft")
            if swa_pages and self._draft_swa_pool is not None:
                self._byte_check.record(
                    scope, path, self._draft_swa_pool, swa_pages, "draft window"
                )
            self._byte_check.record(scope, path, ctx.host_pool, pages, "full")
            if swa_pages:
                self._byte_check.record(
                    scope, path, ctx.swa_host_pool, swa_pages, "window"
                )
        sent = ctx.channel.send_stage_push(
            peers=candidate.fork_peers or self._routes[node],
            prefill=self._namespace,
            seq=seq,
            stage=self._stage,
            stages=self._stages,
            tokens=path,
            blocks=pages,
            swa_blocks=windows,
            window_ends=window_ends,
            uuid=uuid,
            extra_key=node.key.extra_key,
            cache_salt=node.key.cache_salt,
            window_pages=ctx.window_tokens // ctx.page_size,
            layout=self._layout,
            swa_layout=self._swa_layout,
            draft_layout=self._draft_layout,
            draft_swa_layout=self._draft_swa_layout,
        )
        if not sent:
            push.why = "send_failed"
        return sent

    def outcome(self, seq: int) -> Optional[bool]:
        push = self._pushes[seq]
        channel = self._ctx.channel
        channel.drain_host_reads()
        stored = channel.victim_reply(seq)
        if stored is not None:
            # The decode answers once its reads settled, or without starting
            # any. A registration still open now is one it had no use for (it
            # reads only the pages it lacks): withdrawn, or it would keep the
            # path host-locked and a push slot taken until its deadline.
            if not stored and not push.why:
                push.why = "decode_declined"
            channel.withdraw_host_reads(push.read_ids)
            return bool(stored and push.registered)
        if time.monotonic() - push.sent_at <= prefill_dram_victim_pusher._ACK_TIMEOUT_S:
            return None
        push.why = "ack_timeout"
        # A silent decode may still read: the pages stay locked until the
        # registrations settle.
        return None if channel.poll_host_reads(push.read_ids) is None else False

    def finish(self, seq: int, stored: bool) -> None:
        push = self._pushes.pop(seq)
        channel = self._ctx.channel
        channel.forget_host_reads(push.read_ids)
        channel.forget_victim(seq)
        unlock_host_path(self._ctx.cache, push.locks)
        if stored:
            self._covered.update(path_nodes(self._ctx.cache, push.leaf))
            self.stats["stored_tokens"] += push.tokens
            self._declined.pop(push.leaf, None)
        else:
            # Not spent for good: a decode without room now may have it later.
            # Decided from what every stage knows, not from this one's reason.
            tries = self._declined.get(push.leaf, 0) + 1
            self._declined[push.leaf] = tries
            if tries <= _MAX_RETRIES and not push.staged:
                self._pushed_len.pop(push.leaf, None)
                self.stats["retried"] += 1
        if self._tracer is not None:
            if stored:
                self._tracer.stored[push.sid] = max(
                    push.tokens, self._tracer.stored.get(push.sid, 0)
                )
            self._tracer.emit(
                "push_done",
                seq=seq,
                sid=push.sid,
                len=push.tokens,
                stored=stored,
                reason="" if stored else push.why or "other_stage",
                secs=round(time.monotonic() - push.sent_at, 2),
            )


class _Pull(msgspec.Struct):
    req: Any
    blocks: List[int]
    swa_blocks: List[int]
    indices: Any = None
    swa_indices: Any = None
    asked_at: float = 0.0
    read_ids: List[str] = msgspec.field(default_factory=list)
    started: bool = False
    failed: bool = False
    # When this stage's share was in host RAM.
    landed_at: Optional[float] = None


class StageRecallOps:
    """Recall side of one stage."""

    def __init__(
        self,
        ctx: DramOffloadWorkerContext,
        *,
        stage: int,
        queued: Callable[[], List[Any]],
        byte_check: Optional[PageByteCheck] = None,
        draft_pools: Tuple[Any, Any] = (None, None),
        recompute_s: Callable[[int, int], Optional[float]] = lambda prefix, tokens: (
            None
        ),
    ) -> None:
        self._ctx = ctx
        self._stage = stage
        self._byte_check = byte_check
        # (prefix, tokens) -> seconds the pipeline takes to compute ``tokens``
        # behind ``prefix``; None without an estimate.
        self._recompute_s = recompute_s
        # Room -> the seconds the pipeline would take to compute what this
        # stage lacks of the offered prefix; None without an estimate.
        self._limit_s: Dict[int, Optional[float]] = {}
        # What a pull takes here, from the ask to the last byte, by the
        # stage's recent pulls.
        self._pull_time = PullTime()
        # With a trace: room -> (started, slow) of its last traced vote.
        self._traced_votes: dict[int, tuple[bool, bool]] = {}
        self._tracer = ctx.tracer
        self._draft_pool, self._draft_swa_pool = draft_pools
        # The requests of the bootstrap queue; the same on every stage at a slot.
        self._queued = queued
        self._window_pages = ctx.window_tokens // ctx.page_size
        self._offered: Dict[int, Tuple[List[int], List[int]]] = {}
        # Room -> the prompt pages its request resumes from without a recall,
        # matched once, at the room's first slot in the bootstrap queue.
        self._covered_pages: Dict[int, int] = {}
        self._pulls: Dict[int, _Pull] = {}
        # Room -> (request, node, receipt) of a committed pull.
        self._pins: Dict[int, Tuple[Any, Any, Any]] = {}
        # Room -> tokens of its recalled prefix, until its request is admitted.
        self.recalled: Dict[int, int] = {}
        self.stats = dict.fromkeys(
            (
                "adopted_backup_tokens",
                "no_memory",
                "refused",
                "ready_timeout",
                # What became of the recalled prefixes: tokens an admitted
                # request resumed from, and tokens it computed all the same.
                "used_tokens",
                "unused_tokens",
                "landed_ms",
                "landed_max_ms",
                # The parts of this stage's estimate of a pull: a stage that
                # votes a recall too slow shows why, with or without a trace.
                "pull_fixed_ms",
                "pull_page_us",
                # Offers dropped without a vote, as covered: as they arrived
                # (the channel's listener thread) or at the room's first slot
                # (``decline``).
                "filtered_offers",
            ),
            0,
        )

    def max_inflight_pages(self) -> int:
        # As the tensor-parallel puller: half the host pool for landings.
        return int(0.5 * self._ctx.host_pool.size) // self._ctx.page_size

    def publish_settled_rooms(self, rooms: Sequence[int]) -> None:
        self._ctx.channel.publish_settled_rooms(rooms)

    def _req(self, room: int) -> Any:
        for req in self._queued():
            if req.bootstrap_room == room:
                return req
        return None

    def covered(self, room: int) -> int:
        covered = self._covered_pages.get(room)
        if covered is None:
            req = self._req(room)
            covered = (
                covered_pages(self._ctx.cache, req=req, page_size=self._ctx.page_size)
                if req is not None
                else 0
            )
            self._covered_pages[room] = covered
            # From here on the channel drops a covered offer as it arrives.
            self._ctx.channel.note_covered_prefix(room, covered)
        return covered

    def held_offer(self, room: int) -> int:
        if room not in self._offered:
            offer = self._ctx.channel.take_prefix_offer(room)
            if offer is None:
                return 0
            self._offered[room] = offer
            if self._tracer is not None:
                self._tracer.emit(
                    "recall_offer",
                    room=room,
                    pages=len(offer[0]),
                    swa_pages=len(offer[1]),
                )
        return len(self._offered[room][0])

    def decline(self, room: int) -> None:
        offered = self._offered.pop(room, None)
        if self._tracer is not None and offered is not None:
            self._tracer.emit(
                "recall_decision",
                room=room,
                pages=len(offered[0]),
                decision="filtered",
                covered=self._covered_pages.get(room),
            )
        self._ctx.channel.decline_prefix_offer(room)
        self._count_filtered_offers()

    def _count_filtered_offers(self) -> None:
        # The channel counts the drops of both threads.
        self.stats["filtered_offers"] = self._ctx.channel.filtered_offers

    def offer(self, room: int) -> int:
        if not self.held_offer(room):
            return 0
        blocks, swa_blocks = self._offered[room]
        req = self._req(room)
        if req is None:
            # The offer can arrive before the request reaches this stage.
            return 0
        peers = self._ctx.channel.stage_decode_peers(room)
        if peers is None or len(peers[1]) < peers[0]:
            # The offer comes with the first decode rank's request, and a
            # stage asks the rank that hosts its pool, whose request may not
            # be in yet: asked then, the stage gave the recall up for every
            # stage (seen once: 131072 tokens computed again). The room
            # leaves bootstrap only once every decode rank asked anyway.
            return 0
        page = self._ctx.page_size
        if not 0 < len(blocks) * page <= offer_limit(req=req, page_size=page) or len(
            swa_blocks
        ) != min(len(blocks), self._window_pages):
            # Nothing to resume from: every stage sees the same offer and the
            # same request, so each lets the room leave bootstrap by itself.
            if self._tracer is not None:
                self._tracer.emit(
                    "recall_decision",
                    room=room,
                    pages=len(blocks),
                    decision="rejected",
                    reason="offer_not_resumable",
                    prompt=len(req.origin_input_ids),
                )
            self.resolve(room)
            return 0
        return len(blocks)

    def lacks(self, room: int, pages: int) -> bool:
        req = self._req(room)
        if req is None:
            return False
        tokens = pages * self._ctx.page_size
        key = prefix_radix_key(req=req, num_tokens=tokens)
        match = self._ctx.cache.match_prefix(MatchPrefixParams(key=key))
        if self._tracer is not None:
            self._tracer.emit(
                "recall_eval",
                room=room,
                sid=offload_trace.sid(req.origin_input_ids),
                offered=tokens,
                device=match.device_prefix_len,
                host=match.host_hit_length,
            )
        own = match.device_prefix_len + match.host_hit_length
        self._limit_s[room] = (
            self._recompute_s(own, tokens - own) if own < tokens else None
        )
        return own < tokens

    def too_slow(self, room: int, pages: int, started: bool) -> bool:
        limit = self._limit_s.get(room)
        if limit is None:
            return False
        if not started:
            # Without a pull so far there is nothing to expect: it is begun.
            seconds = self._pull_time.seconds(pages)
        else:
            pull = self._pulls.get(room)
            waiting = pull is not None and pull.landed_at is None
            seconds = time.monotonic() - pull.asked_at if waiting else None
        slow = seconds is not None and seconds > limit
        if self._tracer is not None:
            self._trace_vote(room, pages, started, seconds, limit, slow)
        return slow

    def _trace_vote(
        self,
        room: int,
        pages: int,
        started: bool,
        seconds: Optional[float],
        limit: float,
        slow: bool,
    ) -> None:
        """What this stage's vote on a recall rests on. It is asked every
        slot: one line when first asked before the pull, one when that answer
        changes, one when the pull has taken too long. ``seconds``: before
        the pull, what it is expected to take (``fixed`` plus ``page_ms`` a
        page, up to the largest recent pull); during it, the time gone by
        since the ask."""
        if (started and not slow) or self._traced_votes.get(room) == (started, slow):
            return
        self._traced_votes[room] = (started, slow)
        fixed, per_page = self._pull_time.parts or (None, None)
        self._tracer.emit(
            "recall_time",
            room=room,
            pages=pages,
            started=started,
            seconds="" if seconds is None else round(seconds, 3),
            limit=round(limit, 3),
            slow=slow,
            fixed="" if fixed is None else round(fixed, 3),
            page_ms="" if per_page is None else round(1e3 * per_page, 4),
        )

    def _publish_pull_time(self) -> None:
        fixed, per_page = self._pull_time.parts
        self.stats["pull_fixed_ms"] = round(1e3 * fixed, 1)
        self.stats["pull_page_us"] = round(1e6 * per_page, 1)

    def skipped(self) -> None:
        if self._pull_time.parts is not None:
            self._pull_time.shrink(_ESTIMATE_DECAY)
            self._publish_pull_time()

    def note_admitted(self, req: Any) -> None:
        """At a request's first checkpoint: what it was served from."""
        recalled = self.recalled.pop(req.bootstrap_room, None)
        if recalled is None:
            return
        cached = req.cached_tokens_device + req.cached_tokens_host
        self.stats["used_tokens"] += min(cached, recalled)
        self.stats["unused_tokens"] += max(0, recalled - cached)

    def _failed(self, room: int, reason: str) -> None:
        if self._tracer is not None:
            self._tracer.emit("recall_failed_here", room=room, reason=reason)

    def start(self, room: int, pages: int) -> bool:
        ctx = self._ctx
        req = self._req(room)
        offered = self._offered.pop(room, None)
        if req is None or offered is None or len(offered[0]) != pages:
            self._failed(room, "request_or_offer_gone")
            return False
        pull = _Pull(req=req, blocks=offered[0], swa_blocks=offered[1])
        self._pulls[room] = pull
        page = ctx.page_size
        for pool, tokens, component in (
            (ctx.host_pool, pages * page, ComponentType.FULL),
            (ctx.swa_host_pool, len(pull.swa_blocks) * page, ComponentType.SWA),
        ):
            if not tokens:
                continue
            short = max(0, tokens - pool.available_size())
            if short:
                ctx.cache.evict_host(short, component)
            indices = pool.alloc(tokens)
            if indices is None:
                self.stats["no_memory"] += 1
                self._failed(room, f"no_host_memory_{component.name.lower()}")
                return False
            if component == ComponentType.FULL:
                pull.indices = indices
            else:
                pull.swa_indices = indices
        pull.asked_at = time.monotonic()
        return ctx.channel.ask_stage_prefix_pull(room, 0, pages, stage=self._stage)

    def outcome(self, room: int) -> Optional[bool]:
        pull = self._pulls[room]
        channel = self._ctx.channel
        if not pull.started:
            ready = channel.prefix_ready(room)
            if ready is None:
                if time.monotonic() - pull.asked_at > _READY_TIMEOUT_S:
                    if not pull.failed:
                        self._failed(room, "ready_timeout")
                    self.stats["ready_timeout"] += not pull.failed
                    pull.failed = True
                    return False
                return None
            pull.started = True
            self.stats["refused"] += bool(ready.refused)
            pull.failed = ready.refused or not self._start_reads(room, pull, ready)
            if pull.failed:
                self._failed(
                    room, "decode_refused" if ready.refused else "read_not_started"
                )
        channel.drain_host_reads()
        done = channel.poll_host_reads(pull.read_ids)
        if done is None:
            return None
        if not done and not pull.failed and self._tracer is not None:
            self._tracer.emit_on_change(
                f"read:{room}",
                "failed",
                "recall_failed_here",
                room=room,
                reason="read_failed",
            )
        if done and pull.landed_at is None:
            pull.landed_at = time.monotonic()
            # A pull whose reads never started is done at once and moved nothing:
            # its time is not a pull's.
            if not pull.failed:
                self._note_landing(room, pull)
        return bool(done) and not pull.failed

    def _note_landing(self, room: int, pull: _Pull) -> None:
        """What the pull that just landed took: for the estimate, the trace and
        the counters."""
        took = pull.landed_at - pull.asked_at
        self._pull_time.landed(len(pull.blocks), took)
        self._publish_pull_time()
        if self._tracer is not None:
            self._tracer.emit(
                "recall_landed",
                room=room,
                pages=len(pull.blocks),
                took=round(took, 3),
            )
        ms = round(1e3 * took, 1)
        self.stats["landed_ms"] += ms
        self.stats["landed_max_ms"] = max(self.stats["landed_max_ms"], ms)

    def _start_reads(self, room: int, pull: _Pull, ready: Any) -> bool:
        ctx = self._ctx
        if ready.has_window != bool(pull.swa_blocks):
            return False
        reads = [
            (
                False,
                ready.uuid,
                ready.endpoint,
                pull.blocks,
                ctx.host_pool,
                pull.indices,
            )
        ]
        if pull.swa_blocks:
            reads.append(
                (
                    True,
                    ready.swa_uuid,
                    ready.swa_endpoint,
                    pull.swa_blocks,
                    ctx.swa_host_pool,
                    pull.swa_indices,
                )
            )
        # A draft sidecar lands at the host page ids of the landing it
        # belongs to; the decode must have registered every sidecar this
        # stage has, or the draft would read pages nobody wrote.
        sidecars = (
            (False, self._draft_pool, ready.draft_endpoint),
            (True, self._draft_swa_pool, ready.draft_swa_endpoint),
        )
        for swa, pool, endpoint in sidecars:
            source = [r for r in reads if r[0] == swa]
            if pool is None or not source:
                continue
            if not endpoint:
                return False
            _, uuid, _, remote, source_pool, indices = source[0]
            reads.append((swa, uuid, endpoint, remote, source_pool, indices, True))
        for swa, uuid, endpoint, remote, pool, indices, *draft in reads:
            source = _pool_of(swa, bool(draft))
            read_id = ctx.channel.prefix_req_id(room, **source)
            if not ctx.channel.start_host_read(
                read_id,
                uuid,
                endpoint,
                remote,
                host_page_ids(pool, indices),
                **source,
            ):
                return False
            pull.read_ids.append(read_id)
        return True

    def _free(self, pull: _Pull) -> None:
        if pull.indices is not None:
            self._ctx.host_pool.free(pull.indices)
        if pull.swa_indices is not None:
            self._ctx.swa_host_pool.free(pull.swa_indices)

    def commit(self, room: int) -> None:
        ctx = self._ctx
        pull = self._pulls.pop(room)
        ctx.channel.forget_host_reads(pull.read_ids)
        if self._req(room) is not pull.req:
            # The request left the queue: nothing resumes from these pages.
            self._free(pull)
            return
        if self._byte_check is not None:
            tokens = list(pull.req.origin_input_ids[: len(pull.blocks) * ctx.page_size])
            scope = (pull.req.extra_key, pull.req.cache_salt)
            self._byte_check.verify(
                scope,
                tokens,
                ctx.host_pool,
                host_page_ids(ctx.host_pool, pull.indices),
                "full",
            )
            if pull.swa_blocks:
                self._byte_check.verify(
                    scope,
                    tokens,
                    ctx.swa_host_pool,
                    host_page_ids(ctx.swa_host_pool, pull.swa_indices),
                    "window",
                )
            if self._draft_pool is not None:
                self._byte_check.verify(
                    scope,
                    tokens,
                    self._draft_pool,
                    host_page_ids(ctx.host_pool, pull.indices),
                    "draft",
                )
            if pull.swa_blocks and self._draft_swa_pool is not None:
                self._byte_check.verify(
                    scope,
                    tokens,
                    self._draft_swa_pool,
                    host_page_ids(ctx.swa_host_pool, pull.swa_indices),
                    "draft window",
                )
        node, _ = insert_host_prefix(
            ctx.cache,
            prefix_radix_key(req=pull.req, num_tokens=len(pull.blocks) * ctx.page_size),
            pull.indices,
            ctx.page_size,
            swa_indices=pull.swa_indices,
            stats=self.stats,
        )
        if node is not None:
            receipt = ctx.cache.inc_host_lock_ref(node).to_dec_params()
            self._pins[room] = (pull.req, node, receipt)
            self.recalled[room] = len(pull.blocks) * ctx.page_size
            if len(self.recalled) > _REMEMBERED_RECALLS:
                # Of requests that ended without being admitted.
                del self.recalled[next(iter(self.recalled))]

    def abandon(self, room: int) -> None:
        pull = self._pulls.pop(room, None)
        if pull is not None:
            # Every stage's read has settled: the verdict needed each outcome.
            self._ctx.channel.forget_host_reads(pull.read_ids)
            self._free(pull)

    def resolve(self, room: int) -> None:
        self._offered.pop(room, None)
        self._ctx.channel.resolve_prefix_pull(room)

    # ----- from the hooks --------------------------------------------------------

    def unpin_departed(self, queued_reqs: List[Any]) -> None:
        """Unlock the paths of requests no longer queued; queue membership is
        the same on every stage at a slot."""
        queued = {id(req) for req in queued_reqs}
        for room, (req, node, receipt) in list(self._pins.items()):
            if id(req) not in queued:
                del self._pins[room]
                self._ctx.cache.dec_host_lock_ref(node, receipt)

    def drop_departed(self, queued_reqs: List[Any]) -> None:
        queued = {req.bootstrap_room for req in queued_reqs}
        for rooms in (self._offered, self._limit_s, self._traced_votes):
            for room in [room for room in rooms if room not in queued]:
                del rooms[room]
        # Matched again if the request comes back; queue membership is the
        # same on every stage at a slot.
        for room in [room for room in self._covered_pages if room not in queued]:
            del self._covered_pages[room]
            self._ctx.channel.forget_covered_prefix(room)
        self._count_filtered_offers()

    def holds_host_landing_pages(self) -> bool:
        return bool(self._pulls)

    def release_all(self) -> None:
        if self._pulls:
            raise RuntimeError("stage recalls are in flight; the engine is not idle")
        self._offered.clear()
        for room in self._covered_pages:
            self._ctx.channel.forget_covered_prefix(room)
        self._covered_pages.clear()
        for room, (_, node, receipt) in list(self._pins.items()):
            del self._pins[room]
            self._ctx.cache.dec_host_lock_ref(node, receipt)
        self.recalled.clear()
