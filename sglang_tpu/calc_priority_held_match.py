# SPDX-License-Identifier: Apache-2.0
"""Held calc_priority matches on the Rust TreeCore (SGLANG_TPU_CALC_PRIORITY_HELD_MATCH=1).

Why: shortest-prefill-first (DSV4.1 c256, SGLANG_PREFILL_SPF=1) re-matches every
     waiting request in every SchedulePolicy.calc_priority pass. On the Rust
     TreeCore each match copies the request's whole prompt into the binding
     and walks it natively, so the pass cost grows with the number of waiting
     requests times their prompt length at the extend boundary.
     Between two passes a waiting request's match almost
     never changes: other requests' inserts extend their own sessions.
How: the TPU Rust core (RustTpuTreeCore) keeps, per waiting request, the
     result of its last match in a calc_priority pass. In the next pass the
     same key (same token array object, same capped length and namespace)
     reuses that result when no tree change since can alter it, and the native
     core applies only the match's side effects on the tree (touch_match_path:
     component LRUs and the path's access ticks, exactly what match_prefix does
     after a walk that splits nothing). Every native call goes through an
     observing proxy:
       * an insert drops each held match whose key has the inserted key's page
         at its matched end (a superset of the inserts that could extend it);
       * an eviction makes each held match re-check that its deepest node is
         still a live device node (leaves go first, so a live deepest node
         means a live path);
       * lock changes, matches (a split keeps the deeper node's id and length)
         and read-only calls change nothing a held result reads;
       * any other native call drops every held match.
     A key is the same when it is the same token array object with the same
     length (token arrays are never edited in place; multimodal requests, which
     may be, are not held). No hold is taken
     or reused while an insert is suspended between its native steps.
     Only on a FULL-only, unigram, non-HiCache tree, and only with an extension
     that has touch_match_path; otherwise the core matches as before (logged).
     An AROUND hook on SchedulePolicy.calc_priority scopes the pass and drops
     the held matches of requests that left the waiting queue.
Early priming (SGLANG_TPU_EARLY_ADMIT_PREMATCH, sglang_tpu/early_admit.py): the
     same walks can be taken ahead, in the scheduler's idle result wait, through
     prime(); a hold then also serves the admission loop's match (kind "a", the
     capped key of Req.init_next_round_input) inside an admission scope. Holds
     are keyed per (request, kind), so a priority-pass hold ("p") is never
     displaced by an admission one. An admission hold also matches a different
     token array object with provably equal content, in O(1) (_content_stamp):
     priming walks req.origin_input_ids while the admission match walks
     req.full_untruncated_fill_ids, which Req.refresh_fill_ids rebuilds as a
     fresh copy (origin_input_ids + output_ids) on a request's first admission
     attempt. A content compare of the two (CPython compares buffer views
     element by element) is linear in the prompt length.
Upstream PR or issue: none (touch_match_path is a new Rust binding).
Remove when: the native core keeps its own held matches for the priority pass.
"""

from __future__ import annotations

import collections
import logging
import weakref
from typing import Optional

logger = logging.getLogger(__name__)

_LOG_EVERY_PASSES = 5000

# Native calls that change nothing a held FULL-only match result reads.
_NEUTRAL = frozenset(
    {
        # A walk's split keeps the deeper node's id and its end; it also
        # touches, which no result reads.
        "match_prefix",
        "match_full_device_prefix",
        "touch_match_path",
        # The FULL match validator reads device / host values, not lock refs.
        "inc_lock_ref",
        "dec_lock_ref",
        "inc_full_pin",
        "dec_full_pin",
        # Eviction candidate selection; the eviction itself is evict_device_leaf.
        "start_joint_eviction",
        "next_joint_eviction_victim",
        "end_joint_eviction",
        "evict_device_start",
        "evict_device_end",
        # Read only.
        "all_mamba_values_flatten",
        "all_values_flatten",
        "collect_full_device_indices",
        "collect_path_info",
        "component_evictable_size",
        "component_has_host_value_only",
        "component_protected_size",
        "dfs_weight_order",
        "empty_match_result",
        "enable_external_cache_linker",
        "enable_hicache",
        "enable_storage",
        "evictable_size",
        "full_evictable_size",
        "full_protected_size",
        "get_component_device_value",
        "get_hash_values",
        "get_last_hash_value",
        "get_node_key_lengths",
        "get_prefix_hash_values",
        "has_ongoing_insert",
        "has_swa_host_pool",
        "is_full_device_evicted",
        "is_host_memory_buffer_only",
        "is_root",
        "is_write_back",
        "is_write_through_compatible",
        "node_backuped",
        "pretty_print",
        "protected_size",
        "root_node_handle",
        "rotation_base_of",
        "sanity_check",
        "take_events",
        "total_size",
        "walk_for_kv_canary",
        "write_through_threshold",
    }
)
# Removes FULL device values (driven node by node by the cache's evict()).
_EVICT = frozenset({"evict_device_next_node", "evict_device_leaf"})
_INSERT_BEGIN = frozenset({"begin_insert", "insert"})
_INSERT_STEP = frozenset({"resume_insert", "end_insert"})


def _content_stamp(req, tokens, admitting: bool):
    """An O(1) description of ``tokens``' content in terms of the request's own
    arrays, or None when it cannot be proven: (origin, n_origin, output,
    n_output) meaning tokens == origin[:n_origin] + output[:n_output], where
    origin is req.origin_input_ids and output req.output_ids (None when
    n_output is 0), held by identity.

    Two equal stamps (_same_content) mean equal content because of the request
    array contract, which Req.refresh_fill_ids already relies on:
      * origin_input_ids is never edited in place; every writer assigns a new
        array: truncation at intake (managers/utils.py, before the queue),
        multimodal padding (Scheduler: mm requests are never held), the abort
        stub (Req.set_finish_with_abort: a new object, finished later),
        the OCR document-reuse prompt rewrite (models/unlimited_ocr_v2_support:
        new object, and multimodal);
      * output_ids is append-only (Req.__init__), so the same object with the
        same length has the same content; a reset assigns a new array
        (Req.reset_for_retract with input_embeds, the PD prefill requeue in
        disaggregation/prefill.py). The one in-place rewrite
        (Req._check_vocab_boundary_finish) finishes the request: never held;
      * full_untruncated_fill_ids == origin_input_ids + output_ids whenever
        Req.refresh_fill_ids has just run (the admission match of
        Req.init_next_round_input runs right after it): it extends only by
        output tokens past its length and rebuilds whenever the lengths
        disagree (fresh request, retraction, abort), and every writer that
        changes origin values at the same length also resets it (session /
        multimodal paths). Writers that set it otherwise are DLLM (excluded
        here: its fill carries a mask block) and the OCR document reuse
        (multimodal, never held); PD decode assigns origin + output.
        Chunked prefill writes none of these arrays (only prefix / extend
        bounds; the key cap is checked). The one in-place edit of origin and
        fill, streaming session continuation (session_controller
        _share_token_arrays: trim + extend), runs for a new Req after the old
        one finished: holds never cross Reqs (req_ref), and a finished Req is
        never matched through a hold. Streaming output trimming assigns a new
        output array.
    The fill-array form is only taken inside an admission scope (not while
    priming), with the lengths checked: len(fill) == n_origin + n_output."""
    origin = req.origin_input_ids
    if tokens is origin:
        return (origin, len(origin), None, 0)
    if admitting and tokens is req.full_untruncated_fill_ids and not req.is_dllm():
        out = req.output_ids
        n_out = len(out)
        if len(tokens) == len(origin) + n_out:
            return (origin, len(origin), out if n_out else None, n_out)
    return None


def _same_content(a, b) -> bool:
    """Whether two _content_stamp results prove equal content (O(1))."""
    return (
        a is not None
        and b is not None
        and a[0] is b[0]
        and a[1] == b[1]
        and a[3] == b[3]
        and (a[3] == 0 or a[2] is b[2])
    )


KIND_PRIORITY = "p"
KIND_ADMISSION = "a"


class _Hold:
    """One waiting request's last calc_priority match result on this core."""

    __slots__ = (
        "req_ref",
        "tokens",
        "tokens_len",
        "raw_len",
        "raw_aligned",
        "extra_key",
        "cache_salt",
        "result",
        "node",
        "matched",
        "epoch",
        "evict_seq",
        "valid",
        "kind",
        "stamp",
    )


class _ObservedBinding:
    """The native binding with every call classified for the held matches."""

    def __init__(self, binding, state: HeldMatchState):
        object.__setattr__(self, "_inner", binding)
        object.__setattr__(self, "_state", state)

    def __getattr__(self, name):
        attr = getattr(self._inner, name)
        if not callable(attr) or name.startswith("__"):
            return attr
        state = self._state
        if name in _NEUTRAL:
            wrapped = attr
        elif name in _EVICT:

            def wrapped(*a, _f=attr, **k):
                state.evict_seq += 1
                return _f(*a, **k)

        elif name in _INSERT_BEGIN:

            def wrapped(*a, _f=attr, _n=name, **k):
                state.on_native_insert_begin(_n)
                return _f(*a, **k)

        elif name in _INSERT_STEP:

            def wrapped(*a, _f=attr, _n=name, **k):
                state.on_native_insert_step(_n)
                return _f(*a, **k)

        else:

            def wrapped(*a, _f=attr, _n=name, **k):
                state.drop_all(_n)
                return _f(*a, **k)

        # Cache the classified callable for the next lookup.
        object.__setattr__(self, name, wrapped)
        return wrapped

    def __setattr__(self, name, value):
        setattr(self._inner, name, value)


class HeldMatchState:
    """The held matches of one Rust TreeCore and the tree-change bookkeeping."""

    def __init__(self, core, page_size: int):
        self.core = core
        self.page_size = page_size
        self.epoch = 0
        self.evict_seq = 0
        self.in_pass = 0
        # Kind of the innermost scope: "p" (calc_priority pass) or "a"
        # (admission-loop match); holds are keyed by (id(req), kind).
        self._kinds: list[str] = []
        self.holds: dict[tuple, _Hold] = {}
        self._insert_checked = False
        self._insert_ongoing = False
        self.passes = 0
        # Counters. "reused"/"rewalked" (and the "_a" admission split) count the
        # pass's and the admission loop's matches only; priming walks count as
        # "prime_walked[_<kind>]", priming finds of a valid hold as
        # "prime_held[_<kind>]". Admission hit rate: reused_a / (reused_a +
        # rewalked_a).
        self.counts = collections.Counter()
        self.drop_reasons = collections.Counter()
        self._priming = False

    # ---- tree changes ----------------------------------------------------

    def drop_all(self, reason: str) -> None:
        self.epoch += 1
        if self.holds:
            self.drop_reasons[reason] += 1
        self.holds.clear()

    def on_insert(self, key) -> None:
        """Before an insert of ``key``: drop every held match it may extend.

        A held match ends at ``matched`` tokens of its key. An insert can only
        lengthen it by adding the key's next page under the held match's
        deepest node, which needs the inserted key to carry that page at the
        same offset; this checks the page alone (a superset)."""
        self._insert_checked = True
        if not self.holds:
            return
        page = self.page_size
        tokens = key.token_ids
        n = key._raw_len()
        n -= n % page
        dropped = []
        for rid, h in self.holds.items():
            m = h.matched
            end = m + page
            if end <= n and end <= h.raw_aligned and tokens[m:end] == h.tokens[m:end]:
                dropped.append(rid)
        for rid in dropped:
            del self.holds[rid]
        self.counts["dropped_insert"] += len(dropped)

    def on_native_insert_begin(self, name: str) -> None:
        if self._insert_checked:
            self._insert_checked = False
            self._insert_ongoing = True
        else:
            self.drop_all(f"unchecked {name}")
            self._insert_ongoing = name == "begin_insert"

    def on_native_insert_step(self, name: str) -> None:
        if not self._insert_ongoing:
            self.drop_all(f"unchecked {name}")
        if name == "end_insert":
            self._insert_ongoing = False

    # ---- the pass --------------------------------------------------------

    def begin_pass(self) -> None:
        self.begin_scope(KIND_PRIORITY)

    def begin_scope(self, kind: str) -> None:
        """Enter a scope whose matches consult and take holds of ``kind``."""
        self.in_pass += 1
        self._kinds.append(kind)

    def end_scope(self) -> None:
        self.in_pass -= 1
        self._kinds.pop()

    def end_pass(self, waiting) -> None:
        self.end_scope()
        if self.in_pass:
            return
        live = {id(r) for r in waiting}
        for key in [key for key in self.holds if key[0] not in live]:
            del self.holds[key]
        self.passes += 1
        if self.passes % _LOG_EVERY_PASSES == 0:
            logger.info(
                "[calc_priority_held] passes=%d holds=%d %s drop_all=%s",
                self.passes,
                len(self.holds),
                dict(self.counts),
                dict(self.drop_reasons),
            )

    def _alive(self, node) -> bool:
        try:
            return not self.core._binding.is_full_device_evicted(node)
        except Exception:  # noqa: BLE001 - a removed node id does not resolve
            return False

    def _admitting(self) -> bool:
        """Inside the admission loop's own match (an admission scope, not a
        priming walk): the fill array has just been refreshed."""
        return (
            not self._priming
            and bool(self._kinds)
            and self._kinds[-1] == KIND_ADMISSION
        )

    def match(self, params, walk):
        """match_prefix inside a calc_priority pass: the held result when it
        still holds, else ``walk(params)`` (held for the next pass)."""
        req = params.req
        key = params.key
        if (
            req.finished()
            or params.ignore_swa_kv_miss
            or key.is_bigram
            # Multimodal prompts may rewrite token ids in place (as for the
            # radix match memo, whose same-array contract this shares).
            or req.multimodal_inputs is not None
            # A suspended insert may still publish pages its begin-time
            # check could not see for holds taken now.
            or self._insert_ongoing
        ):
            return walk(params)
        kind = self._kinds[-1] if self._kinds else KIND_PRIORITY
        rid = (id(req), kind)
        h = self.holds.get(rid)
        tokens = key.token_ids
        raw_len = key._raw_len()
        if h is not None:
            if self._hold_valid(h, req, key, tokens, raw_len):
                h.evict_seq = self.evict_seq
                self.core._binding.touch_match_path(h.node)
                result = h.result._replace(
                    window_host_hit_lengths=dict(h.result.window_host_hit_lengths)
                )
                if not self._priming:
                    self.counts["reused"] += 1
                    if kind != KIND_PRIORITY:
                        self.counts["reused_" + kind] += 1
                return result
            del self.holds[rid]
        if not self._priming:
            self.counts["rewalked"] += 1
            if kind != KIND_PRIORITY:
                self.counts["rewalked_" + kind] += 1
        result = walk(params)
        page = self.page_size
        raw_aligned = raw_len - raw_len % page
        matched = result.full_kv_hit_length
        if (
            raw_aligned >= page
            and matched == result.device_prefix_len
            and matched % page == 0
            and not result.host_hit_length
            and result.best_match_node == result.last_device_node
        ):
            h = _Hold()
            h.req_ref = weakref.ref(req)
            h.tokens = tokens
            h.tokens_len = len(tokens)
            h.raw_len = raw_len
            h.raw_aligned = raw_aligned
            h.extra_key = key.extra_key
            h.cache_salt = key.cache_salt
            # A repeat walk splits nothing, so it emits no cache action.
            h.result = result._replace(cache_actions=[])
            h.node = result.best_match_node
            h.matched = matched
            h.epoch = self.epoch
            h.evict_seq = self.evict_seq
            h.kind = kind
            h.stamp = (
                _content_stamp(req, tokens, self._admitting())
                if kind == KIND_ADMISSION
                else None
            )
            self.holds[rid] = h
        return result

    def _hold_valid(self, h: _Hold, req, key, tokens, raw_len: int) -> bool:
        """Whether a hold still gives what a walk of ``key`` would return.
        O(1): no token content is compared."""
        if not (
            h.req_ref() is req
            and h.epoch == self.epoch
            and h.tokens_len == len(tokens)
            and h.raw_len == raw_len
            and h.extra_key == key.extra_key
            and h.cache_salt == key.cache_salt
        ):
            return False
        if h.tokens is not tokens and not (
            # A different array object: admission holds accept it when both
            # are provably the request's own content (_content_stamp);
            # priority holds keep the same-object rule.
            h.kind == KIND_ADMISSION
            and _same_content(h.stamp, _content_stamp(req, tokens, self._admitting()))
        ):
            return False
        return h.evict_seq == self.evict_seq or self._alive(h.node)

    def _primable(self, params) -> bool:
        req = params.req
        key = params.key
        return not (
            req is None
            or req.finished()
            or params.ignore_swa_kv_miss
            or key.is_bigram
            or req.multimodal_inputs is not None
            or self._insert_ongoing
        )

    def has_valid_hold(self, params, kind: str) -> bool:
        """Read-only: whether a match of ``params`` in a ``kind`` scope would
        reuse a hold now (no touch, nothing dropped)."""
        if not self._primable(params):
            return False
        h = self.holds.get((id(params.req), kind))
        key = params.key
        return h is not None and self._hold_valid(
            h, params.req, key, key.token_ids, key._raw_len()
        )

    def prime(self, params, kind: str, apply_actions) -> str:
        """Take the walk a later ``kind`` match of ``params`` would take, now,
        so that match reuses it (early priming, sglang_tpu/early_admit.py).

        Returns "held" (a valid hold already exists: nothing is done, so the
        path is not touched twice), "skip" (not holdable), "split" (the walk
        would split a node: not primed) or "walked". The walk is the core's own
        (HeldMatchMixin.match_prefix inside a scope of ``kind``); its cache
        actions go to ``apply_actions`` exactly as UnifiedRadixCache._match_tree
        applies them. Finalizers run at the real match, on the reused result.

        Only a walk that splits nothing is primed (read-only FULL probe first):
        a split refreshes the unmatched suffix's access tick, which the later
        reuse would not repeat. A non-splitting walk only touches the matched
        path, and the reuse at the pass touches that path again, so every path
        the pass matches ends with the same recency as without priming."""
        if not self._primable(params):
            self.counts["prime_skip"] += 1
            return "skip"
        if self.has_valid_hold(params, kind):
            self.counts["prime_held"] += 1
            self.counts["prime_held_" + kind] += 1
            return "held"
        matched, _node, node_end = self.core.match_full_device_prefix(params.key)
        if node_end > matched:
            self.counts["prime_split"] += 1
            return "split"
        self.begin_scope(kind)
        self._priming = True
        try:
            result = self.core.match_prefix(params)
        finally:
            self._priming = False
            self.end_scope()
        apply_actions(result.cache_actions)
        self.counts["prime_walked"] += 1
        self.counts["prime_walked_" + kind] += 1
        return "walked"


def held_match_ineligible(core, params) -> Optional[str]:
    """Why held calc_priority matches cannot run on this Rust core, or None."""
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    if not hasattr(core._bindings.RustUnifiedTreeCoreBinding, "touch_match_path"):
        return "the Rust TreeCore extension has no touch_match_path"
    if core.is_eagle:
        return "bigram (EAGLE) keys"
    if core.enable_hicache:
        return "HiCache"
    components = set(params.tree_components or ())
    if components and components != {ComponentType.FULL}:
        return f"components {sorted(str(c) for c in components)} (FULL only)"
    if params.tree_slots is not None and len(params.tree_slots) != 1:
        return f"{len(params.tree_slots)} tree slots (FULL only)"
    return None


class HeldMatchMixin:
    """Over RustTpuTreeCore: held calc_priority matches (module docstring)."""

    def __init__(self, params):
        super().__init__(params)
        self._held_match = None
        reason = held_match_ineligible(self, params)
        if reason is not None:
            logger.warning("SGLANG_TPU_CALC_PRIORITY_HELD_MATCH=1 inactive: %s", reason)
            return
        state = HeldMatchState(self, params.page_size)
        self._binding = _ObservedBinding(self._binding, state)
        self.kv_events._binding = self._binding
        self._held_match = state
        logger.info(
            "SGLANG_TPU_CALC_PRIORITY_HELD_MATCH=1: held priority-pass matches on"
        )

    def match_prefix(self, params):
        state = self._held_match
        if state is None or not state.in_pass or params.req is None:
            return super().match_prefix(params)
        return state.match(params, super().match_prefix)

    def begin_insert(self, params):
        state = self._held_match
        if state is None:
            return super().begin_insert(params)
        state.on_insert(params.key)
        try:
            return super().begin_insert(params)
        finally:
            # The checked insert is the one native begin_insert just started.
            state._insert_checked = False

    def set_hicache_enabled(self) -> None:
        state = self._held_match
        super().set_hicache_enabled()
        if state is not None:
            state.drop_all("set_hicache_enabled")
            self._held_match = None
            logger.warning("SGLANG_TPU_CALC_PRIORITY_HELD_MATCH=1 inactive: HiCache")


def _state_of(policy) -> Optional[HeldMatchState]:
    core = getattr(getattr(policy, "tree_cache", None), "tree_core", None)
    return getattr(core, "_held_match", None)


def scoped_calc_priority(original, policy, *args, **kwargs):
    """AROUND SchedulePolicy.calc_priority: the pass the held matches serve."""
    state = _state_of(policy)
    if state is None:
        return original(policy, *args, **kwargs)
    if args:
        waiting = list(args[0])
        args = (waiting,) + args[1:]
    else:
        waiting = list(kwargs.get("waiting", ()))
        kwargs["waiting"] = waiting
    state.begin_pass()
    try:
        return original(policy, *args, **kwargs)
    finally:
        state.end_pass(waiting)


def held_state_of_cache(tree_cache) -> Optional[HeldMatchState]:
    core = getattr(tree_cache, "tree_core", None)
    return getattr(core, "_held_match", None)


def scoped_admission_match(original, req, *args, **kwargs):
    """AROUND Req.init_next_round_input (early priming on): a match against a
    tree cache consults the request's admission hold (kind "a")."""
    tree_cache = args[0] if args else kwargs.get("tree_cache")
    state = held_state_of_cache(tree_cache) if tree_cache is not None else None
    if state is None:
        return original(req, *args, **kwargs)
    state.begin_scope(KIND_ADMISSION)
    try:
        return original(req, *args, **kwargs)
    finally:
        state.end_scope()


def hook_specs() -> list[tuple]:
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.envs import envs

    if not envs.SGLANG_TPU_CALC_PRIORITY_HELD_MATCH.get():
        return []
    specs = [
        (
            "sglang.srt.managers.schedule_policy.SchedulePolicy.calc_priority",
            scoped_calc_priority,
            HookType.AROUND,
        )
    ]
    if envs.SGLANG_TPU_EARLY_ADMIT_PREMATCH.get():
        specs.append(
            (
                "sglang.srt.managers.schedule_batch.Req.init_next_round_input",
                scoped_admission_match,
                HookType.AROUND,
            )
        )
    return specs
