"""Hand a compiled step's donated KV outputs back to the KV pool.

``copy_`` writes each output into its live pool tensor, so every holder of the
old tensor object sees the update. On TPU each copy costs a dispatch, and a
decode cycle hands back dozens of KV tensors. When nothing
but the pool holds the old tensor, nobody can observe its identity, and
replacing the pool's own reference (``set_state``) is the same update with no
tensor op at all.

Only pools that opt in (``supports_kv_swap = True``) take it: ``get_state``
must return a fresh list and ``set_state`` must only store the given tensors in
their slots (no aliasing structures rebuilt). The reference count below is
calibrated on exactly that contract. Per tensor, the swap needs:

- a base tensor whose storage provably no other tensor shares (a view holds
  the base only on the C++ side, so the storage use count is the view check;
  storage that cannot be inspected counts as shared);
- a Python reference count of exactly the pool slot plus this module's own
  bookkeeping (lower or higher both fall back);
- a replacement of the same form: base tensor, same shape, dtype, strides,
  storage offset, device and inference flag, so the pool keeps the layout the
  executable was traced on.

Anything else falls back to ``copy_`` for that tensor. Either way the pool ends up holding the same values. Holders the
interpreter cannot see (weak references, C++-side TensorImpl holders) are out of
scope: DSV4.1's pool has none on today's path (audited for the opt-in).
"""

from __future__ import annotations

import logging
import sys
import time
import weakref
from collections.abc import Sequence

import torch

logger = logging.getLogger(__name__)

# References to an old tensor while ``_unheld`` inspects it when only the pool
# holds it: the pool slot, the caller's state list, the loop variable,
# ``_unheld``'s parameter and getrefcount's own argument. Measured, not assumed:
# test_kv_handback pins it with a tensor held only by a pool.
_OWN_REFS = 5

# Fast/fallback counts are logged every this many handbacks per pool.
_LOG_EVERY = 2000

# Per pool, shared by every handback (one per compiled executable) on it:
# slot -> (weakref to the output a handback installed, that output's storage).
# Shared so that one handback's fallback invalidates the entry for all of them. Only a weak
# reference: no storage or tensor is kept alive, so donation and buffer
# lifetimes are as without the cache.
_INSTALLED: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _installed_for(pool) -> dict:
    table = _INSTALLED.get(pool)
    if table is None:
        table = {}
        _INSTALLED[pool] = table
    return table


# SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_DEFER_DROP, per pool: the tensors the last
# handback on it swapped out. They were that launch's donated KV inputs, so on TPU
# they hold no HBM after the execute; dropping them right after the launch makes
# the scheduler thread wait for the launch worker's donation hold (T-181 py-spy:
# ~35 us condvar + ~37 us GIL re-take per verify). The next handback on the pool
# drops them instead, long after that launch was handed to the device.
_DEFERRED: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

# SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_RELEASE_AT_BATCH_START: a pool keeps at
# most this many handbacks' swapped-out tensors when nothing calls
# release_held(); past it the handback releases them itself (counted as late).
# Arbitrary: one batch runs at most two handbacks per pool today.
_MAX_HELD_HANDBACKS = 4

# release_held(): [calls, tensors released, host ns].
_HELD_RELEASES = [0, 0, 0]


def release_deferred(pool=None) -> int:
    """Drop the swapped-out tensors kept for ``pool`` (every pool when None);
    returns how many were dropped."""
    if pool is not None:
        return len(_DEFERRED.pop(pool, ()))
    count = sum(len(tensors) for tensors in _DEFERRED.values())
    _DEFERRED.clear()
    return count


def release_held() -> int:
    """SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_RELEASE_AT_BATCH_START: drop every
    pool's held swapped-out tensors; the caller runs it when none of this
    process's launches is in flight. Timed and logged every _LOG_EVERY calls."""
    start = time.perf_counter_ns()
    count = release_deferred()
    stats = _HELD_RELEASES
    stats[0] += 1
    stats[1] += count
    stats[2] += time.perf_counter_ns() - start
    if stats[0] == 1 or stats[0] % _LOG_EVERY == 0:
        logger.info(
            "[direct_compile] KV handback batch-start release calls=%d "
            "released=%d release_us_per_call=%.1f",
            stats[0],
            stats[1],
            stats[2] / 1e3 / stats[0],
        )
    return count


def _storage_unshared(tensor: torch.Tensor) -> bool:
    """Whether only ``tensor`` holds its storage (False when not inspectable)."""
    try:
        storage = tensor.untyped_storage()
    except (RuntimeError, NotImplementedError):
        return False
    # ``tensor`` and the Python storage object created here.
    return torch._C._storage_Use_Count(storage._cdata) <= 2


def _unheld(tensor: torch.Tensor, update: torch.Tensor) -> bool:
    """Whether ``tensor``'s identity is invisible outside the pool and
    ``update`` can take its slot in the same form."""
    return (
        sys.getrefcount(tensor) == _OWN_REFS
        and tensor._base is None
        and update._base is None
        and tensor.shape == update.shape
        and tensor.dtype == update.dtype
        and tensor.stride() == update.stride()
        and tensor.storage_offset() == update.storage_offset()
        and tensor.device == update.device
        and tensor.is_inference() == update.is_inference()
        and _storage_unshared(tensor)
        and _storage_unshared(update)
    )


_STORAGE_USE_COUNT = torch._C._storage_Use_Count
_GETREFCOUNT = sys.getrefcount


def _unheld_installed(tensor: torch.Tensor, update: torch.Tensor) -> bool:
    """``_unheld`` for a tensor a handback on this pool installed last, given
    that this handback's own outputs already passed the full check for the
    slot: every installed tensor and this executable's outputs then have the
    pool's form, so only the holders are checked: the reference count (same
    call shape as ``_unheld``) and the storage use count (views)."""
    if _GETREFCOUNT(tensor) != _OWN_REFS or update._base is not None:
        return False
    try:
        storage = tensor.untyped_storage()
    except (RuntimeError, NotImplementedError):
        return False
    return _STORAGE_USE_COUNT(storage._cdata) <= 2


# Pools whose after_first_kv_swap hook already ran (weakly held).
_SWAPPED_POOLS: weakref.WeakSet = weakref.WeakSet()


def _after_first_swap(pool) -> None:
    """Run the pool's optional ``after_first_kv_swap`` hook once, after its slots
    first hold swapped-in executable outputs. Warmup runs compiled steps, so
    this happens before serving: an eager program the pool compiled on its
    original buffers (whose form differs from an executable output's) can be
    compiled again here instead of on first use while serving."""
    if pool in _SWAPPED_POOLS:
        return
    _SWAPPED_POOLS.add(pool)
    hook = getattr(pool, "after_first_kv_swap", None)
    if callable(hook):
        try:
            hook()
        except Exception:  # An optimization only: never fail the step for it.
            logger.warning(
                "[direct_compile] %s.after_first_kv_swap failed; continuing",
                type(pool).__name__,
                exc_info=True,
            )


def _forget(installed: dict, index: int):
    """Weakref callback: drop the slot's entry when the installed tensor dies,
    unless a newer install replaced it."""

    def callback(ref) -> None:
        if installed.get(index) is ref:
            del installed[index]

    return callback


class KVHandback:
    """Per-pool handback with fast (reference swap) / fallback (copy_) counts.

    A slot's first swap by this handback runs the full ``_unheld`` check (form
    and holders). The handbacks on a pool share a weak reference to the output
    last installed per slot; while the slot still holds exactly that tensor and
    this handback's outputs already passed the full check there, later calls
    check only its holders (``_unheld_installed``). Anything else (a fallback,
    a tensor replaced from outside, a new executable) runs the full check.
    """

    def __init__(
        self,
        pool,
        *,
        lean: bool | None = None,
        defer_drop: bool | None = None,
        release_at_batch_start: bool | None = None,
    ) -> None:
        self.pool = pool
        from sglang_tpu.envs import envs as tpu_envs

        if lean is None:
            lean = tpu_envs.SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_LEAN.get()
        if defer_drop is None:
            defer_drop = tpu_envs.SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_DEFER_DROP.get()
        if release_at_batch_start is None:
            release_at_batch_start = tpu_envs.SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_RELEASE_AT_BATCH_START.get()
        # SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_LEAN: time the whole loop once and
        # keep plain weak references (a dead one only fails the identity check).
        self.lean = lean
        # SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_DEFER_DROP (see _DEFERRED).
        self.defer_drop = defer_drop
        # SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_RELEASE_AT_BATCH_START, with
        # DEFER_DROP: keep adding to the pool's deferred tensors; release_held()
        # drops them (up to _MAX_HELD_HANDBACKS handbacks' worth).
        self.hold = defer_drop and release_at_batch_start
        self.late_releases = 0
        # Host time dropping the previous handback's swapped-out tensors, and
        # how many were dropped (defer_drop only).
        self.release_ns = 0
        self.released = 0
        # Per slot: weakref to the output installed last; shared with every
        # other handback on this pool (see _INSTALLED).
        self._installed = _installed_for(pool)
        # Slots where this handback's (this executable's) outputs passed the
        # full check once: their form matches the pool's.
        self._form_ok: set[int] = set()
        # Host time of the per-tensor decisions, reported with the counts.
        self.guard_ns = 0
        self.set_state_ns = 0
        self.fast_checks = 0
        self.calls = 0
        # This handback already passed its first swap to _after_first_swap.
        self._after_swap_done = False
        self.swapped = 0
        self.copied = 0

    @staticmethod
    def supported(pool) -> bool:
        """Pools audited for the swap contract (see the module docstring)."""
        return (
            pool is not None
            and getattr(pool, "supports_kv_swap", False) is True
            and callable(getattr(pool, "set_state", None))
        )

    def __call__(
        self, state: list[torch.Tensor], updates: Sequence[torch.Tensor]
    ) -> None:
        """``state`` is the pool's ``get_state()`` list the step ran on (the
        caller must hold no other list of it); ``updates`` the KV outputs."""
        if len(state) != len(updates):
            raise ValueError(
                f"KV handback: {len(updates)} outputs for {len(state)} pool tensors"
            )
        dropped = self._release_previous(len(updates)) if self.defer_drop else None
        if self.lean:
            self._handback_lean(state, updates, dropped)
            return
        swap = False
        installed = self._installed
        for index, update in enumerate(updates):
            tensor = state[index]
            start = time.perf_counter_ns()
            known = installed.get(index)
            if index in self._form_ok and known is not None and known() is tensor:
                self.fast_checks += 1
                ok = _unheld_installed(tensor, update)
            else:
                ok = _unheld(tensor, update)
                if ok:
                    self._form_ok.add(index)
            self.guard_ns += time.perf_counter_ns() - start
            if ok:
                if dropped is not None:
                    dropped.append(tensor)
                state[index] = update
                installed[index] = weakref.ref(update, _forget(installed, index))
                swap = True
                self.swapped += 1
            else:
                installed.pop(index, None)
                tensor.copy_(update)
                self.copied += 1
            del tensor, known
        if swap:
            start = time.perf_counter_ns()
            self.pool.set_state(state)
            self.set_state_ns += time.perf_counter_ns() - start
            if not self._after_swap_done:
                self._after_swap_done = True
                _after_first_swap(self.pool)
        # After set_state; also without a swap, which may carry a held list.
        self._keep_dropped(dropped)
        self._finish_call()

    def _release_previous(self, count: int) -> list:
        """Drop what the last handback on this pool swapped out; returns the
        list this call collects its own swapped-out tensors in. When holding,
        that is the pool's held list itself, unless it is full (late release)."""
        start = time.perf_counter_ns()
        previous = _DEFERRED.pop(self.pool, None)
        if self.hold and (
            previous is None or len(previous) < _MAX_HELD_HANDBACKS * count
        ):
            return [] if previous is None else previous
        if previous:
            self.late_releases += self.hold
            self.released += len(previous)
            del previous
        self.release_ns += time.perf_counter_ns() - start
        return []

    def _keep_dropped(self, dropped: list | None) -> None:
        # After set_state: the pool no longer holds them, this list does.
        if dropped:
            _DEFERRED[self.pool] = dropped

    def _handback_lean(
        self,
        state: list[torch.Tensor],
        updates: Sequence[torch.Tensor],
        dropped: list | None = None,
    ) -> None:
        """``__call__``'s loop with the same decisions: one timing pair for the
        whole loop and plain weak references to the installed outputs."""
        swap = False
        installed = self._installed
        installed_get = installed.get
        form_ok = self._form_ok
        ref = weakref.ref
        fast_checks = 0
        swapped = 0
        copied = 0
        unheld_installed = _unheld_installed
        unheld = _unheld
        start = time.perf_counter_ns()
        for index, update in enumerate(updates):
            tensor = state[index]
            known = installed_get(index)
            if index in form_ok and known is not None and known() is tensor:
                fast_checks += 1
                ok = unheld_installed(tensor, update)
            else:
                ok = unheld(tensor, update)
                if ok:
                    form_ok.add(index)
            if ok:
                if dropped is not None:
                    dropped.append(tensor)
                state[index] = update
                installed[index] = ref(update)
                swap = True
                swapped += 1
            else:
                installed.pop(index, None)
                tensor.copy_(update)
                copied += 1
            del tensor, known
        self.fast_checks += fast_checks
        self.swapped += swapped
        self.copied += copied
        middle = time.perf_counter_ns()
        self.guard_ns += middle - start
        if swap:
            self.pool.set_state(state)
            self.set_state_ns += time.perf_counter_ns() - middle
            if not self._after_swap_done:
                self._after_swap_done = True
                _after_first_swap(self.pool)
        self._keep_dropped(dropped)
        self._finish_call()

    def _finish_call(self) -> None:
        self.calls += 1
        if self.calls == 1 or self.calls % _LOG_EVERY == 0:
            logger.info(
                "[direct_compile] KV handback pool=%s calls=%d swapped=%d "
                "copied=%d fast_checks=%d guard_us_per_call=%.1f "
                "set_state_us_per_call=%.1f lean=%s defer_drop=%s released=%d "
                "release_us_per_call=%.1f hold=%s late_releases=%d",
                type(self.pool).__name__,
                self.calls,
                self.swapped,
                self.copied,
                self.fast_checks,
                self.guard_ns / 1e3 / self.calls,
                self.set_state_ns / 1e3 / self.calls,
                # lean: guard_us covers the whole swap loop (one timing pair).
                self.lean,
                self.defer_drop,
                self.released,
                self.release_ns / 1e3 / self.calls,
                self.hold,
                self.late_releases,
            )
