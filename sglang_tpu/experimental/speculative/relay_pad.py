"""Bucket-keyed FutureMap relay for the TPU spec worker (SGLANG_TPU_DSV41_RELAY_PAD).

The scheduler's FutureMap relays a decode step's new seq lens and bonus tokens by
request pool row: publish / stash scatter the live rows (``index_copy_`` at the
live request count k) and the next step's resolve gathers them (``buf[indices]``
at k). TorchTPU compiles an eager program per shape, so every k a server reaches
compiles its own scatter and gather programs while serving, on every DP rank.

With the flag the worker relays whole batch buckets instead, by host-built
indices uploaded at the bucket:

- writes: the worker scatters the bucket itself, right after its commit; padded
  rows go to private scratch rows ``[P, P + S)`` past the request pool (P rows,
  S >= any bucket), one distinct row each, so no padded row writes a request row
  (or pool row 0) and the scatter has no duplicate destination. The scheduler's
  publish / stash of the live rows of those very tensors then skip their scatter;
- reads: the worker gathers the bucket state it needs only when the batch changes
  (its cached bucket misses), padded rows reading the zero row ``P + S``, which
  nothing writes: they read 0, as the worker's zero padding (pad_state_rows) gives
  them. The resolve skips its live-count gathers for these batches.

Each relay group is one compiled op at the bucket shape (its program is fixed
by its inputs' shapes and dtypes, not by whatever eager work is queued):
decode_relay_op's step (the Engram commit and both scatters), gather_bucket_rows
(a bucket miss's state and live mask) and scatter_bucket_rows (an extend's
relay at the extend cap). They take device tensors only and return fresh
buffers, which the map and the Engram history rebind. Warmup compiles each one
at every bucket (and the cap) with warmup_compiled_op.
"""

from __future__ import annotations

import contextlib
import functools
import weakref
from collections.abc import Callable
from typing import Any, NamedTuple

import torch

from sglang.srt.compilation.compiled_op import compiled_op
from sglang.srt.managers.overlap_utils import FutureMap
from sglang_tpu._logging import get_logger
from sglang_tpu.experimental.speculative.spec_utils import spec_int_dtype

logger = get_logger(__name__)

# Scratch rows past the request pool, or None: set (on or off) by every spec
# worker at init, so a flag-off worker never inherits a previous one's map.
_scratch_rows: int | None = None
_served: weakref.ref | None = None
# (used, why) outcomes already logged by _log_engagement.
_engagement_logged: set[tuple[bool, str]] = set()


def _log_engagement(used: bool, why: str) -> None:
    """The engagement line, once per outcome: why=bucket_relay at init, then the
    first decode resolve the worker takes over (deferred_resolve) or leaves to
    the live-count gathers (used=False with the reason)."""
    if (used, why) not in _engagement_logged:
        _engagement_logged.add((used, why))
        logger.info("[dsv41] site=relay_pad used=%s why=%s", used, why)


def configure(scratch_rows: int | None) -> None:
    """Serve (``scratch_rows`` private rows) or not serve the scheduler's FutureMap
    as a PaddedSpecFutureMap; the worker checked the deployment first."""
    global _scratch_rows, _served
    if scratch_rows is not None and scratch_rows <= 0:
        raise ValueError(f"relay pad needs scratch rows, got {scratch_rows}")
    _scratch_rows = scratch_rows
    if scratch_rows is None:
        _served = None
    else:
        if (True, "bucket_relay") not in _engagement_logged:
            # The original line, kept for existing log greps.
            logger.info("[tpu] site=relay_pad used=True")
        _log_engagement(True, "bucket_relay")


def enabled() -> bool:
    return _scratch_rows is not None


def scratch_rows() -> int:
    assert _scratch_rows is not None, "relay pad is not enabled"
    return _scratch_rows


def served_map() -> PaddedSpecFutureMap:
    """The scheduler's padded FutureMap; it exists once the scheduler built it."""
    future_map = _served() if _served is not None else None
    if future_map is None:
        raise RuntimeError(
            "SGLANG_TPU_DSV41_RELAY_PAD: the scheduler's FutureMap is not a "
            "PaddedSpecFutureMap"
        )
    return future_map


def begin_step() -> None:
    """A worker step starts (PaddedSpecFutureMap.begin_step); a no-op until the
    scheduler's padded map exists."""
    future_map = _served() if _served is not None else None
    if future_map is not None:
        future_map.begin_step()


def land_held() -> None:
    """RELAY_AT_STEP_START: run the served map's held relay now, if any."""
    future_map = _served() if _served is not None else None
    if future_map is not None:
        future_map.land_held()


def held_relay():
    """RELAY_AT_STEP_START: the served map's held relay, or None (also before
    the scheduler's padded map exists)."""
    future_map = _served() if _served is not None else None
    return None if future_map is None else future_map.held()


def check_mixed_flag(relay_pad_on: bool) -> None:
    """SGLANG_TPU_DSV41_RELAY_PAD_MIXED is a refinement of the relay pad: set
    alone it would be silently ignored (a run believed to relay MIXED steps
    through the pad would serve the eager FutureMap path), so it refuses."""
    from sglang_tpu.envs import envs as tpu_envs

    if tpu_envs.SGLANG_TPU_DSV41_RELAY_PAD_MIXED.get() and not relay_pad_on:
        raise ValueError(
            "SGLANG_TPU_DSV41_RELAY_PAD_MIXED needs SGLANG_TPU_DSV41_RELAY_PAD. "
            "Set both, or unset it."
        )


def _reset_for_tests() -> None:
    configure(None)
    _engagement_logged.clear()


class DeferredRelay(NamedTuple):
    """A held decode-step relay (PaddedSpecFutureMap.defer_decode_step)."""

    # The device Engram history whose pending_write lands the relay.
    history_owner: Any
    # The history's compiled commit op and the multimodal pad shift
    # (decode_relay_op's static arguments).
    commit: Callable
    mm_pad_shift: int
    # decode_relay_step's tensor arguments but the history and the two buffers.
    args: tuple


class PaddedSpecFutureMap(FutureMap):
    # SGLANG_TPU_DSV41_RELAY_AT_STEP_START: a busy step's held relay (see
    # defer_decode_step). The relay buffers are properties: reading either one
    # runs the held relay first, so no reader sees them without its rows.
    _held: DeferredRelay | None = None
    _keep_held = False

    @property
    def new_seq_lens_buf(self) -> torch.Tensor:
        self._land_held()
        return self._seq_buf

    @new_seq_lens_buf.setter
    def new_seq_lens_buf(self, value: torch.Tensor) -> None:
        # Rebinding drops the old buffer: a held relay lands into it first.
        if self._held is not None:
            self.land_held()
        self._seq_buf = value

    @property
    def output_tokens_buf(self) -> torch.Tensor:
        self._land_held()
        return self._tok_buf

    @output_tokens_buf.setter
    def output_tokens_buf(self, value: torch.Tensor) -> None:
        if self._held is not None:
            self.land_held()
        self._tok_buf = value

    def __init__(
        self,
        device,
        spec_algo,
        req_to_token_pool,
        *args,
        scratch: int,
        serve: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(device, spec_algo, req_to_token_pool, *args, **kwargs)
        if self._relay is not None:
            raise ValueError(
                "SGLANG_TPU_DSV41_RELAY_PAD cannot adopt a static-verify relay "
                "(SGLANG_OPT_DSV41_DSPARK_POST_FOLD)"
            )
        if self.needs_confidence_relay:
            raise ValueError(
                "SGLANG_TPU_DSV41_RELAY_PAD does not relay DSpark confidence "
                "(a static ragged verify relays none)"
            )
        self.scratch = int(scratch)
        # Request rows [0, P), scratch write rows [P, P + S), zero row P + S.
        self.zero_row = self.req_pool_size + self.scratch
        rows = self.zero_row + 1
        # int32 under SGLANG_TPU_DSV41_EAGER_INT32_INPUTS (the worker's carried
        # state dtype); the FutureMap's stores cast to the buffers' dtype.
        self.int_dtype = spec_int_dtype()
        # Two uploads: one host tensor moved to its own device would alias both.
        self.output_tokens_buf = torch.zeros((rows,), dtype=self.int_dtype).to(device)
        self.new_seq_lens_buf = torch.zeros((rows,), dtype=self.int_dtype).to(device)
        # Live tensors whose rows the worker already scattered (strong refs, so an
        # id is never recycled while held); publish / stash skip them once.
        # The live tensors the worker's relay already wrote this step, which the
        # scheduler's publish / stash will pass (mark_written): matched by identity
        # and consumed once. One step's marks only: the first mark of a later step
        # (begin_step) drops the earlier ones, whose stores then relay live, as a
        # single slot did. A MIXED step marks both its halves (verify, prompt;
        # SGLANG_TPU_DSV41_RELAY_PAD_MIXED), so a step keeps up to two.
        self._written_seq_lens_set: list[torch.Tensor] = []
        self._written_bonus_set: list[torch.Tensor] = []
        self._step_id = 0
        self._mark_step_id = -1
        if serve:
            global _served
            _served = weakref.ref(self)

    # --- host indices ---------------------------------------------------------

    def _padded_index(self, live: torch.Tensor, rows: int, *, write: bool):
        if live.device.type != "cpu":
            raise ValueError("relay pad builds its indices from host pool rows")
        live_rows = int(live.shape[0])
        if not 0 < live_rows <= rows or rows - live_rows > self.scratch:
            raise ValueError(
                f"relay pad: {live_rows} live rows do not fit a {rows}-row bucket "
                f"with {self.scratch} scratch rows"
            )
        index = torch.empty((rows,), dtype=self.int_dtype)
        index[:live_rows] = live.to(self.int_dtype)
        if write:
            index[live_rows:] = torch.arange(
                self.req_pool_size,
                self.req_pool_size + rows - live_rows,
                dtype=self.int_dtype,
            )
        else:
            index[live_rows:] = self.zero_row
        return index

    def write_index(self, live: torch.Tensor, rows: int) -> torch.Tensor:
        """[rows] device rows to scatter a bucket into: the live pool rows, then
        distinct scratch rows."""
        return self._padded_index(live, rows, write=True).to(
            self.device, non_blocking=True
        )

    def read_index(self, live: torch.Tensor, rows: int) -> torch.Tensor:
        """[rows] device rows to gather a bucket from: the live pool rows, then
        the zero row."""
        return self._padded_index(live, rows, write=False).to(
            self.device, non_blocking=True
        )

    def require_device(self, *tensors: torch.Tensor) -> None:
        """Every relay compiled op input lives on the relay's device: a host tensor
        would compile its own program at serve time."""
        relay = torch.device(self.device)
        for tensor in tensors:
            device = tensor.device
            if device.type != relay.type or (
                device.index is not None
                and relay.index is not None
                and device.index != relay.index
            ):
                raise ValueError(
                    "relay pad: a host tensor reached a relay compiled op "
                    f"({tensor.device}, relay on {self.device}); upload it first"
                )

    def scatter_bucket(
        self, index: torch.Tensor, seq_lens: torch.Tensor, bonus_tokens: torch.Tensor
    ) -> None:
        """Scatter a bucket's (seq_lens, bonus_tokens) rows: one compiled op."""
        self.require_device(index, seq_lens, bonus_tokens)
        self.new_seq_lens_buf, self.output_tokens_buf = scatter_bucket_rows(
            self.new_seq_lens_buf, self.output_tokens_buf, index, seq_lens, bonus_tokens
        )

    def decode_step(self, history_owner, op: Callable, args: tuple) -> None:
        """A decode step's Engram commit and relay scatter: one compiled op
        (decode_relay_op's, on tensors ``args``); rebinds the history and both
        buffers."""
        self.require_device(*args)
        history, self.new_seq_lens_buf, self.output_tokens_buf = op(*args)
        history_owner.history = history

    # --- RELAY_AT_STEP_START: the held decode step --------------------------------

    def defer_decode_step(
        self, history_owner, commit: Callable, mm_pad_shift: int, args: tuple
    ) -> None:
        """Hold a decode step's relay (decode_relay_op(commit, mm_pad_shift) on
        ``args``: decode_relay_step's arguments but the history and the two
        buffers, which are read when it runs) for the next busy step's
        step-start op. A read of either relay buffer or of the device Engram
        history (``history_owner.pending_write``) runs it on its own first."""
        self.require_device(*args)
        self.land_held()
        self._held = DeferredRelay(history_owner, commit, mm_pad_shift, args)
        # A history read always lands it (land_held ignores _keeping_held).
        history_owner.pending_write = self.land_held

    def held(self) -> DeferredRelay | None:
        """The held relay, or None."""
        return self._held

    def _take_held(self) -> DeferredRelay:
        held, self._held = self._held, None
        assert held is not None
        held.history_owner.pending_write = None
        return held

    def land_held(self) -> None:
        """Run the held relay now (on its own), if any."""
        prior, self._keep_held = self._keep_held, False
        try:
            self._land_held()
        finally:
            self._keep_held = prior

    def _land_held(self) -> None:
        """Run the held relay as its own compiled op (decode_step), if any."""
        if self._held is None or self._keep_held:
            return
        owner, commit, mm_pad_shift, args = self._take_held()
        self.decode_step(
            owner, decode_relay_op(commit, mm_pad_shift), self.relay_inputs(owner, args)
        )

    def relay_inputs(self, history_owner, args: tuple) -> tuple:
        """decode_relay_step's ten arguments for a held relay's ``args``: the
        current history and buffers inserted."""
        prev, accept_tokens, rows, commit_lens, index, seq_lens, bonus = args
        # The current history without landing the held relay (pending_write).
        pending = history_owner.__dict__.pop("pending_write", None)
        try:
            history = history_owner.history
        finally:
            if pending is not None:
                history_owner.pending_write = pending
        return (
            history,
            prev,
            accept_tokens,
            rows,
            commit_lens,
            self._seq_buf,
            self._tok_buf,
            index,
            seq_lens,
            bonus,
        )

    def step_start_with_held(self, op: Callable, op_args: tuple):
        """Run the held relay inside a step-start op (relay_step_rows_op's, on
        ``op_args``, whose first element is the relay's own inputs); rebinds
        the history and both buffers as decode_step does and returns the
        step-start output."""
        leaves = torch.utils._pytree.tree_leaves(op_args)
        self.require_device(*(t for t in leaves if isinstance(t, torch.Tensor)))
        owner = self._take_held().history_owner
        (history, seq_buf, tok_buf), *rest = op(*op_args)
        owner.history = history
        self.new_seq_lens_buf, self.output_tokens_buf = seq_buf, tok_buf
        # The step-start output (and any further outputs of the op).
        return rest[0] if len(rest) == 1 else tuple(rest)

    @contextlib.contextmanager
    def _keeping_held(self, keep: bool):
        """Within: buffer reads leave the held relay held (``keep``)."""
        prior, self._keep_held = self._keep_held, self._keep_held or keep
        try:
            yield
        finally:
            self._keep_held = prior

    def publish(self, future_indices, new_seq_lens, confidence=None) -> None:
        if self._held is None or not _pending(self._written_seq_lens_set, new_seq_lens):
            return super().publish(future_indices, new_seq_lens, confidence)
        # Publishing the rows the held relay writes skips its store (_store):
        # nothing reads the buffers, so the relay stays held.
        with self._keeping_held(True):
            super().publish(future_indices, new_seq_lens, confidence)

    def stash(self, future_indices, payload) -> None:
        if (
            self._held is None
            or not _pending(
                self._written_bonus_set, getattr(payload, "bonus_tokens", None)
            )
            or self.need_topk
        ):
            return super().stash(future_indices, payload)
        with self._keeping_held(True):
            super().stash(future_indices, payload)

    def gather_bucket(
        self, index: torch.Tensor, req_pool_indices: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """A bucket's (seq_lens, bonus_tokens, live_mask): one compiled op."""
        self.require_device(index, req_pool_indices)
        return gather_bucket_rows(
            self.new_seq_lens_buf, self.output_tokens_buf, index, req_pool_indices
        )

    # --- scheduler entry points -----------------------------------------------

    def mark_written(
        self, *, live_seq_lens: torch.Tensor, live_bonus: torch.Tensor
    ) -> None:
        """The scheduler will publish ``live_seq_lens`` / stash ``live_bonus``
        (these very tensors), whose rows scatter_bucket / decode_step wrote."""
        if self._mark_step_id != self._step_id:
            # The first mark of this step: earlier steps' marks relay live.
            self._written_seq_lens_set.clear()
            self._written_bonus_set.clear()
            self._mark_step_id = self._step_id
        _push_pending(self._written_seq_lens_set, live_seq_lens)
        _push_pending(self._written_bonus_set, live_bonus)

    def begin_step(self) -> None:
        """A worker step starts: the earlier steps' marks are dropped here, not
        lazily at this step's first mark, so a step that marks nothing (an eager
        fallback) cannot skip a store on a stale mark. Safe: the scheduler's
        publish / stash of the previous step all run before this step's forward."""
        self._step_id += 1
        self._written_seq_lens_set.clear()
        self._written_bonus_set.clear()

    def _store(
        self, buf: torch.Tensor, indices: torch.Tensor, values: torch.Tensor
    ) -> None:
        seq_buf, tok_buf = self._seq_buf, self._tok_buf
        if buf is seq_buf and _consume_pending(self._written_seq_lens_set, values):
            return
        if buf is tok_buf and _consume_pending(self._written_bonus_set, values):
            return
        if self._held is not None and (buf is seq_buf or buf is tok_buf):
            # A real store into a relay buffer: the held relay lands first (its
            # rows before these), then the store goes to the rebound buffer.
            is_seq = buf is seq_buf
            self.land_held()
            buf = self._seq_buf if is_seq else self._tok_buf
        super()._store(buf, indices, values)

    def defers_resolve(self, batch) -> bool:
        """Whether the worker gathers this decode batch's relayed state itself, at
        its bucket: a host-padded batch whose verify window was planned from the
        committed host lengths (the only resolve the spec worker's decode reads)."""
        from sglang_tpu.experimental import uses_host_batch
        from sglang_tpu.experimental.speculative.draft_info import (
            HostPaddedDraftInput,
        )

        spec_info = batch.spec_info
        future_indices = getattr(spec_info, "future_indices", None)
        if future_indices is None or future_indices.shape[0] == 0:
            # Nothing to resolve (a prefill's spec_info None, an idle rank): no line.
            return False
        if not uses_host_batch(batch):
            why = "not_host_batch"
        elif not isinstance(spec_info, HostPaddedDraftInput):
            why = "not_host_padded_input"
        elif not spec_info.tpu_host_seq_lens_is_committed:
            why = "host_lens_not_committed"
        else:
            why = "deferred_resolve"
        used = why == "deferred_resolve"
        _log_engagement(used, why)
        return used

    def _resolve_spec_extras(self, batch) -> None:
        if self.defers_resolve(batch):
            # The worker's bucket state holds the bonus tokens (see module doc).
            batch.spec_info.bonus_tokens = None
            return
        super()._resolve_spec_extras(batch)


# Pending written tensors per buffer: at most this many references are kept
# (identity-matched, oldest dropped: a dropped one only makes its store real).
_PENDING_CAP = 4


def _pending(pending: list, value) -> bool:
    return value is not None and any(t is value for t in pending)


def _push_pending(pending: list, value: torch.Tensor) -> None:
    pending.append(value)
    if len(pending) > _PENDING_CAP:
        del pending[0]


def _consume_pending(pending: list, value) -> bool:
    for i, t in enumerate(pending):
        if t is value:
            del pending[i]
            return True
    return False


def _scatter(
    seq_buf: torch.Tensor,
    tok_buf: torch.Tensor,
    index: torch.Tensor,
    seq_lens: torch.Tensor,
    bonus_tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # index_copy takes a long index: an int32 one (EAGER_INT32_INPUTS) widens
    # here, inside the program, where it costs no s64 program input.
    index = index.to(torch.int64)
    return (
        seq_buf.index_copy(0, index, seq_lens.to(seq_buf.dtype)),
        tok_buf.index_copy(0, index, bonus_tokens.to(tok_buf.dtype)),
    )


@compiled_op()
def scatter_bucket_rows(
    seq_buf: torch.Tensor,
    tok_buf: torch.Tensor,
    index: torch.Tensor,
    seq_lens: torch.Tensor,
    bonus_tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """New relay buffers with a bucket's rows written at ``index``."""
    return _scatter(seq_buf, tok_buf, index, seq_lens, bonus_tokens)


@compiled_op()
def gather_bucket_rows(
    seq_buf: torch.Tensor,
    tok_buf: torch.Tensor,
    index: torch.Tensor,
    req_pool_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A bucket's relayed (seq_lens, bonus_tokens) and its live mask (the plan pads
    with the reserved pool row 0, which no live request holds)."""
    return seq_buf[index], tok_buf[index], req_pool_indices != 0


@functools.cache
def decode_relay_op(commit: Callable[..., torch.Tensor], mm_pad_shift: int):
    """The decode step's relay compiled op for one Engram history's ``commit`` op,
    built once per (commit, mm_pad_shift): the callable is closed over, so the
    compiled op takes tensors only (direct_compile accepts no callable input)."""

    @compiled_op()
    def decode_relay_step(
        history: torch.Tensor,
        prev_bonus_tokens: torch.Tensor,
        accept_tokens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        commit_lens: torch.Tensor,
        seq_buf: torch.Tensor,
        tok_buf: torch.Tensor,
        index: torch.Tensor,
        seq_lens: torch.Tensor,
        bonus_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """A decode step's (history, seq_buf, tok_buf): the Engram history commit
        of the verify (EngramDeviceHistory.commit_verify over block_spec_worker's
        committed_verify_ids, as int32 with multimodal ids clamped) and the relay
        scatter of the step's bucket rows."""
        ids = torch.cat(
            [prev_bonus_tokens.view(-1, 1), accept_tokens.clamp_min(0)], dim=1
        )
        history = commit(
            history,
            ids.clamp_max(mm_pad_shift).to(torch.int32),
            req_pool_indices.to(torch.int32),
            commit_lens.to(torch.int32),
        )
        return (history, *_scatter(seq_buf, tok_buf, index, seq_lens, bonus_tokens))

    return decode_relay_step


@functools.cache
def relay_step_rows_op(commit: Callable[..., torch.Tensor], mm_pad_shift: int):
    """SGLANG_TPU_DSV41_RELAY_AT_STEP_START: one compiled op running a held
    decode step's relay (decode_relay_op(commit, mm_pad_shift)'s function) and
    then the next step's select_step_rows_packed, built once per (commit,
    mm_pad_shift).

    Both bodies are the separate ops' own functions on the same values, so every
    output is theirs bitwise; the relay reads only its own inputs (the history,
    the buffers and the held step's accept rows), not the step-start's outputs.
    ``shares`` names relay inputs that are the very tensors of step-start
    arguments (index into ``step_args``; a hit step's carried state is the held
    step's accept output), so no tensor is passed twice. Returns
    ((history, seq_buf, tok_buf), StepStartRows)."""
    from sglang_tpu.experimental.speculative.spec_ops import select_step_rows_packed

    relay_fn = decode_relay_op(commit, mm_pad_shift).__wrapped__
    step_fn = select_step_rows_packed.__wrapped__

    @compiled_op()
    def relay_step_rows_packed(
        relay_args: tuple, shares: str, step_args: tuple
    ) -> tuple:
        relayed = relay_fn(*unshare_step_args(relay_args, shares, step_args))
        return relayed, step_fn(*step_args)

    return relay_step_rows_packed


def unshare_step_args(relay_args: tuple, shares: str, step_args: tuple) -> list:
    """share_step_args' inverse: the relay's full argument list."""
    args = list(relay_args)
    if shares:
        for spec in shares.split(","):
            at, source = spec.split("=")
            args.insert(int(at), step_args[int(source)])
    return args


def share_step_args(relay_args: tuple, step_args: tuple) -> tuple[tuple, str]:
    """(relay args without the tensors that are step-start arguments, shares):
    relay_step_rows_op's dedup of its two argument lists, by identity."""
    from sglang_tpu.envs import host3_fast_enabled

    if host3_fast_enabled():
        step_ids: dict[int, int] = {}
        for i, arg in enumerate(step_args):
            if isinstance(arg, torch.Tensor):
                step_ids.setdefault(id(arg), i)
        if not step_ids:
            return relay_args, ""
        kept, shares = [], []
        for at, value in enumerate(relay_args):
            source = step_ids.get(id(value)) if isinstance(value, torch.Tensor) else None
            if source is None:
                kept.append(value)
            else:
                shares.append(f"{at}={source}")
        return tuple(kept), ",".join(shares)
    kept, shares = [], []
    for at, value in enumerate(relay_args):
        source = None
        if isinstance(value, torch.Tensor):
            source = next((i for i, arg in enumerate(step_args) if arg is value), None)
        if source is None:
            kept.append(value)
        else:
            shares.append(f"{at}={source}")
    return tuple(kept), ",".join(shares)
