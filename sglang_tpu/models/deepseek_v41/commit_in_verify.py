# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_COMMIT_IN_VERIFY: a busy DSpark step's target verify and
commit's draft KV writer (which computes the accept, ACCEPT_IN_WRITER) launched as
one compiled program, at the verify's call.

A busy decode step launches three programs: the DSpark draft block (with the
step start, STEP_START_IN_DRAFT), the target verify and commit's writer. With the
flag the last two are one program; the draft stays its own, so the draft's
launch and the host's verify preparation still overlap as before.

- Plan: before the verify, block_spec_worker runs commit's own writer path with
  two stand-ins for the verify outputs the writer reads (the hidden states, and
  the accept's target: the top-k ids or the logits). The writer's compiled call
  is not launched: its key and its tensor inputs (bound by its own executable's
  paths) are kept, with the stand-ins' places in them, and the call raises
  Planned, which ends the planning pass.
- Launch: the target verify's compiled call launches the fused program over its
  own call and the writer's other inputs. The writer part reads the verify
  part's outputs at the stand-ins' places, inside the program. The verify call
  returns the verify outputs, as its own program would.
- Take: commit then takes the fused program's writer outputs instead of
  calling the writer (take()), once its own writer arguments are the planned
  ones: the same draft ring rows and accept inputs, and the verify outputs
  where the stand-ins were (by identity); the writer path builds its call from
  exactly these. Anything else raises: the program already wrote the draft KV.
- Trace: the fused function runs the verify's traced function, then the writer's
  under the writer's forward context and draft scope, each over exactly the
  inputs its own program takes. No kernel is fused: each part's values are its
  own program's (the warmup checks it bitwise on TPU).
- Warmup: per bucket and accept variant, the separate verify runs, then the
  separate writer on its outputs (recording the writer's call), then the verify
  again, which compiles the fused program at its own call; the fused program
  executes once and must equal both separate programs bitwise. A form that fails
  on any rank is dropped on every rank.
- Fallback (separate programs, today's path): a step whose bucket is not
  selected, whose accept does not fuse, a rank-check step, or whose verify or
  writer form was not warmed. Every fallback condition is shared by the TP group.
- Engagement: a line every SUMMARY_STEPS busy steps counts fused launches and
  fallbacks by reason.
- ``check``: also run the separate verify and writer after each fused program's
  first launches on the same inputs, and raise unless every output is bitwise
  equal; and raise at a summary once fallbacks pass GATE_FALLBACK_SHARE of the
  busy steps in selected buckets.
"""

from __future__ import annotations

import contextlib
import inspect
import logging
import time
from collections.abc import Callable, Hashable, Sequence
from typing import Any, Optional

import torch
from jax import tree_util

from sglang.srt.model_executor.forward_context import (
    get_forward_context,
    has_forward_context,
    set_forward_context,
)
from sglang_tpu.compilation import call_router
from sglang_tpu.compilation.baked_constants import BakeConstants
from sglang_tpu.compilation.kv_handback import KVHandback
from sglang_tpu.compilation.pending_call import PendingCall

logger = logging.getLogger(__name__)

SITE = "commit_in_verify"
MODES = ("1", "check")
# Without SGLANG_TPU_DSV41_COMMIT_IN_VERIFY_BUCKETS the flag takes the decode
# buckets up to this many requests; larger ones have to be named.
DEFAULT_MAX_BUCKET = 4
# check: launches of each fused program checked against the separate programs.
# Arbitrary; enough to cover a bucket's first steps.
CHECK_LAUNCHES = 8
# The engagement line is logged every this many busy steps. Arbitrary.
SUMMARY_STEPS = 1000
# check: fallbacks above this share of the busy steps in selected buckets raise
# at a summary. Arbitrary; a profile meant to measure the fused path must not
# measure the separate programs instead. Rank-check steps (one per
# SGLANG_TPU_SPEC_RANK_CHECK_INTERVAL verifies, by design) are not counted.
GATE_FALLBACK_SHARE = 0.05
# The verify output field the writer reads at each wired input: the hidden
# states (target_hidden) and the accept's target (PendingAccept.inputs[0]).
HIDDEN_FIELD = "hidden_states"
TOP_K_FIELD = "next_token_global_top_k_token_ids"
LOGITS_FIELD = "next_token_logits"

# CompiledFunction id -> (role, CompiledFunction): "target" or "writer".
_ROLES: dict[int, tuple[str, Any]] = {}
# The writer's draft scope (the draft worker's draft_context).
_WRITER_SCOPE: list = [contextlib.nullcontext]
# (verify key, writer key) -> _Fused.
_FUSED: dict[tuple, "_Fused"] = {}
# (variant, padded bs) -> (hidden stand-in, target stand-in).
_STAND_INS: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
# Writer key -> its recorded warmup call (args, kwargs): check mode's separate writer.
_WRITER_TEMPLATES: dict[Hashable, tuple] = {}
# (target id, writer id) -> fused CompiledFunction.
_FUSED_FUNCTIONS: dict[tuple[int, int], Any] = {}
# The open serving window (_Window) or warmup recorder (_Recorder).
_ACTIVE: list = [None]
# The record the fused function traces from, and the key it compiles under.
_TRACE: list = [None]
_TRACE_KEY: list = [None]
_COUNTS: dict[str, int] = {}
# _COUNTS at the previous engagement line.
_SUMMARIZED: dict[str, int] = {}
_LOGGED: set = set()
# The check mode, read once by log_decision (the worker's warmup decision).
_CHECK: list = [False]
# Test hook: fills each stand-in once it is made (CPU tests poison them).
_STAND_IN_FILL: list = [None]
# SGLANG_TPU_DSV41_COMMIT_IN_VERIFY_SKIP_UNSELECTED (install_router): the router
# is set only while a window or a recorder is open.
_ROUTER_IN_WINDOWS: list = [False]
# Lean CIV plan memo (SGLANG_TPU_DSV41_HOST_CUT_CIV_MEMO / HOST_CEILING_CUT):
# (variant, padded_bs, n_sources, stand_ins_key) -> _PlanMemoEntry.
_PLAN_MEMO: dict[tuple, "_PlanMemoEntry"] = {}
_PLAN_MEMO_CAPACITY = 32


def plan_memo_enabled() -> bool:
    """Whether Lean CIV plan memoization is enabled (default off)."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.envs import host_ceiling_cut_flag

    return host_ceiling_cut_flag(tpu_envs.SGLANG_TPU_DSV41_HOST_CUT_CIV_MEMO)


def mode() -> str:
    """The flag's value: "" (off), "1" or "check"; anything else raises."""
    from sglang_tpu.envs import envs as tpu_envs

    value = tpu_envs.SGLANG_TPU_DSV41_COMMIT_IN_VERIFY.get() or ""
    if value and value not in MODES:
        raise ValueError(
            f"SGLANG_TPU_DSV41_COMMIT_IN_VERIFY={value!r}: expected one of "
            f"{MODES} or empty"
        )
    return value


def selected_buckets(buckets: Sequence[int]) -> tuple[int, ...]:
    """SGLANG_TPU_DSV41_COMMIT_IN_VERIFY_BUCKETS among ``buckets``; if unset, those
    of at most DEFAULT_MAX_BUCKET requests, with a line naming the others."""
    from sglang_tpu.envs import envs as tpu_envs

    raw = (tpu_envs.SGLANG_TPU_DSV41_COMMIT_IN_VERIFY_BUCKETS.get() or "").strip()
    if not raw:
        left_out = [b for b in buckets if b > DEFAULT_MAX_BUCKET]
        if left_out:
            logger.info(
                "[dsv41] site=%s buckets left out: %s (over %d requests; "
                "SGLANG_TPU_DSV41_COMMIT_IN_VERIFY_BUCKETS can name them)",
                SITE,
                ",".join(map(str, left_out)),
                DEFAULT_MAX_BUCKET,
            )
        return tuple(b for b in buckets if b <= DEFAULT_MAX_BUCKET)
    wanted = {int(part) for part in raw.split(",") if part.strip()}
    unknown = wanted - set(buckets)
    if unknown:
        raise ValueError(
            f"SGLANG_TPU_DSV41_COMMIT_IN_VERIFY_BUCKETS: {sorted(unknown)} are not "
            f"decode buckets {list(buckets)}"
        )
    return tuple(b for b in buckets if b in wanted)


def skip_unselected() -> bool:
    """SGLANG_TPU_DSV41_COMMIT_IN_VERIFY_SKIP_UNSELECTED (process configuration)."""
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_COMMIT_IN_VERIFY_SKIP_UNSELECTED.get())


def log_decision(used: bool, why: str) -> None:
    _CHECK[0] = mode() == "check"
    logger.info(
        "[dsv41] site=%s mode=%s used=%s why=%s%s",
        SITE,
        mode() or "off",
        used,
        why,
        " skip_unselected=True" if _ROUTER_IN_WINDOWS[0] else "",
    )


def register_program(
    compiled: Any, *, role: str, scope: Callable | None = None
) -> None:
    """The target's direct-compiled forward ("target") or commit's draft KV writer
    ("writer", traced under ``scope``: the draft worker's draft_context)."""
    if role not in ("target", "writer"):
        raise ValueError(role)
    _ROLES[id(compiled)] = (role, compiled)
    if role == "writer":
        _PLAN_MEMO.clear()
        if scope is not None:
            _WRITER_SCOPE[0] = scope


def install_router() -> None:
    """The call router for windows and recorders: installed now, or (with
    SGLANG_TPU_DSV41_COMMIT_IN_VERIFY_SKIP_UNSELECTED) by each window or recorder
    while it is open, so a compiled call outside them takes no router call."""
    if skip_unselected():
        _ROUTER_IN_WINDOWS[0] = True
        return
    call_router.set_router(_route)


@contextlib.contextmanager
def _routed():
    """The router installed for an open window or recorder (SKIP_UNSELECTED)."""
    if not _ROUTER_IN_WINDOWS[0]:
        yield
        return
    previous = call_router.ROUTER[0]
    call_router.set_router(_route)
    try:
        yield
    finally:
        call_router.set_router(previous)


def programs() -> tuple[Any, Any]:
    """The registered (target, writer) compiled functions, None for a missing one."""
    found = {role: compiled for role, compiled in _ROLES.values()}
    return found.get("target"), found.get("writer")


def _role(compiled: Any) -> Optional[str]:
    entry = _ROLES.get(id(compiled))
    return None if entry is None or entry[1] is not compiled else entry[0]


def _route(compiled: Any, kind: str, args: tuple, kwargs: dict) -> Any:
    active = _ACTIVE[0]
    if active is None:
        return call_router.NOT_ROUTED
    return active.route(compiled, kind, args, kwargs)


@contextlib.contextmanager
def _unrouted():
    """Calls inside run as without the router (a delegated or check launch)."""
    previous = _ACTIVE[0]
    _ACTIVE[0] = None
    try:
        yield
    finally:
        _ACTIVE[0] = previous


class Planned(Exception):
    """Raised by a writer call in a window's planning pass once the call is
    planned (or refused): the pass ends there, nothing is launched."""


def _count(name: str) -> None:
    _COUNTS[name] = _COUNTS.get(name, 0) + 1


def _log_once(key: tuple, message: str, *args: Any) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(message, *args)


def _tensor_leaves(tree: Any) -> list[torch.Tensor]:
    return [
        leaf for leaf in tree_util.tree_leaves(tree) if isinstance(leaf, torch.Tensor)
    ]


def target_field(variant: str) -> str:
    """The verify output field a fused accept variant reads (_pending_accept's)."""
    return TOP_K_FIELD if variant.endswith("_top_k") else LOGITS_FIELD


def _bound_inputs(artifact: Any, call: tuple) -> list[torch.Tensor]:
    """The explicit tensor inputs ``artifact`` binds from ``call``, in its order
    (its own launch's binding: the planned or shared-prefix getters, else the walk)."""
    _, _, planned, shared = artifact._launch_plan()
    leaves = (
        artifact._planned_tensor_inputs(call, planned)
        if shared is None
        else artifact._shared_tensor_inputs(call, shared)
    )
    if leaves is None:
        leaves = []
        artifact._append_tensor_inputs(call, leaves)
    return leaves


def _get_path(value: Any, path: tuple) -> Any:
    """A JAX key path's value (direct_compile._get_path's walk)."""
    for key in path:
        if isinstance(key, tree_util.SequenceKey):
            value = value[key.idx]
        elif isinstance(key, tree_util.DictKey):
            value = value[key.key]
        elif isinstance(key, tree_util.GetAttrKey):
            value = getattr(value, key.name)
        else:
            raise TypeError(f"Unsupported JAX key type: {type(key).__name__}")
    return value


def _with_leaves(tree: Any, replacements: dict) -> Any:
    """``tree`` with the leaves at the given key paths replaced."""
    if not replacements:
        return tree
    return tree_util.tree_map_with_path(
        lambda path, leaf: replacements.get(tuple(path), leaf), tree
    )


def _wires_str(paths: Sequence[tuple], wires: Sequence[tuple]) -> str:
    return ",".join(
        f"{tree_util.keystr(paths[position])}<-{field}" for position, field in wires
    )


class _Fused:
    """One warmed fused program: its cache key, artifact, the writer input
    positions (in the writer executable's binding order) read from verify output
    fields, as ((position, field), ...), and the form's name."""

    __slots__ = ("key", "artifact", "wires", "positions", "name", "launches")

    def __init__(self, key: tuple, artifact: Any, wires: tuple, name: str):
        self.key = key
        self.artifact = artifact
        self.wires = wires
        self.positions = frozenset(position for position, _ in wires)
        self.name = name
        self.launches = 0


# --- the fused function --------------------------------------------------------------


class _TraceRecord:
    """What the fused function traces: the target's traced function, the
    writer's traced function, its recorded call (the template its bound inputs
    are put back into), the paths of its unwired inputs, the wired paths with
    the verify output field each reads, and the writer's forward context."""

    __slots__ = (
        "target_fn",
        "writer_fn",
        "template",
        "paths",
        "wired",
        "writer_ctx",
        "writer_model",
        "writer_kv_pool",
    )

    def __init__(
        self,
        *,
        target_fn,
        writer_fn,
        template,
        paths,
        wired,
        writer_ctx,
        writer_model=None,
        writer_kv_pool=None,
    ):
        self.target_fn = target_fn
        self.writer_fn = writer_fn
        self.template = template
        self.paths = tuple(paths)
        self.wired = tuple(wired)
        self.writer_ctx = writer_ctx
        self.writer_model = writer_model
        self.writer_kv_pool = writer_kv_pool


def _fused_forward(commit_in_verify_writer: tuple, *args: Any, **kwargs: Any) -> Any:
    """The traced body of a fused program: the target verify over its own call,
    then commit's writer over its bound inputs (``commit_in_verify_writer``, the
    unwired ones in its executable's order) with its wired inputs taken from the
    verify part's outputs, under its forward context and draft scope. Returns
    (verify output, writer output)."""
    record = _TRACE[0]
    if record is None:
        raise RuntimeError(
            "COMMIT_IN_VERIFY: the fused program traced outside its warmup"
        )
    from sglang_tpu.models.deepseek_v41 import sc_wait_fills

    with sc_wait_fills.armed_commit_front(
        record, commit_in_verify_writer, _WRITER_SCOPE[0]
    ) as cf:
        verify_out = record.target_fn(*args, **kwargs)
    replacements = dict(zip(record.paths, cf.fenced_unwired, strict=True))
    for path, field in record.wired:
        replacements[path] = getattr(verify_out, field)
    writer_call = _with_leaves(record.template, replacements)
    previous = set_forward_context(record.writer_ctx)
    try:
        with _WRITER_SCOPE[0](), sc_wait_fills.use_commit_front(cf.result):
            writer_out = record.writer_fn(*writer_call[0], **writer_call[1])
    finally:
        set_forward_context(previous)
    return verify_out, writer_out


class _PairKVPool:
    """The target and draft KV pools as one direct_compile pool: the target's
    state, then the draft's. Swappable (kv_handback) when both are."""

    def __init__(self, first: Any, second: Any):
        self._pools = tuple(pool for pool in (first, second) if pool is not None)
        self._sizes: Optional[tuple[int, ...]] = None
        self.supports_kv_swap = all(KVHandback.supported(p) for p in self._pools)

    def get_state(self) -> list[torch.Tensor]:
        parts = [pool.get_state() for pool in self._pools]
        if self._sizes is None:
            self._sizes = tuple(len(part) for part in parts)
        state: list[torch.Tensor] = []
        for part in parts:
            state.extend(part)
        return state

    def set_state(self, state: list[torch.Tensor]) -> None:
        if self._sizes is None:
            self.get_state()
        if len(state) != sum(self._sizes):
            raise ValueError(f"pair pool: {len(state)} tensors for {self._sizes}")
        start = 0
        for pool, size in zip(self._pools, self._sizes):
            pool.set_state(state[start : start + size])
            start += size


class _Pair(torch.nn.Module):
    """The target (``t``) and draft (``d``) models as one direct_compile model."""

    def __init__(self, target: torch.nn.Module, draft: torch.nn.Module):
        super().__init__()
        self.t = target
        self.d = draft


def _prefixed_bake(
    bakes: Sequence[tuple[str, BakeConstants]],
) -> Optional[BakeConstants]:
    """The parts' bake policies over the pair's prefixed names."""
    bakes = [(prefix, bake) for prefix, bake in bakes if bake is not None]
    if not bakes:
        return None

    def select(names: Sequence[str], tensor: torch.Tensor) -> Optional[str]:
        for prefix, bake in bakes:
            own = tuple(n[len(prefix) :] for n in names if n.startswith(prefix))
            rule = bake.select(own, tensor) if own else None
            if rule is not None:
                return rule
        return None

    def ready() -> Optional[str]:
        for _, bake in bakes:
            reason = bake.ready()
            if reason is not None:
                return reason
        return None

    return BakeConstants(select=select, flag=bakes[0][1].flag, ready=ready)


def _fused_signature(target_fn: Callable) -> inspect.Signature:
    """The target traced function's signature with the writer's inputs first, so
    the target's ignored-argument selectors resolve on the fused call as on its own."""
    signature = inspect.signature(target_fn)
    first = inspect.Parameter(
        "commit_in_verify_writer", inspect.Parameter.POSITIONAL_ONLY
    )
    params = [first]
    for param in signature.parameters.values():
        if param.kind is inspect.Parameter.POSITIONAL_ONLY:
            param = param.replace(kind=inspect.Parameter.POSITIONAL_OR_KEYWORD)
        params.append(param)
    return signature.replace(parameters=params)


def check_pair(target: Any, writer: Any) -> Optional[str]:
    """Why the two compiled functions cannot share one program, or None."""
    if target._model is None or writer._model is None:
        return "no_model"
    if writer._lift_rank and not target._lift_rank:
        return "lift_rank"
    if target._uses_rng or writer._uses_rng:
        return "rng"
    if target._spmd_safe or writer._spmd_safe:
        # A shared SPMD compile publishes one owner's executable; the fused one is per rank.
        return "spmd_safe"
    if writer._ignored_argnames:
        return "writer_ignored_args"
    target_kv = target._kv_pool.get_state() if target._kv_pool is not None else []
    writer_kv = writer._kv_pool.get_state() if writer._kv_pool is not None else []
    if {id(t) for t in target_kv} & {id(t) for t in writer_kv}:
        return "shared_kv"
    return None


def fused_function(target: Any, writer: Any) -> Any:
    """The fused compiled function of the target forward and the writer (one per pair)."""
    key = (id(target), id(writer))
    fused = _FUSED_FUNCTIONS.get(key)
    if fused is not None:
        return fused

    def commit_in_verify(commit_in_verify_writer, *args, **kwargs):
        return _fused_forward(commit_in_verify_writer, *args, **kwargs)

    commit_in_verify.__signature__ = _fused_signature(target.fn)
    fused = _DIRECT_COMPILE[0](
        commit_in_verify,
        specialization_key=lambda *args, **kwargs: _TRACE_KEY[0],
        lift_rank=target._lift_rank,
        model=_Pair(target._model, writer._model),
        model_extra_tensor_attrs=(
            *("t." + path for path in target._model_extra_tensor_attrs),
            *("d." + path for path in writer._model_extra_tensor_attrs),
        ),
        kv_pool=_PairKVPool(target._kv_pool, writer._kv_pool),
        ignored_argnames=target._ignored_argnames,
        prune_unused_inputs=target._prune_unused_inputs or writer._prune_unused_inputs,
        bake_constants=_prefixed_bake(
            (("t.", target._bake_constants), ("d.", writer._bake_constants))
        ),
    )
    _FUSED_FUNCTIONS[key] = fused
    return fused


def _direct_compile(*args: Any, **kwargs: Any) -> Any:
    from sglang_tpu.compilation.direct_compile import direct_compile

    return direct_compile(*args, **kwargs)


# Replaceable (CPU tests run the parts eagerly, without TorchTPU).
_DIRECT_COMPILE: list = [_direct_compile]


# --- serving ---------------------------------------------------------------------------


class _Plan:
    """A step's planned writer call: its compiled function, key, executable, the
    unwired bound inputs (in its order) and the wired positions with the verify
    output field each reads; after the launch, the fused program's outputs."""

    __slots__ = (
        "writer",
        "key",
        "artifact",
        "unwired",
        "wires",
        "rows",
        "accept",
        "verify_out",
        "writer_out",
        "fused",
    )

    def __init__(self, writer, key, artifact, unwired, wires):
        self.writer = writer
        self.key = key
        self.artifact = artifact
        self.unwired = tuple(unwired)
        self.wires = tuple(wires)
        # The writer arguments the planning pass ran on (rows, PendingAccept).
        self.rows = None
        self.accept = None
        self.verify_out = None
        self.writer_out = None
        self.fused: Optional[_Fused] = None


def _plan_of(
    compiled: Any, args: tuple, kwargs: dict, stand_ins: dict
) -> "_Plan | str":
    """The writer call's plan, or why it cannot be one: its executable must be
    warmed, and each stand-in (id -> verify output field) bound exactly once."""
    key = compiled.specialization_key(*args, **kwargs)
    artifact = compiled.cache.get(key)
    if artifact is None or key not in _WRITER_TEMPLATES:
        return "writer_unwarmed"
    inputs = _bound_inputs(artifact, (args, kwargs))
    unwired, wires = [], []
    for position, tensor in enumerate(inputs):
        field = stand_ins.get(id(tensor))
        if field is None:
            unwired.append(tensor)
        else:
            wires.append((position, field))
    if sorted(field for _, field in wires) != sorted(stand_ins.values()):
        return "stand_ins"
    return _Plan(compiled, key, artifact, unwired, wires)


def _plan_sources(rows: Any, accept: Any) -> Optional[tuple[torch.Tensor, ...]]:
    """Dynamic step tensors passed to the fused-accept draft KV writer (excluding
    the two verify-output stand-ins, which are wired)."""
    if rows is None or accept is None:
        return None
    flat_positions = getattr(rows, "flat_positions", None)
    flat_cache_locs = getattr(rows, "flat_cache_locs", None)
    cache_locs = getattr(rows, "cache_locs", None)
    accept_inputs = getattr(accept, "inputs", None)
    if (
        not isinstance(flat_positions, torch.Tensor)
        or not isinstance(flat_cache_locs, torch.Tensor)
        or not isinstance(cache_locs, torch.Tensor)
        or not accept_inputs
        or len(accept_inputs) < 2
    ):
        return None
    tail = accept_inputs[1:]
    if not all(isinstance(t, torch.Tensor) for t in tail):
        return None
    return (flat_positions, flat_cache_locs, cache_locs, *tail)


def _plan_source_sig(sources: Sequence[torch.Tensor]) -> tuple:
    return tuple((tuple(t.shape), t.dtype, t.device) for t in sources)


def _plan_aliases(sources: Sequence[torch.Tensor]) -> tuple[int, ...]:
    first: dict[int, int] = {}
    return tuple(first.setdefault(id(t), i) for i, t in enumerate(sources))


class _PlanMemoEntry:
    """Memoized mapping from a step's dynamic (ring, accept) sources + immutable
    writer constants to ``_Plan.unwired`` (record -> confirm -> replay)."""

    __slots__ = (
        "writer",
        "key",
        "artifact",
        "wires",
        "slots",
        "per_step",
        "constants",
        "versions",
        "aliases",
        "distinct_only",
        "source_sig",
        "confirmed",
    )

    def __init__(
        self,
        plan: _Plan,
        sources: tuple[torch.Tensor, ...],
        slots: tuple[int, ...],
        aliases: tuple[int, ...],
        source_sig: tuple,
    ):
        self.writer = plan.writer
        self.key = plan.key
        self.artifact = plan.artifact
        self.wires = plan.wires
        self.slots = slots
        self.per_step = tuple((pos, s) for pos, s in enumerate(slots) if s >= 0)
        self.constants = tuple(
            None if s >= 0 else t for t, s in zip(plan.unwired, slots)
        )
        self.versions = tuple(
            None if t is None else t._version for t in self.constants
        )
        self.aliases = aliases
        self.distinct_only = aliases == tuple(range(len(sources)))
        self.source_sig = source_sig
        self.confirmed = 0

    def matches_plan(
        self,
        plan: _Plan,
        slots: tuple[int, ...],
        aliases: tuple[int, ...],
        source_sig: tuple,
    ) -> bool:
        if (
            plan.writer is not self.writer
            or plan.key != self.key
            or plan.artifact is not self.artifact
            or plan.wires != self.wires
            or slots != self.slots
            or aliases != self.aliases
            or source_sig != self.source_sig
        ):
            return False
        for t, kept, ver in zip(plan.unwired, self.constants, self.versions):
            if kept is None:
                continue
            if t is not kept or kept._version != ver:
                return False
        return True

    def bind(self, sources: tuple[torch.Tensor, ...]) -> Optional[list[torch.Tensor]]:
        if self.writer.cache.get(self.key) is not self.artifact:
            return None
        if self.key not in _WRITER_TEMPLATES:
            return None
        if _plan_source_sig(sources) != self.source_sig:
            return None
        if self.distinct_only:
            if len({id(t) for t in sources}) != len(sources):
                return None
        elif _plan_aliases(sources) != self.aliases:
            return None
        for kept, ver in zip(self.constants, self.versions):
            if kept is not None and kept._version != ver:
                return None
        unwired = list(self.constants)
        for pos, slot in self.per_step:
            unwired[pos] = sources[slot]
        return unwired


class _Window:
    """One busy step's verify-to-commit span (block_spec_worker opens it)."""

    def __init__(self, label: str, stand_ins: tuple, check: bool):
        self.label = label
        self.check = check
        hidden, target, field = stand_ins
        self.stand_ins = {id(hidden): HIDDEN_FIELD, id(target): field}
        self._stand_ins_key = tuple(sorted(self.stand_ins.items()))
        self.state = "planning"
        self.plan: Optional[_Plan] = None
        # The planning pass's writer arguments (begin_plan).
        self._planned_args: tuple = (None, None)

    def begin_plan(self, *, rows: Any, accept: Any) -> None:
        """The draft ring rows and PendingAccept (its target a stand-in) the
        planning pass calls the writer path with."""
        self._planned_args = (rows, accept)

    def try_memo_plan(self, variant: str, padded_bs: int) -> bool:
        """Bind a confirmed memoized writer plan directly from ``(rows, accept)``
        without entering ``draft_context`` / ``write_draft_kv`` / ``raise Planned``.
        Returns True when armed, False to run the full planning pass."""
        if self.check or self.state != "planning":
            return False
        rows, accept = self._planned_args
        sources = _plan_sources(rows, accept)
        if sources is None:
            return False
        memo_key = (
            variant,
            padded_bs,
            len(sources),
            self._stand_ins_key,
        )
        entry = _PLAN_MEMO.get(memo_key)
        if entry is None or entry.confirmed < 1:
            return False
        unwired = entry.bind(sources)
        if unwired is None:
            _count("plan_memo_miss")
            return False
        plan = _Plan(entry.writer, entry.key, entry.artifact, unwired, entry.wires)
        plan.rows, plan.accept = rows, accept
        self.plan = plan
        self.state = "armed"
        _count("plan_memo_hit")
        _log_once(
            ("plan_memo", variant, padded_bs),
            "[dsv41] site=commit_in_verify_plan_memo used=True bucket=%s variant=%s "
            "unwired=%d per_step=%d",
            self.label,
            variant,
            len(unwired),
            len(entry.per_step),
        )
        return True

    def record_plan_memo(self, variant: str, padded_bs: int) -> None:
        """Record or confirm this window's full-pass writer plan for memo reuse."""
        if self.check or self.state != "armed" or self.plan is None:
            return
        rows, accept = self._planned_args
        sources = _plan_sources(rows, accept)
        if sources is None:
            return
        plan = self.plan
        first: dict[int, int] = {}
        for idx, t in enumerate(sources):
            first.setdefault(id(t), idx)
        slots = tuple(first.get(id(t), -1) for t in plan.unwired)
        # Every constant (non-source) input must support _version tracking so
        # in-place mutations are always detected.
        for t, s in zip(plan.unwired, slots):
            if s < 0 and (not isinstance(t, torch.Tensor) or t.is_inference()):
                return
        aliases = tuple(first[id(t)] for t in sources)
        source_sig = _plan_source_sig(sources)
        memo_key = (
            variant,
            padded_bs,
            len(sources),
            self._stand_ins_key,
        )
        existing = _PLAN_MEMO.get(memo_key)
        if existing is not None and existing.matches_plan(
            plan, slots, aliases, source_sig
        ):
            existing.confirmed += 1
            _count("plan_memo_confirm")
            return
        if len(_PLAN_MEMO) >= _PLAN_MEMO_CAPACITY:
            _PLAN_MEMO.pop(next(iter(_PLAN_MEMO)))
        _PLAN_MEMO[memo_key] = _PlanMemoEntry(plan, sources, slots, aliases, source_sig)
        _count("plan_memo_record")

    def route(self, compiled: Any, kind: str, args: tuple, kwargs: dict) -> Any:
        if kind != "call":
            return call_router.NOT_ROUTED
        role = _role(compiled)
        state = self.state
        if state == "planning" and role == "writer":
            return self._plan(compiled, args, kwargs)
        if state == "armed" and role == "target":
            return self._launch(compiled, args, kwargs)
        if state == "launched" and role in ("target", "writer"):
            raise RuntimeError(
                f"COMMIT_IN_VERIFY: a {role} call after the fused launch, before "
                "commit took its outputs"
            )
        return call_router.NOT_ROUTED

    def _plan(self, compiled: Any, args: tuple, kwargs: dict) -> Any:
        plan = _plan_of(compiled, args, kwargs, self.stand_ins)
        if isinstance(plan, str):
            self._fallback(plan)
        else:
            plan.rows, plan.accept = self._planned_args
            self.plan = plan
            self.state = "armed"
        raise Planned()

    def _launch(self, compiled: Any, args: tuple, kwargs: dict) -> Any:
        plan = self.plan
        verify_key = compiled.specialization_key(*args, **kwargs)
        fused = _FUSED.get((verify_key, plan.key))
        if fused is None or fused.wires != plan.wires:
            self._fallback("verify_unwarmed" if fused is None else "wiring")
            return call_router.NOT_ROUTED
        call = (args, kwargs)
        out = fused.artifact(((plan.unwired, *args), kwargs))
        return self._finish_launch(compiled, call, fused, out)

    def _finish_launch(
        self, compiled: Any, call: tuple | None, fused: _Fused, out: tuple
    ) -> Any:
        plan = self.plan
        plan.verify_out, plan.writer_out = out
        plan.fused = fused
        self.state = "launched"
        fused.launches += 1
        _count("fused")
        if fused.launches == 1:
            logger.info(
                "[dsv41] site=%s used=True step=%s program=%s wired=%s",
                SITE,
                self.label,
                fused.name,
                _wires_str(plan.artifact.tensor_inputs_key_paths, fused.wires),
            )
        if call is not None and self.check and fused.launches <= CHECK_LAUNCHES:
            _check_launch(compiled, call, plan, fused)
        return plan.verify_out

    def needs_check(self, fused: _Fused) -> bool:
        """Whether check mode still needs the full chain's separate-program check."""
        return self.check and fused.launches < CHECK_LAUNCHES

    def launch_for_capture(
        self, compiled: Any, args: tuple, kwargs: dict
    ) -> Optional[tuple[_Fused, list[torch.Tensor], Any]]:
        """Launch the fused program for LeanVerify's capture, returning
        (fused, bound inputs, verify output), or None when this verify falls back
        to the separate target program."""
        if self.state == "launched":
            raise RuntimeError(
                "COMMIT_IN_VERIFY: a target call after the fused launch, before "
                "commit took its outputs"
            )
        if self.state != "armed" or self.plan is None:
            return None
        plan = self.plan
        verify_key = compiled.specialization_key(*args, **kwargs)
        fused = _FUSED.get((verify_key, plan.key))
        if fused is None or fused.wires != plan.wires:
            self._fallback("verify_unwarmed" if fused is None else "wiring")
            return None
        call = (args, kwargs)
        fused_call = ((plan.unwired, *args), kwargs)
        inputs = _bound_inputs(fused.artifact, fused_call)
        out = fused.artifact(fused_call, leaves=inputs)
        verify_out = self._finish_launch(compiled, call, fused, out)
        return fused, inputs, verify_out

    def complete_lean_launch(self, fused: _Fused, out: tuple) -> Any:
        """Record a fused launch replayed by LeanVerify (state -> launched,
        outputs handed to take(), counts updated); returns verify_out."""
        if (
            self.state != "armed"
            or self.plan is None
            or self.plan.key != fused.key[1]
            or self.plan.wires != fused.wires
            or self.needs_check(fused)
        ):
            raise RuntimeError(
                "COMMIT_IN_VERIFY: lean launch on an incompatible window "
                f"(state={self.state!r})"
            )
        return self._finish_launch(None, None, fused, out)

    def take(self, *, target_hidden: Any, rows: Any, accept: Any) -> Any:
        """commit's writer arguments after the fused launch: exactly the planned
        ones, the verify outputs where the stand-ins were; returns the fused
        program's writer outputs. Raises otherwise (the draft KV is written)."""
        plan = self.plan
        planned = plan.accept
        verify_out = plan.verify_out
        why = None
        if rows is not plan.rows:
            why = "other draft ring rows"
        elif accept.variant != planned.variant:
            why = f"accept variant {accept.variant}, planned {planned.variant}"
        elif len(accept.inputs) != len(planned.inputs) or any(
            a is not b for a, b in zip(accept.inputs[1:], planned.inputs[1:])
        ):
            why = "other accept inputs"
        elif accept.inputs[0] is not getattr(verify_out, target_field(accept.variant)):
            why = "the accept target is not the verify output"
        elif target_hidden is not getattr(verify_out, HIDDEN_FIELD):
            why = "target_hidden is not the verify output"
        if why is not None:
            raise RuntimeError(
                f"COMMIT_IN_VERIFY: commit's writer call is not the planned one ({why}); "
                "the fused program already wrote the draft KV"
            )
        self.state = "taken"
        return plan.writer_out

    def _fallback(self, why: str) -> None:
        self.state = "fallback"
        _count("fallback:" + why)
        _log_once(
            ("fallback", why),
            "[dsv41] site=%s used=False why=%s step=%s (separate programs)",
            SITE,
            why,
            self.label,
        )

    def close(self, failed: bool) -> None:
        if self.state == "launched" and not failed:
            raise RuntimeError(
                "COMMIT_IN_VERIFY: the fused program ran but commit never took its "
                "writer outputs"
            )
        if self.state in ("planning", "armed"):
            # No writer call planned, or no verify call after it.
            self._fallback("no_plan" if self.state == "planning" else "no_verify")


@contextlib.contextmanager
def window(
    label: str,
    *,
    stand_ins: tuple | None,
    why: str | None = None,
    selected: bool = True,
):
    """A busy step's verify-to-commit span. ``stand_ins`` = (hidden, target,
    target field) for a step that may fuse; else ``why`` it falls back (or
    ``selected`` False: a bucket not selected, only counted)."""
    if _ACTIVE[0] is not None:
        raise RuntimeError("COMMIT_IN_VERIFY: windows do not nest")
    if not selected:
        _count("unselected")
        yield None
        _summarize()
        return
    if stand_ins is None:
        _count("fallback:" + why)
        _log_once(
            ("fallback", why),
            "[dsv41] site=%s used=False why=%s step=%s (separate programs)",
            SITE,
            why,
            label,
        )
        _count("windows")
        yield None
        _summarize()
        return
    win = _Window(label, stand_ins, check=_CHECK[0])
    _ACTIVE[0] = win
    failed = True
    try:
        with _routed():
            yield win
        failed = False
    finally:
        _ACTIVE[0] = None
        win.close(failed)
        _count("windows")
    _summarize()


def count_unselected() -> None:
    """A busy step in a bucket not selected, with no window (SKIP_UNSELECTED):
    what window(selected=False) counts."""
    _count("unselected")
    _summarize()


def armed_window() -> Optional[_Window]:
    """The open window armed to launch a fused program at the upcoming verify,
    or None."""
    win = _ACTIVE[0]
    if isinstance(win, _Window) and win.state == "armed" and win.plan is not None:
        return win
    return None


def is_active_fused(fused: _Fused) -> bool:
    """Whether ``fused`` is still registered for its (verify_key, writer_key)."""
    return _FUSED.get(fused.key) is fused


def take(*, target_hidden: Any, rows: Any, accept: Any) -> Any:
    """The fused program's writer outputs for commit's writer call (checked to be
    the planned one), or None when this step launched no fused program."""
    win = _ACTIVE[0]
    if not isinstance(win, _Window) or win.state != "launched":
        return None
    return win.take(target_hidden=target_hidden, rows=rows, accept=accept)


def stand_ins(variant: str, padded_bs: int) -> tuple | None:
    """(hidden, target, target field) stand-ins of a warmed form, or None."""
    pair = _STAND_INS.get((variant, padded_bs))
    if pair is None:
        return None
    return (*pair, target_field(variant))


def _fallbacks(counts: dict[str, int]) -> dict[str, int]:
    return {
        name.partition(":")[2]: n
        for name, n in counts.items()
        if name.startswith("fallback:")
    }


def _summarize() -> None:
    """Every SUMMARY_STEPS busy steps: one engagement line (and, in check mode,
    the fallback gate)."""
    busy = _COUNTS.get("windows", 0) + _COUNTS.get("unselected", 0)
    last = _SUMMARIZED.get("windows", 0) + _SUMMARIZED.get("unselected", 0)
    if busy - last < SUMMARY_STEPS:
        return
    delta = {k: v - _SUMMARIZED.get(k, 0) for k, v in _COUNTS.items()}
    fallbacks = _fallbacks(delta)
    total_fallback = sum(_fallbacks(_COUNTS).values())
    selected = _COUNTS.get("windows", 0)
    logger.info(
        "[dsv41] site=%s engagement steps=%d fused=%d fallback=%d unselected=%d "
        "by_reason=%s total_steps=%d total_fused=%d total_fallback=%d "
        "total_fallback_pct=%.1f",
        SITE,
        busy - last,
        delta.get("fused", 0),
        sum(fallbacks.values()),
        delta.get("unselected", 0),
        dict(sorted(fallbacks.items())),
        busy,
        _COUNTS.get("fused", 0),
        total_fallback,
        100.0 * total_fallback / max(selected, 1),
    )
    _SUMMARIZED.clear()
    _SUMMARIZED.update(_COUNTS)
    if _CHECK[0]:
        gated = {k: n for k, n in _fallbacks(_COUNTS).items() if k != "rank_check"}
        total_fallback = sum(gated.values())
        if selected == 0:
            logger.info(
                "[dsv41] site=%s engagement_gate used=False why=no_selected_step", SITE
            )
            raise RuntimeError(
                "COMMIT_IN_VERIFY check: no busy step in a selected bucket"
            )
        if total_fallback > GATE_FALLBACK_SHARE * selected:
            logger.info(
                "[dsv41] site=%s engagement_gate used=False why=fallback %d of %d "
                "busy steps by_reason=%s",
                SITE,
                total_fallback,
                selected,
                dict(sorted(gated.items())),
            )
            raise RuntimeError(
                f"COMMIT_IN_VERIFY check: {total_fallback} of {selected} busy steps "
                "fell back to the separate programs"
            )


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)


def _equal(a: Any, b: Any) -> bool:
    """Every tensor leaf of ``a`` and ``b`` bitwise equal (shape and dtype too)."""
    left, right = _tensor_leaves(a), _tensor_leaves(b)
    return len(left) == len(right) and all(
        x.shape == y.shape and x.dtype == y.dtype and torch.equal(_bits(x), _bits(y))
        for x, y in zip(left, right)
    )


def _writer_call_on(
    template: tuple, paths: Sequence, wires: tuple, unwired: Sequence, verify_out: Any
) -> tuple:
    """The writer's call ``template`` with its bound inputs (at ``paths``) put
    back: the unwired ones, and the verify output fields at the wired places."""
    wired = dict(wires)
    values = iter(unwired)
    replacements = {}
    for position, path in enumerate(paths):
        field = wired.get(position)
        replacements[tuple(path)] = (
            getattr(verify_out, field) if field is not None else next(values)
        )
    return _with_leaves(template, replacements)


def _check_launch(target: Any, call: tuple, plan: _Plan, fused: _Fused) -> None:
    """check mode: the separate verify, then the separate writer on its outputs,
    on the same inputs, must give the fused program's outputs bitwise; raises
    otherwise. (Both rewrite the KV rows the fused program wrote, with the same
    values.)"""
    with _unrouted():
        separate_verify = target._get_artifact(call[0], call[1])(call)
        writer_call = _writer_call_on(
            _WRITER_TEMPLATES[plan.key],
            plan.artifact.tensor_inputs_key_paths,
            plan.wires,
            plan.unwired,
            separate_verify,
        )
        separate_writer = plan.artifact(writer_call)
    verify_ok = _equal(separate_verify, plan.verify_out)
    writer_ok = _equal(separate_writer, plan.writer_out)
    _count("checks")
    logger.info(
        "[dsv41] site=commit_in_verify_check program=%s launch=%d verify_bitwise=%s "
        "writer_bitwise=%s",
        fused.name,
        fused.launches,
        verify_ok,
        writer_ok,
    )
    if not (verify_ok and writer_ok):
        raise RuntimeError(
            f"COMMIT_IN_VERIFY check: the fused program {fused.name} differs from the "
            f"separate programs (verify={verify_ok}, writer={writer_ok})"
        )


# --- warmup ---------------------------------------------------------------------------


class _Recorded:
    """A recorded warmup call and its program's output (``out``), with that
    output's leaves taken as the program returned them."""

    __slots__ = ("compiled", "args", "kwargs", "ctx", "key", "out")

    def __init__(self, compiled, args, kwargs):
        self.compiled = compiled
        self.args = args
        self.kwargs = kwargs
        self.ctx = get_forward_context() if has_forward_context() else None
        self.key = compiled.specialization_key(*args, **kwargs)
        self.out = None

    def keep(self, out: Any) -> Any:
        self.out = out
        return out


class _Recorder:
    """One fused form's warmup, in three calls:

    - "probe": the separate verify runs as usual (its output kept);
    - "writer": the separate writer runs on the probe's verify outputs (its call
      and output kept; the wired places are the probe's fields, by identity);
    - "fuse": at the second verify call (its own context) the fused program is
      traced, compiled and executed over the writer's other inputs; then the
      separate verify runs as usual.
    """

    def __init__(self, name: str, field: str):
        self.name = name
        self.field = field
        self.state = "probe"
        self.probe: Optional[_Recorded] = None
        self.writer: Optional[_Recorded] = None
        self.verify: Optional[_Recorded] = None
        self.writer_artifact = None
        self.unwired: tuple = ()
        self.wires: tuple = ()
        self.fused_out = None
        self.fused_artifact = None
        self.compile_s = 0.0

    def route(self, compiled: Any, kind: str, args: tuple, kwargs: dict) -> Any:
        role = _role(compiled)
        if role == "target" and self.state == "probe":
            self.probe = _Recorded(compiled, args, kwargs)
            self.state = "writer"
            return self._delegate(compiled, kind, args, kwargs, self.probe)
        if role == "writer" and self.state == "writer":
            self.writer = _Recorded(compiled, args, kwargs)
            self._wire(compiled, args, kwargs)
            self.state = "fuse"
            return self._delegate(compiled, kind, args, kwargs, self.writer)
        if role == "target" and self.state == "fuse":
            self.verify = _Recorded(compiled, args, kwargs)
            self._fuse(compiled, args, kwargs)
            self.state = "done"
            return self._delegate(compiled, kind, args, kwargs, self.verify)
        return call_router.NOT_ROUTED

    @staticmethod
    def _delegate(compiled, kind, args, kwargs, record: _Recorded) -> Any:
        with _unrouted():
            if kind == "call":
                return record.keep(compiled(*args, **kwargs))
            pending = compiled.warmup_async(*args, **kwargs)
        return pending.then(record.keep)

    def _wire(self, writer: Any, args: tuple, kwargs: dict) -> None:
        """The writer's bound inputs that are the probe verify's output fields."""
        probe_out = self.probe.out
        if probe_out is None:
            raise RuntimeError("the probe verify ran no program")
        fields = {
            id(getattr(probe_out, HIDDEN_FIELD)): HIDDEN_FIELD,
            id(getattr(probe_out, self.field)): self.field,
        }
        with _unrouted():
            artifact = writer._get_artifact(args, kwargs, async_compile=True)
        artifact.wait_for_compile()
        inputs = _bound_inputs(artifact, (args, kwargs))
        unwired, wires = [], []
        for position, tensor in enumerate(inputs):
            field = fields.get(id(tensor))
            if field is None:
                unwired.append(tensor)
            else:
                wires.append((position, field))
        if sorted(field for _, field in wires) != sorted(fields.values()):
            raise RuntimeError(
                f"the writer binds the verify outputs {[f for _, f in wires]}, not "
                f"{sorted(fields.values())}"
            )
        self.writer_artifact = artifact
        self.unwired = tuple(unwired)
        self.wires = tuple(wires)

    def _fuse(self, target: Any, args: tuple, kwargs: dict) -> None:
        writer = self.writer
        artifact = self.writer_artifact
        paths = artifact.tensor_inputs_key_paths
        wired_positions = {position for position, _ in self.wires}
        fused = fused_function(target, writer.compiled)
        _TRACE[0] = _TraceRecord(
            target_fn=target.fn,
            writer_fn=writer.compiled.fn,
            template=(writer.args, writer.kwargs),
            paths=[tuple(p) for i, p in enumerate(paths) if i not in wired_positions],
            wired=[(tuple(paths[position]), field) for position, field in self.wires],
            writer_ctx=writer.ctx,
            writer_model=getattr(writer.compiled, "_model", None),
            writer_kv_pool=getattr(writer.compiled, "_kv_pool", None),
        )
        verify_key = target.specialization_key(*args, **kwargs)
        _TRACE_KEY[0] = ("commit_in_verify", verify_key, writer.key, self.wires)
        start = time.perf_counter()
        try:
            with _unrouted():
                pending = fused.warmup_async(self.unwired, *args, **kwargs)
                out = pending.wait() if isinstance(pending, PendingCall) else pending
        finally:
            _TRACE[0] = None
        self.compile_s = time.perf_counter() - start
        self.fused_artifact = fused.cache[_TRACE_KEY[0]]
        _TRACE_KEY[0] = None
        self.fused_out = out

    def register(self, variant: str, padded_bs: int) -> None:
        """After the second separate verify ran: the fused outputs must equal the
        separate verify's and the separate writer's (on the probe's equal
        outputs) bitwise; then keep the form, its stand-ins and its writer call."""
        if self.verify is None or self.verify.out is None or self.fused_out is None:
            raise RuntimeError("the fused verify ran no program")
        fused_verify, fused_writer = self.fused_out
        probe_ok = _equal(self.probe.out, self.verify.out)
        verify_ok = _equal(self.verify.out, fused_verify)
        writer_ok = _equal(self.writer.out, fused_writer)
        if not (probe_ok and verify_ok and writer_ok):
            raise RuntimeError(
                f"selfcheck verify_repeat={probe_ok} verify_bitwise={verify_ok} "
                f"writer_bitwise={writer_ok}"
            )
        verify_key = self.verify.key
        known = _FUSED.get((verify_key, self.writer.key))
        if known is not None and known.wires != self.wires:
            raise RuntimeError("two wirings for one (verify, writer) form")
        fused_key = (verify_key, self.writer.key)
        _FUSED[fused_key] = _Fused(
            fused_key, self.fused_artifact, self.wires, self.name
        )
        _WRITER_TEMPLATES.setdefault(
            self.writer.key, (self.writer.args, self.writer.kwargs)
        )
        with torch.no_grad():
            hidden = torch.zeros_like(getattr(self.probe.out, HIDDEN_FIELD))
            target = torch.zeros_like(getattr(self.probe.out, self.field))
        fill = _STAND_IN_FILL[0]
        if fill is not None:
            fill(hidden)
            fill(target)
        _STAND_INS[(variant, padded_bs)] = (hidden, target)

    def wires_str(self) -> str:
        return _wires_str(self.writer_artifact.tensor_inputs_key_paths, self.wires)


@contextlib.contextmanager
def recorder(name: str, field: str):
    """Record one fused form's warmup (block_spec_worker._warmup_commit_in_verify)."""
    if _ACTIVE[0] is not None:
        raise RuntimeError("COMMIT_IN_VERIFY: a warmup inside a window")
    rec = _Recorder(name, field)
    _ACTIVE[0] = rec
    try:
        with _routed():
            yield rec
    finally:
        _ACTIVE[0] = None


def forget(names: set[str]) -> None:
    """Drop the fused forms named here (not warmed on every rank), with the
    stand-ins of forms no longer warmed (block_spec_worker names forms
    bs{padded_bs}/{variant})."""
    for key in [k for k, entry in _FUSED.items() if entry.name in names]:
        del _FUSED[key]
    for variant, padded_bs in list(_STAND_INS):
        if f"bs{padded_bs}/{variant}" in names:
            del _STAND_INS[(variant, padded_bs)]
    _PLAN_MEMO.clear()


def warmed_names() -> set[str]:
    return {entry.name for entry in _FUSED.values()}


def counts() -> dict[str, int]:
    return dict(_COUNTS)


def reset() -> None:
    """Forget every registration, form and count, and uninstall the router (no
    form warmed; CPU tests' fresh worlds)."""
    _ROLES.clear()
    _WRITER_SCOPE[0] = contextlib.nullcontext
    _FUSED.clear()
    _STAND_INS.clear()
    _WRITER_TEMPLATES.clear()
    _FUSED_FUNCTIONS.clear()
    _ACTIVE[0] = None
    _TRACE[0] = None
    _TRACE_KEY[0] = None
    _COUNTS.clear()
    _SUMMARIZED.clear()
    _LOGGED.clear()
    _CHECK[0] = False
    _ROUTER_IN_WINDOWS[0] = False
    _PLAN_MEMO.clear()
    call_router.set_router(None)
