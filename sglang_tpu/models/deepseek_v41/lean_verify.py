# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_LEAN_VERIFY: a busy verify launches the verify executable
on a record of its bound inputs and skips the per-forward host chain.

A busy verify's host chain (TpuSpecWorker._forward_target_verify) builds the
bucket view and the ForwardBatch (a VERIFY_FB_MEMO hit), runs TpModelWorker,
ModelRunner, EagerRunner, the compile policy's prepare (a hit), the row-plan
memo's metadata (a hit; the rows built in the verify's own trace), the Engram
stage inputs and the compiled forward shim, then binds the executable's
inputs and launches it. When both memos hit, each tensor that chain binds is
one of this step's own (the draft's verify tokens, the step-start rows, the
bucket state, the Engram history) or one the memo entries hold (the entry's
batch fields, the plan's slot tables and layout buffers, cached scalars).

- Record: a full-chain verify that was a VERIFY_FB_MEMO hit and a row-plan
  hit runs with the call router capturing the target program's launch (its
  executable, bound inputs and output). Each bound input is a step source
  (found by identity under this step's roots, with every path it is found
  at) or a constant kept with its _version (the same tensor, or the same view
  of the same base, at every recorded verify). The chain must return the
  launch's output object unchanged.
- Confirm: a record serves once another full-chain verify repeats it exactly
  (executable, memo entry, plan, sources and their aliases, constants and
  their versions). Constants the chain writes or rebuilds per verify never
  confirm.
- Lean: a verify whose record is confirmed and passes the memos' own checks
  (VERIFY_FB_MEMO's entry still kept for its key on the slot tables
  slot_metadata.prepare left; the row plan's staleness and servable checks)
  and its sources' recorded aliases binds the record with this step's
  sources and launches the same executable through the artifact's
  bound-leaves entry. It repeats what the chain leaves behind: the
  ScheduleBatch fields the bucket view sets (out_cache_loc, input_ids,
  spec_info, forward_mode), spec_info's padding record and
  keep_outputs_padded, the memo's LRU and refresh_prep's submit, ModelRunner's
  pass id and new-row reset, the backend's per-forward fields and plan LRU,
  and the shim's HiCache reload gate.
- check: each executable's first CHECK_LAUNCHES lean verifies run the full
  chain instead, which must launch the same executable on the same inputs
  (the same tensors or views) and return the same output form; raises
  otherwise.
- Back-off: a full chain that records nothing to serve (its record replaced,
  or unrecordable) is a miss. After KEY_STRIKES misses of one key in a row, or
  PROCESS_STRIKES across keys, without a confirm, the verifies that cannot
  serve run the chain alone (no source walk, no capture) for BENCH_STEPS
  eligible verifies, doubling per stop up to BENCH_MAX; a confirm resets it.
- Engagement: a line after FIRST_SUMMARY eligible verifies, then every
  SUMMARY_STEPS: lean launches, the lean share and the full-chain verifies by
  reason.

Verifies both outside and inside COMMIT_IN_VERIFY windows are eligible: when a
COMMIT_IN_VERIFY window is armed, the capture delegates to the window's fused
launch, the writer's unwired inputs (plan.unwired) are a step source root, and a
lean replay launches the fused executable and hands its outputs back to the
window for commit_in_verify.take().
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import logging
from typing import Any, Callable, Optional, Sequence

import msgspec
import torch
from jax import tree_util

from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.step_span_utils import detailed_annotations_enabled
from sglang.srt.utils.nvtx_utils import profile_range
from sglang_tpu.compilation import call_router
from sglang_tpu.experimental.speculative.idle_step import in_idle_step
from sglang_tpu.models.deepseek_v41 import (
    attention_backend,
    commit_in_verify,
    engram_host,
    verify_fb_memo,
)

logger = logging.getLogger(__name__)

SITE = "lean_verify"
MODES = ("1", "check")
# check: lean verifies per executable that run the full chain and compare.
# Arbitrary; enough to cover a bucket's first steps.
CHECK_LAUNCHES = 8
# Full-chain repeats a record needs before it serves.
CONFIRMATIONS = 1
# Records kept (LRU); each keeps its memo entry and constants alive. Arbitrary:
# one per bucket and slot set in use, plus page crossings.
CAPACITY = 16
# Misses (a record replaced, or a double hit left unrecordable) in a row without
# a confirm, for one key and across keys, before recording stops: the verifies
# that cannot serve take the chain alone. A slot-table crossing replaces one
# record and the next verify confirms. Arbitrary otherwise; on TPU a recorded
# verify cost ~365 us more host than the chain alone (A-1529, T-451).
KEY_STRIKES = 3
PROCESS_STRIKES = 8
# Eligible verifies the first stop lasts; each further stop of the same key (or
# the process) before a confirm lasts twice the last, up to BENCH_MAX. Arbitrary.
BENCH_STEPS = 64
BENCH_MAX = 4096
# The engagement line is logged after the first FIRST_SUMMARY eligible verifies,
# then every SUMMARY_STEPS. Arbitrary; a step-harness configuration runs ~400.
FIRST_SUMMARY = 100
SUMMARY_STEPS = 1000
# How deep a root is searched for step sources: containers (NamedTuple,
# dataclass, Struct, tuple) one level down, plain objects their own attributes.
_ROOT_DEPTH = 2


def mode() -> str:
    """The flag's value: "" (off), "1" or "check"; anything else raises."""
    from sglang_tpu.envs import envs as tpu_envs

    value = tpu_envs.SGLANG_TPU_DSV41_LEAN_VERIFY.get() or ""
    if value and value not in MODES:
        raise ValueError(
            f"SGLANG_TPU_DSV41_LEAN_VERIFY={value!r}: expected one of {MODES} or empty"
        )
    return value


def table_sources_enabled() -> bool:
    """Whether SGLANG_TPU_DSV41_LEAN_VERIFY_TABLE_SOURCES is enabled."""
    from sglang_tpu.envs import c4_host_tail_flag
    from sglang_tpu.envs import envs as tpu_envs

    return c4_host_tail_flag(tpu_envs.SGLANG_TPU_DSV41_LEAN_VERIFY_TABLE_SOURCES)


def _slot_table_sources(slot_tables: Any) -> tuple[torch.Tensor, ...]:
    """Device tensors (and their packed ``._base`` upload buffers under
    LIFT_PACKED_VIEWS) from prepared SlotTables, in deterministic order."""
    if slot_tables is None:
        return ()
    out: list[torch.Tensor] = []

    def add(tensor: Any) -> None:
        if isinstance(tensor, torch.Tensor):
            out.append(tensor)
            if tensor._base is not None:
                out.append(tensor._base)

    add(slot_tables.full_pages_device)
    if slot_tables.swa_pages is not None:
        add(slot_tables.swa_pages)
    for ratio in sorted(slot_tables.index_pages):
        add(slot_tables.index_pages[ratio])
    return tuple(out)


def _tensor_geom(tensor: Any) -> Any:
    if not isinstance(tensor, torch.Tensor):
        return None
    base = tensor._base
    base_sig = (
        None
        if base is None
        else (base.dtype, tuple(base.shape), base.storage_offset())
    )
    return (
        tensor.dtype,
        tuple(tensor.shape),
        tensor.stride(),
        tensor.storage_offset(),
        base_sig,
    )


_SLOT_TABLES_META_CACHE: list = [None, None, None]  # [tables, sig, sources]


def _slot_carry_cut_enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.envs import host3_fast_enabled, host_ceiling_cut_flag

    return host3_fast_enabled() or host_ceiling_cut_flag(
        tpu_envs.SGLANG_TPU_DSV41_HOST_CUT_SLOT_CARRY
    )


def _slot_tables_meta(
    slot_tables: Any,
) -> tuple[Optional[tuple], tuple[torch.Tensor, ...]]:
    """Cached ``(_slot_tables_sig, _slot_table_sources)`` for an immutable
    ``SlotTables`` instance (O(1) hit across steady decode steps)."""
    if slot_tables is None:
        return None, ()
    use_cache = _slot_carry_cut_enabled()
    if use_cache and _SLOT_TABLES_META_CACHE[0] is slot_tables:
        return _SLOT_TABLES_META_CACHE[1], _SLOT_TABLES_META_CACHE[2]
    sources = _slot_table_sources(slot_tables)
    sig = _slot_tables_sig(slot_tables)
    if use_cache:
        _SLOT_TABLES_META_CACHE[0] = slot_tables
        _SLOT_TABLES_META_CACHE[1] = sig
        _SLOT_TABLES_META_CACHE[2] = sources
    return sig, sources


def _slot_tables_sig(slot_tables: Any) -> Optional[tuple]:
    """Structural geometry signature of ``slot_tables`` device tensors and any
    packed ``._base`` upload buffer: equal signatures guarantee identical
    ``lift_views`` offsets/bases and traced input shapes."""
    if slot_tables is None:
        return None
    ratios = tuple(sorted(slot_tables.index_pages))
    return (
        _tensor_geom(slot_tables.full_pages_device),
        None
        if slot_tables.swa_pages is None
        else _tensor_geom(slot_tables.swa_pages),
        tuple((r, _tensor_geom(slot_tables.index_pages[r])) for r in ratios),
    )


def log_decision(used: bool, why: str) -> None:
    logger.info(
        "[dsv41] site=%s mode=%s used=%s why=%s", SITE, mode() or "off", used, why
    )


def runner_refusal(runner: Any, model: Any) -> Optional[str]:
    """Why ModelRunner.forward does more around this server's verify than the
    lean path repeats (an optional component is on), or None."""
    from sglang.srt.eplb.expert_distribution import (
        _ExpertDistributionRecorderNoop,
        get_global_expert_distribution_recorder,
    )
    from sglang.srt.state_capturer.indexer_topk import get_global_indexer_capturer
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

    optional = {
        "canary_manager": runner.canary_manager,
        "msprobe_debugger": runner.msprobe_debugger,
        "eplb_manager": runner.eplb_manager,
        "hisparse_coordinator": runner.hisparse_coordinator,
        "uocr_greedy_graph": runner.uocr_greedy_graph,
        "lora_manager": runner.lora_manager,
    }
    for name, component in optional.items():
        if component is not None:
            return name
    if runner.enable_elastic_ep:
        return "elastic_ep"
    if getattr(model, "prepare_for_forward", None) is not None:
        return "prepare_for_forward"
    if not isinstance(
        get_global_expert_distribution_recorder(), _ExpertDistributionRecorderNoop
    ):
        return "expert_distribution_recorder"
    if get_global_experts_capturer() is not None:
        return "experts_capturer"
    if get_global_indexer_capturer() is not None:
        return "indexer_capturer"
    return None


# --- step sources ------------------------------------------------------------------


def _children(obj: Any) -> list[tuple[tuple, Any]]:
    """(path step, value) of a root's fields: ("a", name) or ("i", index)."""
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        return [(("a", name), getattr(obj, name)) for name in obj._fields]
    if isinstance(obj, (tuple, list)):
        return [(("i", i), v) for i, v in enumerate(obj)]
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return [(("a", f.name), getattr(obj, f.name)) for f in dataclasses.fields(obj)]
    if isinstance(obj, msgspec.Struct):
        return [(("a", name), getattr(obj, name)) for name in obj.__struct_fields__]
    if hasattr(obj, "__dict__") and not isinstance(obj, torch.nn.Module):
        # A plain object: its own tensor attributes only.
        return [
            (("a", name), v)
            for name, v in vars(obj).items()
            if isinstance(v, torch.Tensor)
        ]
    return []


def _source_paths(roots: Sequence[Any]) -> dict[int, list[tuple]]:
    """id(tensor) -> every (root index, path) it is found at, in walk order. Read
    before the chain runs: the chain rebinds some of the batch's fields."""
    found: dict[int, list[tuple]] = {}

    def walk(obj, root, path, depth):
        if isinstance(obj, torch.Tensor):
            found.setdefault(id(obj), []).append((root, path))
            return
        if depth == 0 or obj is None:
            return
        for step, value in _children(obj):
            walk(value, root, path + (step,), depth - 1)

    for index, root in enumerate(roots):
        if index == _BATCH_ROOT:
            # Only the ScheduleBatch fields the bucket view hands the verify
            # batch as they are (VERIFY_FB_MEMO's _FROM_VIEW from the batch).
            for name in _BATCH_FIELDS:
                walk(getattr(root, name), index, (("a", name),), _ROOT_DEPTH - 1)
        elif index == _ENGRAM_ROOT:
            if root is not None:
                # EngramDeviceHistory.history is a property, which vars() does not
                # list: the hasher's history, rebound by every commit. Reading it
                # lands relay pad's held commit first, as the chain's own read does.
                walk(root.history, index, (("a", "history"),), 0)
        else:
            walk(root, index, (), _ROOT_DEPTH)
    return found


def _getter(source: tuple) -> Callable[[Sequence[Any]], Any]:
    root, path = source
    n = len(path)
    if n == 0:

        def get(roots: Sequence[Any]) -> Any:
            return roots[root]

    elif n == 1:
        k0, key0 = path[0]
        if k0 == "a":

            def get(roots: Sequence[Any]) -> Any:
                v = roots[root]
                return None if v is None else getattr(v, key0)

        else:

            def get(roots: Sequence[Any]) -> Any:
                v = roots[root]
                return None if (v is None or key0 >= len(v)) else v[key0]

    elif n == 2:
        (k0, key0), (k1, key1) = path
        if k0 == "a" and k1 == "a":

            def get(roots: Sequence[Any]) -> Any:
                v = roots[root]
                if v is None:
                    return None
                v = getattr(v, key0)
                return None if v is None else getattr(v, key1)

        elif k0 == "a" and k1 == "i":

            def get(roots: Sequence[Any]) -> Any:
                v = roots[root]
                if v is None:
                    return None
                v = getattr(v, key0)
                return None if (v is None or key1 >= len(v)) else v[key1]

        elif k0 == "i" and k1 == "a":

            def get(roots: Sequence[Any]) -> Any:
                v = roots[root]
                if v is None or key0 >= len(v):
                    return None
                v = v[key0]
                return None if v is None else getattr(v, key1)

        else:

            def get(roots: Sequence[Any]) -> Any:
                v = roots[root]
                if v is None or key0 >= len(v):
                    return None
                v = v[key0]
                return None if (v is None or key1 >= len(v)) else v[key1]

    else:

        def get(roots: Sequence[Any]) -> Any:
            value = roots[root]
            for kind, key in path:
                if value is None:
                    return None
                if kind == "a":
                    value = getattr(value, key)
                else:
                    if key >= len(value):
                        return None
                    value = value[key]
            return value

    get.source = source
    return get


def _source_str(source: tuple) -> str:
    root, path = source
    return f"{_ROOT_NAMES[root]}" + "".join(
        f".{key}" if kind == "a" else f"[{key}]" for kind, key in path
    )


# The roots a verify's step sources are searched under (LeanVerify.forward).
_ROOT_NAMES = (
    "spec_info",
    "rows",
    "bucket_state",
    "verify_tokens",
    "verify_input",
    "batch",
    "engram",
    "commit_unwired",
    "slot_tables",
)
_BATCH_ROOT = _ROOT_NAMES.index("batch")
_ENGRAM_ROOT = _ROOT_NAMES.index("engram")
_BATCH_FIELDS = (
    "engram_history",
    "engram_staged_rows",
    "input_embeds",
    "replace_embeds",
    "replace_positions",
    "out_cache_loc_dsv4",
)


def _same_view(a: torch.Tensor, b: torch.Tensor) -> bool:
    """``a`` and ``b`` are views of one base with the same geometry (on TPU a view
    reads its base's current buffer, so either binds the same bytes)."""
    return (
        a._base is not None
        and a._base is b._base
        and a.dtype == b.dtype
        and a.shape == b.shape
        and a.stride() == b.stride()
        and a.storage_offset() == b.storage_offset()
    )


def _version(tensor: torch.Tensor) -> Optional[int]:
    return None if tensor.is_inference() else tensor._version


# --- the router capture ------------------------------------------------------------


class _Launch:
    """The full chain's launch of the target program (or COMMIT_IN_VERIFY's fused
    program when a window is armed): its executable, bound inputs (in the
    executable's order), output, the output's fields then, and the fused entry
    (or None for a standalone verify)."""

    __slots__ = ("artifact", "inputs", "out", "fields", "fused")

    def __init__(self, artifact, inputs, out, *, fused=None):
        self.artifact = artifact
        self.inputs = tuple(inputs)
        self.out = out
        self.fields = _fields(out)
        self.fused = fused


def _fields(out: Any) -> Optional[dict]:
    return dict(vars(out)) if hasattr(out, "__dict__") else None


def _same_fields(a: Optional[dict], b: Optional[dict]) -> bool:
    """The same attribute names holding the same objects."""
    if a is None or b is None:
        return a is b
    return a.keys() == b.keys() and all(a[name] is b[name] for name in a)


def _bound_inputs(artifact: Any, call: tuple) -> list[torch.Tensor]:
    """The explicit tensor inputs ``artifact`` binds from ``call``, in its order
    (its own launch's getters, else the walk)."""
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


class _Capture:
    """The call router while a full chain runs: the target program's call is
    launched as CompiledFunction.__call__ would (or through an armed
    COMMIT_IN_VERIFY window's fused launch), and kept; every other call goes to
    the router installed before, if any."""

    def __init__(self, program: Any, win: Any = None):
        self.program = program
        self.win = win
        self.launch: Optional[_Launch] = None
        self.launches = 0
        self.previous = call_router.ROUTER[0]

    def route(self, compiled: Any, kind: str, args: tuple, kwargs: dict) -> Any:
        if compiled is self.program and kind == "call":
            self.launches += 1
            if self.win is not None:
                fused_launch = self.win.launch_for_capture(compiled, args, kwargs)
                if fused_launch is not None:
                    fused, inputs, verify_out = fused_launch
                    if self.launch is None:
                        self.launch = _Launch(
                            fused.artifact, inputs, verify_out, fused=fused
                        )
                    return verify_out
            artifact = compiled._get_artifact(args, kwargs)
            call = (args, kwargs)
            inputs = _bound_inputs(artifact, call)
            # The leaves just bound are the ones artifact(call) would bind.
            out = artifact(call, leaves=inputs)
            if self.launch is None:
                self.launch = _Launch(artifact, inputs, out)
            return out
        previous = self.previous
        if previous is None:
            return call_router.NOT_ROUTED
        return previous(compiled, kind, args, kwargs)


@contextlib.contextmanager
def _capturing(program: Any, win: Any = None):
    capture = _Capture(program, win=win)
    call_router.set_router(capture.route)
    try:
        yield capture
    finally:
        call_router.set_router(capture.previous)


# --- records -------------------------------------------------------------------------


def _memo_owned_ids(
    fb_entry: Any, plan_tables: Any, plan_buffers: Any
) -> set[int]:
    """id() of every tensor (and its view base) held by ``fb_entry`` or a row
    plan's ``plan_tables`` / ``plan_buffers``."""
    owned: set[int] = set()

    def walk(obj: Any, depth: int) -> None:
        if isinstance(obj, torch.Tensor):
            owned.add(id(obj))
            if obj._base is not None:
                owned.add(id(obj._base))
            return
        if depth == 0 or obj is None:
            return
        if isinstance(obj, dict):
            for value in obj.values():
                walk(value, depth - 1)
            return
        for _, value in _children(obj):
            walk(value, depth - 1)

    walk(plan_tables, 2)
    walk(plan_buffers, 2)
    walk(fb_entry.batch, 2)
    walk(fb_entry.loaded, 2)
    return owned


class _Record:
    """One lean verify record: the verify (or fused verify+commit) executable,
    per bound input the constant every recorded verify bound (None for a step
    source) with its _version, the step sources ((input position, getter)), the
    alias pairs among the sources' paths, the VERIFY_FB_MEMO entry, the row
    plan's tables, buffers and layout, the backend's per-forward value the chain
    set, and (when fused) the COMMIT_IN_VERIFY fused entry and unwired length."""

    __slots__ = (
        "artifact",
        "fused",
        "unwired_len",
        "inputs",
        "versions",
        "guarded",
        "per_step",
        "aliases",
        "sources",
        "fb_entry",
        "plan_tables",
        "plan_buffers",
        "layout",
        "slot_tables_sig",
        "dp_rows_uniform",
        "confirmed",
        "from_double_hit",
        "launches",
    )

    def __init__(
        self,
        launch,
        *,
        sources,
        fb_entry,
        plan,
        dp_rows_uniform,
        unwired_len: int = 0,
        from_double_hit: bool = True,
        slot_tables_sig: Optional[tuple] = None,
    ):
        self.artifact = launch.artifact
        self.fused = launch.fused
        self.unwired_len = unwired_len
        per_step, aliases = [], []
        inputs, versions, guarded = [], [], []
        for pos, tensor in enumerate(launch.inputs):
            found = sources.get(id(tensor))
            if found is None:
                version = _version(tensor)
                inputs.append(tensor)
                versions.append(version)
                if version is not None:
                    guarded.append((tensor, version))
                continue
            inputs.append(None)
            versions.append(None)
            first = _getter(found[0])
            per_step.append((pos, first))
            aliases.extend((first, _getter(other)) for other in found[1:])
        self.inputs = tuple(inputs)
        self.versions = tuple(versions)
        self.guarded = tuple(guarded)
        self.per_step = tuple(per_step)
        self.aliases = tuple(aliases)
        # What mismatch compares: where each source binds and the alias pairs.
        self.sources = tuple((pos, get.source) for pos, get in self.per_step) + tuple(
            (a.source, b.source) for a, b in self.aliases
        )
        self.fb_entry = fb_entry
        self.plan_tables = plan.tables
        self.plan_buffers = plan.buffers
        self.layout = plan.layout_str
        self.slot_tables_sig = slot_tables_sig
        self.dp_rows_uniform = dp_rows_uniform
        self.confirmed = 0
        self.from_double_hit = from_double_hit
        self.launches = 0

    def unguarded(self) -> Optional[int]:
        """A constant whose writes cannot be seen (an inference tensor), or None."""
        for pos, (kept, version) in enumerate(zip(self.inputs, self.versions)):
            if kept is not None and version is None:
                return pos
        return None

    def constants_written(self) -> bool:
        """Whether any constant tensor was written in-place since recording."""
        for kept, version in self.guarded:
            if kept._version != version:
                return True
        return False

    def mismatch(self, other: _Record) -> Optional[str]:
        """Why ``other`` (a later full-chain verify's record) does not repeat this
        one, or None."""
        if other.artifact is not self.artifact:
            return "executable"
        if other.fused is not self.fused or other.unwired_len != self.unwired_len:
            return "fused"
        if other.fb_entry is not self.fb_entry:
            return "memo_entry"
        if (
            other.plan_tables is not self.plan_tables
            or other.plan_buffers is not self.plan_buffers
            or other.layout != self.layout
        ):
            return "plan"
        if other.slot_tables_sig != self.slot_tables_sig:
            return "tables"
        if other.dp_rows_uniform != self.dp_rows_uniform:
            return "backend"
        if other.sources != self.sources:
            return "sources"
        return next(self._constants_changed(other), None)

    def is_memo_refresh(self, fresh: _Record, *, fb_entry: Any, plan: Any) -> bool:
        """Whether ``fresh`` repeats this confirmed record after a memo/slot-table
        refresh: same executable, fused form, backend state and step sources, and
        every constant either unchanged from this record or owned by the new
        ``fb_entry`` / ``plan``."""
        if (
            fresh.artifact is not self.artifact
            or fresh.fused is not self.fused
            or fresh.unwired_len != self.unwired_len
            or fresh.dp_rows_uniform != self.dp_rows_uniform
            or fresh.layout != self.layout
            or fresh.sources != self.sources
        ):
            return False
        if (
            fresh.fb_entry is self.fb_entry
            and fresh.plan_tables is self.plan_tables
            and fresh.plan_buffers is self.plan_buffers
        ):
            return False
        old_owned = _memo_owned_ids(
            self.fb_entry, self.plan_tables, self.plan_buffers
        )
        new_owned = _memo_owned_ids(fb_entry, plan.tables, plan.buffers)
        for kept, now, version in zip(self.inputs, fresh.inputs, self.versions):
            if kept is None:
                continue
            if (now is kept or _same_view(now, kept)) and kept._version == version:
                continue
            kept_owned = id(kept) in old_owned or (
                kept._base is not None and id(kept._base) in old_owned
            )
            now_owned = id(now) in new_owned or (
                now._base is not None and id(now._base) in new_owned
            )
            if kept_owned and now_owned:
                continue
            return False
        return True

    def _constants_changed(self, other: _Record):
        """Each constant ``other`` does not repeat, in input order, as
        "input:<pos>" (another tensor) or "written:<pos>" (written since)."""
        for pos, (kept, now, version) in enumerate(
            zip(self.inputs, other.inputs, self.versions)
        ):
            if kept is None:
                continue
            if now is not kept and not _same_view(now, kept):
                yield f"input:{pos}"
            elif kept._version != version:
                yield f"written:{pos}"

    def changed_paths(self, other: _Record) -> list[str]:
        """Every constant ``other`` does not repeat, by kind and input path (the
        log names them all; mismatch stops at the first)."""
        out = []
        for why in self._constants_changed(other):
            kind, _, pos = why.partition(":")
            out.append(f"{kind}:{self.path(int(pos))}")
        return out

    def bind(self, roots: Sequence[Any]) -> Optional[list]:
        """This verify's inputs, or None when its sources do not alias as
        recorded or a source has another shape than traced."""
        for a, b in self.aliases:
            av = a(roots)
            if av is None or av is not b(roots):
                return None
        inputs = list(self.inputs)
        shapes = self.artifact.tensor_inputs_traced_shapes
        for pos, get in self.per_step:
            tensor = get(roots)
            if not isinstance(tensor, torch.Tensor) or tensor.shape != shapes[pos]:
                return None
            inputs[pos] = tensor
        return inputs

    def path(self, pos: int) -> str:
        return tree_util.keystr(self.artifact.tensor_inputs_key_paths[pos])


def _same_inputs(a: Sequence[torch.Tensor], b: Sequence[torch.Tensor]) -> list[int]:
    """Positions where ``a`` and ``b`` bind other tensors (not the same tensor or
    view)."""
    if len(a) != len(b):
        return [-1]
    return [
        pos for pos, (x, y) in enumerate(zip(a, b)) if not (x is y or _same_view(x, y))
    ]


def _same_form(a: Any, b: Any) -> bool:
    """Two outputs of one executable: the same type, tree and leaf forms."""
    left, tree_a = tree_util.tree_flatten(a)
    right, tree_b = tree_util.tree_flatten(b)
    return (
        type(a) is type(b)
        and tree_a == tree_b
        and all(
            not isinstance(x, torch.Tensor)
            or (
                isinstance(y, torch.Tensor)
                and x.shape == y.shape
                and x.dtype == y.dtype
                and x.device == y.device
            )
            for x, y in zip(left, right)
        )
    )


class _Backoff:
    """Misses in a row without a confirm (``streak``), the last stop's length and
    the eligible-verify count recording stays stopped until (``until``)."""

    __slots__ = ("streak", "length", "until")

    def __init__(self) -> None:
        self.streak = 0
        self.length = 0
        self.until = 0

    def miss(self, *, step: int, strikes: int) -> bool:
        """Count a miss at eligible verify ``step``; True when recording stops."""
        self.streak += 1
        if self.streak < strikes:
            return False
        self.length = min(2 * self.length, BENCH_MAX) if self.length else BENCH_STEPS
        self.until = step + self.length
        return True

    def confirmed(self) -> None:
        self.streak = 0
        self.length = 0


# --- the worker's lean verify ---------------------------------------------------------


class LeanVerify:
    """One spec worker's lean verify: its records, counts and the objects the
    chain would use (the target program, VERIFY_FB_MEMO, the target backend,
    runner, compile policy and forward shim)."""

    def __init__(
        self,
        *,
        program: Any,
        memo: Any,
        runner: Any,
        buckets: frozenset,
        width: int,
        check: bool,
        table_sources: Optional[bool] = None,
    ):
        self.program = program
        self.memo = memo
        self.runner = runner
        self.backend = runner.attn_backend
        self.policy = runner.compile_policy
        self.shim = self.policy.compiled_forward_shim
        self.buckets = buckets
        self.width = width
        self.check = check
        self.table_sources = (
            table_sources_enabled() if table_sources is None else bool(table_sources)
        )
        self.records: collections.OrderedDict = collections.OrderedDict()
        # Misses per record key (LRU, as records) and across keys.
        self._key_misses: collections.OrderedDict = collections.OrderedDict()
        self._process_misses = _Backoff()
        self._owner = None
        # Check-mode full chains per executable, by id(): _CompiledArtifact is an
        # eq dataclass (unhashable); its executables live for the server's life.
        self.checks: dict[int, int] = {}
        self.counts: dict[str, int] = {}
        self._summarized: dict[str, int] = {}
        self._logged: set = set()

    # The entry point (TpuSpecWorker._forward_target_verify) ------------------------

    def forward(
        self,
        *,
        batch: Any,
        bucket_state: Any,
        verify_tokens: torch.Tensor,
        rows: Any,
        verify_input: Any,
        spec_info: Any,
        logits_output_mode: Any,
        rows_in_trace: bool,
        chain: Optional[Callable[[], Any]] = None,
        chain_target: Optional[Callable[..., Any]] = None,
    ) -> Any:
        """The verify's LogitsProcessorOutput: replayed from a record, else from
        ``chain`` (the full host chain), recorded or checked on the way."""
        def _run_chain():
            if chain is not None:
                return chain()
            return chain_target(
                batch=batch,
                bucket_state=bucket_state,
                verify_tokens=verify_tokens,
                rows=rows,
                verify_input=verify_input,
                spec_info=spec_info,
                logits_output_mode=logits_output_mode,
                lean_chain=True,
            )

        padded_bs = int(bucket_state.seq_lens.shape[0])
        if padded_bs not in self.buckets or in_idle_step():
            return _run_chain()
        self._count("steps")
        from sglang_tpu.envs import host3_fast_enabled

        host3 = host3_fast_enabled()
        win = commit_in_verify.armed_window()
        plan_key = None if win is None else (win.plan.key, win.plan.wires)
        req_cpu = verify_input.req_pool_indices_cpu
        if host3 and not req_cpu.is_inference():
            cached_rc = getattr(self, "_req_cpu_cache", None)
            rc_ver = req_cpu._version
            if (
                cached_rc is not None
                and cached_rc[0] is req_cpu
                and cached_rc[1] == rc_ver
            ):
                req_slots = cached_rc[2]
            else:
                req_slots = tuple(req_cpu.tolist())
                self._req_cpu_cache = (req_cpu, rc_ver, req_slots)
        else:
            req_slots = tuple(req_cpu.tolist())
        memo_key = (
            padded_bs,
            int(verify_input.seq_lens_cpu.shape[0]),
            self.width,
            rows_in_trace,
            req_slots,
            tuple(req.rid for req in batch.reqs),
        )
        key = (
            (memo_key, logits_output_mode)
            if plan_key is None
            else (memo_key, logits_output_mode, plan_key)
        )
        prepared_tables = self.backend._slot_tables if self.table_sources else None
        if self.table_sources:
            slot_tables_sig, slot_table_srcs = _slot_tables_meta(prepared_tables)
        else:
            slot_tables_sig, slot_table_srcs = None, None
        roots = (
            spec_info,
            rows,
            bucket_state,
            verify_tokens,
            verify_input,
            batch,
            self._engram_owner(),
            None if win is None else win.plan.unwired,
            slot_table_srcs,
        )
        record = self.records.get(key)
        longest_kv = None
        if host3 and record is not None:
            from sglang_tpu.experimental.speculative import host_input_memo

            longest_kv = host_input_memo.max_kv_len_after_rows(
                verify_input, self.width, int(req_cpu.shape[0])
            )
        self._step_slot_tables_sig = slot_tables_sig
        self._step_longest_kv = longest_kv
        try:
            why, plan = (
                self._servable(record, memo_key, verify_input, spec_info)
                if win is None
                else self._servable(record, memo_key, verify_input, spec_info, win=win)
            )
        finally:
            self._step_slot_tables_sig = None
            self._step_longest_kv = None
        inputs = None
        if why is None:
            inputs = record.bind(roots)
            if inputs is None:
                why = "sources"
        if why is not None:
            self._count("full:" + why)
            if self._stopped(key):
                # Recording missed too often: the chain alone, as with the flag off.
                self._count("stopped")
                self._summarize()
                return _run_chain()
            return self._full(
                key,
                memo_key,
                roots,
                _run_chain,
                win=win,
                probe=None,
                slot_tables_sig=slot_tables_sig,
            )
        if self.check and self.checks.get(id(record.artifact), 0) < CHECK_LAUNCHES:
            return self._full(
                key,
                memo_key,
                roots,
                _run_chain,
                win=win,
                probe=(record, inputs, padded_bs),
                slot_tables_sig=slot_tables_sig,
            )
        if win is None:
            return self._lean(
                key, record, plan, inputs, batch, bucket_state, rows, spec_info
            )
        return self._lean(
            key, record, plan, inputs, batch, bucket_state, rows, spec_info, win=win
        )

    # Lean ----------------------------------------------------------------------------

    def _servable(self, record, memo_key, verify_input, spec_info, win=None):
        """(why the record cannot serve this verify, None) or (None, its plan)."""
        slot_tables_sig = getattr(self, "_step_slot_tables_sig", None)
        longest_kv = getattr(self, "_step_longest_kv", None)
        if record is None:
            return "first", None
        if record.confirmed < CONFIRMATIONS:
            return "unconfirmed", None
        if win is not None:
            fused = record.fused
            if (
                fused is None
                or win.plan is None
                or win.plan.wires != fused.wires
                or len(win.plan.unwired) != record.unwired_len
                or not commit_in_verify.is_active_fused(fused)
            ):
                return "civ_plan", None
            if win.needs_check(fused):
                return "civ_check", None
        elif record.fused is not None:
            return "civ_plan", None
        if self.runner.device_timer is not None:
            # The metrics reporter may attach it after startup; it times the
            # chain's forward.
            return "device_timer", None
        if detailed_annotations_enabled() and torch.autograd._profiler_enabled():
            # ModelRunner.forward's step span then names the batch's details.
            return "profiler_annotations", None
        if record.constants_written():
            return "written", None
        fb_entry = record.fb_entry
        # VerifyFbMemo.reuse's checks.
        if self.memo.entry(memo_key) is not fb_entry:
            return "fb_entry", None
        if self.table_sources:
            sig = (
                slot_tables_sig
                if slot_tables_sig is not None
                else _slot_tables_meta(self.backend._slot_tables)[0]
            )
            if self.backend._slot_tables is None or sig != record.slot_tables_sig:
                return "tables", None
        elif self.backend._slot_tables is not fb_entry.tables:
            return "tables", None
        # _row_plan_metadata's checks, on the batch's host KV lengths
        # (_bucket_view's) and positions.
        why, plan = attention_backend.lean_row_plan(
            self.backend,
            row_key=fb_entry.row_key,
            slots=fb_entry.row_slots,
            seq_lens_cpu=(
                None
                if longest_kv is not None
                else verify_input.padded_kv_lens_after_rows(self.width)[0]
            ),
            positions=spec_info.positions,
            allow_new_tables=self.table_sources,
            longest_kv=longest_kv,
        )
        if why is not None:
            return "row_plan_" + why, None
        if (
            (not self.table_sources and plan.tables is not record.plan_tables)
            or plan.buffers is not record.plan_buffers
            or plan.layout_str != record.layout
        ):
            return "row_plan", None
        return None, plan

    def _lean(
        self, key, record, plan, inputs, batch, bucket_state, rows, spec_info, win=None
    ):
        fb_entry = record.fb_entry
        # _build_verify_batch's and the bucket view's ScheduleBatch writes.
        batch.out_cache_loc = rows.flat_cache_locs
        batch.input_ids = spec_info.draft_token
        batch.spec_info = spec_info
        batch.forward_mode = ForwardMode.TARGET_VERIFY
        spec_info.keep_outputs_padded = True
        # ModelRunner.forward's.
        self.runner.forward_pass_id += 1
        self.runner._reset_new_request_rows()
        # The memo hit's load and prepare.
        spec_info.record_padding(**fb_entry.padding)
        self.memo.served_lean(
            fb_entry,
            policy=self.policy,
            prep_tensors=(
                spec_info.draft_token,
                spec_info.positions,
                rows.flat_cache_locs,
                batch.input_embeds,
                bucket_state.seq_lens,
                bucket_state.req_pool_indices,
                getattr(spec_info, "hidden_states", None),
            ),
        )
        # init_forward_metadata's row-plan hit.
        attention_backend.lean_skip_metadata(
            self.backend,
            row_key=fb_entry.row_key,
            plan=plan,
            dp_rows_uniform=record.dp_rows_uniform,
        )
        self.shim.wait_for_hicache_reload()
        # ModelRunner.forward's step span (build_step_span_name), for profiles.
        if torch.autograd._profiler_enabled():
            with profile_range(f"step[VERIFY bs={int(bucket_state.seq_lens.shape[0])}]"):
                out = record.artifact(None, leaves=inputs)
        else:
            out = record.artifact(None, leaves=inputs)
        if win is not None:
            out = win.complete_lean_launch(record.fused, out)
        self.records.move_to_end(key)
        record.launches += 1
        self._count("lean")
        if record.launches == 1:
            logger.info(
                "[dsv41] site=%s used=True step=bs%d inputs=%d per_step=%d records=%d%s",
                SITE,
                int(bucket_state.seq_lens.shape[0]),
                len(inputs),
                len(record.per_step),
                len(self.records),
                f" fused={record.fused.name}" if record.fused is not None else "",
            )
            self._log_once(
                ("sources", record.fused is not None),
                "[dsv41] site=%s sources=%s",
                SITE,
                [
                    f"{record.path(pos)}<-{_source_str(get.source)}"
                    for pos, get in record.per_step
                ],
            )
        self._summarize()
        return out

    # The full chain --------------------------------------------------------------------

    def _full(
        self,
        key,
        memo_key,
        roots,
        chain,
        *,
        win,
        probe,
        slot_tables_sig: Optional[tuple] = None,
    ):
        """The full chain under the router capture; then a _check probe's
        comparison, and a record learned, refreshed or confirmed."""
        stats = verify_fb_memo.STATS
        before = (stats["hit"], stats["miss"], *attention_backend.row_plan_memo_counts())
        sources = _source_paths(roots)
        capture_cm = (
            _capturing(self.program)
            if win is None
            else _capturing(self.program, win=win)
        )
        with capture_cm as capture:
            out = chain()
        launch = capture.launch
        if probe is not None:
            self._check_probe(probe, launch, capture.launches, out)
        hit, miss, plan_hit, plan_miss = before
        double_hit = (stats["hit"], stats["miss"]) == (hit + 1, miss) and (
            attention_backend.row_plan_memo_counts() == (plan_hit + 1, plan_miss)
        )
        fb_entry = self.memo.entry(memo_key)
        plan = (
            None
            if fb_entry is None
            else attention_backend.row_plan(self.backend, fb_entry.row_key)
        )
        if not double_hit and (
            fb_entry is None or plan is None or fb_entry.tables is not plan.tables
        ):
            self._summarize()
            return out
        why = self._unrecordable(launch, capture.launches, out, armed=win is not None)
        if why is None:
            self._learn(
                key,
                fb_entry=fb_entry,
                plan=plan,
                sources=sources,
                launch=launch,
                unwired_len=0 if win is None else len(win.plan.unwired),
                double_hit=double_hit,
                slot_tables_sig=slot_tables_sig,
            )
        else:
            self._count("unrecorded:" + why.partition(":")[0])
            self._log_once(
                ("unrecorded", why),
                "[dsv41] site=%s used=False why=unrecordable:%s",
                SITE,
                why,
            )
            if double_hit:
                self._missed(key)
        self._summarize()
        return out

    @staticmethod
    def _unrecordable(launch, launches, out, *, armed: bool = False) -> Optional[str]:
        if launch is None or launches != 1:
            return f"launches={launches}"
        if armed != (launch.fused is not None):
            return "civ_fallback"
        artifact = launch.artifact
        if artifact.mutated_input_paths or artifact.rng_device is not None:
            return "mutated_or_rng"
        if out is not launch.out or not _same_fields(_fields(out), launch.fields):
            # The chain rebound or added a field of the executable's output.
            return "output"
        return None

    def _learn(
        self,
        key,
        *,
        fb_entry,
        plan,
        sources,
        launch,
        unwired_len: int,
        double_hit: bool,
        slot_tables_sig: Optional[tuple] = None,
    ) -> None:
        if fb_entry is None or plan is None:
            self._count("unrecorded:entry")
            if double_hit:
                self._missed(key)
            return
        fresh = _Record(
            launch,
            sources=sources,
            fb_entry=fb_entry,
            plan=plan,
            dp_rows_uniform=self.backend.dp_rows_uniform,
            unwired_len=unwired_len,
            from_double_hit=double_hit,
            slot_tables_sig=slot_tables_sig,
        )
        unguarded = fresh.unguarded()
        if unguarded is not None:
            self._count("unrecorded:inference")
            self._log_once(
                ("inference",),
                "[dsv41] site=%s used=False why=unrecordable:inference_tensor %s",
                SITE,
                fresh.path(unguarded),
            )
            if double_hit:
                self._missed(key)
            return
        record = self.records.get(key)
        why = "first" if record is None else record.mismatch(fresh)
        if why is None:
            if double_hit:
                record.confirmed += 1
                record.from_double_hit = True
                self.records.move_to_end(key)
                self._count("confirm")
                self._confirmed(key)
            return
        if (
            record is not None
            and record.confirmed >= CONFIRMATIONS
            and record.is_memo_refresh(fresh, fb_entry=fb_entry, plan=plan)
        ):
            fresh.confirmed = record.confirmed
            fresh.from_double_hit = True
            if self.table_sources and record.launches > 0:
                # Already logged on first lean launch: avoid repeated rank-wide
                # info logs after a memo/table refresh.
                fresh.launches = record.launches
            self.records[key] = fresh
            self.records.move_to_end(key)
            self._count("refresh")
            self._confirmed(key)
            return
        if (
            not double_hit
            and record is not None
            and record.fb_entry is fb_entry
            and record.plan_tables is plan.tables
            and record.plan_buffers is plan.buffers
            and record.layout == plan.layout_str
        ):
            return
        if record is not None and double_hit:
            self._replaced(record, fresh, why)
            if record.from_double_hit:
                self._missed(key)
        self.records[key] = fresh
        self.records.move_to_end(key)
        if len(self.records) > CAPACITY:
            self.records.popitem(last=False)
        self._count("record")

    def _replaced(self, record, fresh, why: str) -> None:
        """Count a record ``fresh`` replaces; logged once per first difference,
        naming every constant that changed."""
        kind, _, pos = why.partition(":")
        detail = f"{kind}:{record.path(int(pos))}" if pos else why
        self._count("replaced:" + kind)
        if ("replaced", detail) in self._logged:
            return
        changed = record.changed_paths(fresh) if pos else []
        self._log_once(
            ("replaced", detail),
            "[dsv41] site=%s record_replaced why=%s confirmed=%d changed=%d%s",
            SITE,
            detail,
            record.confirmed,
            len(changed),
            f" also={changed[1:9]}" if len(changed) > 1 else "",
        )

    # The recording back-off -----------------------------------------------------------

    def _stopped(self, key) -> bool:
        """Whether recording is stopped for ``key`` (or the process)."""
        step = self.counts.get("steps", 0)
        if step < self._process_misses.until:
            return True
        misses = self._key_misses.get(key)
        return misses is not None and step < misses.until

    def _missed(self, key) -> None:
        """A full chain that recorded nothing to serve: one more miss for ``key``
        and the process; recording stops at KEY_STRIKES / PROCESS_STRIKES."""
        misses = self._key_misses.get(key)
        if misses is None:
            misses = self._key_misses[key] = _Backoff()
            if len(self._key_misses) > CAPACITY:
                self._key_misses.popitem(last=False)
        self._key_misses.move_to_end(key)
        step = self.counts.get("steps", 0)
        for scope, backoff, strikes in (
            ("key", misses, KEY_STRIKES),
            ("process", self._process_misses, PROCESS_STRIKES),
        ):
            if backoff.miss(step=step, strikes=strikes):
                self._count("stop:" + scope)
                self._log_once(
                    ("stop", scope),
                    "[dsv41] site=%s record_stopped scope=%s misses=%d verifies=%d "
                    "(logged once per scope)",
                    SITE,
                    scope,
                    backoff.streak,
                    backoff.length,
                )

    def _confirmed(self, key) -> None:
        misses = self._key_misses.get(key)
        if misses is not None:
            misses.confirmed()
        self._process_misses.confirmed()

    def _check_probe(self, probe, launch, launches, out) -> None:
        """check mode: the full chain must launch the record's executable once on
        the lean inputs and return an output of the same form; raises otherwise."""
        record, inputs, padded_bs = probe
        executable = id(record.artifact)
        checks = self.checks[executable] = self.checks.get(executable, 0) + 1
        diff = (
            [-1]
            if launch is None or launches != 1 or launch.artifact is not record.artifact
            else _same_inputs(launch.inputs, inputs)
        )
        form = launch is not None and _same_form(launch.out, out)
        self._count("checks")
        logger.info(
            "[dsv41] site=lean_verify_check step=bs%d check=%d inputs_equal=%s "
            "output_form=%s",
            padded_bs,
            checks,
            not diff,
            form,
        )
        if diff or not form:
            paths = [record.path(pos) if pos >= 0 else "launch" for pos in diff[:8]]
            raise RuntimeError(
                "LEAN_VERIFY check: the full chain launched other inputs than the "
                f"lean record at {paths} (output form equal: {form})"
            )

    # Bookkeeping -----------------------------------------------------------------------

    def _engram_owner(self) -> Any:
        """The Engram device history (its ``history`` is rebound per commit), or
        None; kept once found."""
        owner = self._owner
        if owner is None:
            hasher = self.policy._engram_hasher
            owner = None if hasher is None else engram_host.device_history(hasher)
            self._owner = owner
        return owner

    def _count(self, name: str) -> None:
        self.counts[name] = self.counts.get(name, 0) + 1

    def _log_once(self, key: tuple, message: str, *args: Any) -> None:
        if key not in self._logged:
            self._logged.add(key)
            logger.info(message, *args)

    def _summarize(self) -> None:
        steps = self.counts.get("steps", 0)
        last = self._summarized.get("steps", 0)
        if steps - last < (SUMMARY_STEPS if last else FIRST_SUMMARY):
            return
        delta = {k: v - self._summarized.get(k, 0) for k, v in self.counts.items()}

        def by_reason(prefix: str) -> dict:
            return {
                k[len(prefix) :]: v
                for k, v in sorted(delta.items())
                if k.startswith(prefix) and v
            }

        lean, window = delta.get("lean", 0), delta.get("steps", 0)
        total_lean = self.counts.get("lean", 0)
        logger.info(
            "[dsv41] site=%s used=%s steps=%d lean=%d hit_rate=%.3f full_by_reason=%s "
            "record=%d confirm=%d refresh=%d replaced=%s unrecorded=%s checks=%d records=%d "
            "total_steps=%d total_lean=%d total_hit_rate=%.3f stopped=%d stops=%s",
            SITE,
            total_lean > 0,
            window,
            lean,
            lean / max(window, 1),
            by_reason("full:"),
            delta.get("record", 0),
            delta.get("confirm", 0),
            delta.get("refresh", 0),
            by_reason("replaced:"),
            by_reason("unrecorded:"),
            delta.get("checks", 0),
            len(self.records),
            steps,
            total_lean,
            total_lean / max(steps, 1),
            delta.get("stopped", 0),
            by_reason("stop:"),
        )
        self._summarized = dict(self.counts)
