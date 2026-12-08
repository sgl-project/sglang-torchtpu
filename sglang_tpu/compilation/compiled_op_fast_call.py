# SPDX-License-Identifier: Apache-2.0
"""compiled_op serving-call fast path (SGLANG_TPU_DSV41_COMPILED_OP_FAST_CALL).

Each serving call of a ``compiled_op`` helper binds the signature, applies the
defaults, canonicalises every tensor leaf (``tree_map``), builds the
direct_compile specialization key (a pytree TreeSpec plus one tuple per leaf)
and looks the artifact up: ≈70–110 µs of host Python per call on the c4 shapes,
≈6 calls per busy decode cycle.

This module maps a cheap one-pass fingerprint of the raw ``(args, kwargs)`` to
what the generic path computed for the first call with that fingerprint:

* the binding plan (where each bound positional / keyword argument comes from:
  a caller position, a caller keyword or a scalar default), and
* for a real ``CompiledFunction``: the artifact ``_get_artifact`` returned for
  the specialization key, which the fast path then calls with the same
  ``(args, kwargs)`` ``CompiledFunction.__call__`` would pass it.

Fingerprint (``fingerprint``): the caller's keyword names in order, then per
argument a recursive leaf code:

* ``torch.Tensor`` (strided, not a conj / neg view): shape, stride, storage
  offset, dtype, device and form (view or own buffer); a subclass (not a
  registered pytree node) also by its type;
* ``tuple`` / ``list`` (exact types) and namedtuples: type and the children's
  codes;
* ``dict`` (exact type, ``str`` keys): the keys in order and the children's codes;
* ``int`` / ``float`` / ``bool`` / ``str`` / ``None`` / ``torch.dtype``: type and
  value (a float also by its sign, so -0.0 is apart from 0.0; NaN is refused);
* anything else (dataclasses, other pytree nodes, symbolic sizes):
  no fingerprint, the generic path.

Why it is complete: ``signature.bind`` depends only on how many positional
arguments there are and which keywords, in which order, the caller passed; the
canonicalisation clones exactly the tensors whose storage offset or strides are
not the contiguous ones (both in the fingerprint), so a learned fingerprint
always reproduces "no clone"; the specialization key is a function of the bound
structure (container types, lengths, dict keys and their order, keyword order)
and of each leaf's (shape, dtype, str(device)) or (type name, value), all of
which the fingerprint pins. The form is not read by the key or by the
canonicalisation; it is kept as a guard because the TPU flips views to owned
buffers when tensors are routed through a compiled op.

Learning (``learn``, after a generic call): the plan is rebuilt from the raw
arguments and must give the generic path's canonical arguments leaf for leaf
(the same tensor objects, the same scalars, the same containers and key order);
for a ``CompiledFunction`` the key is recomputed from the canonical arguments and
its artifact must already be in the cache. Anything else is not learned.

Invalidation: the learned artifacts of a ``CompiledFunction`` belong to one
snapshot of its cache (the dict object, its length and the mutation count that
direct_compile's ``_ArtifactCache`` bumps on every store, deletion or clear).
Any change (a new specialization, a shared warmup replacing an artifact, a
cleared or replaced cache) drops them;
the next generic call relearns. The fast path never compiles, so compile counts,
warmup and precompile (``_warmup_async`` calls never come here), the
``fail_on_recompile`` gate (a new shape misses and takes the generic path) and
SPMD-shared keys (built in warmup by the generic path) are unchanged.
``SGLANG_ENABLE_TORCH_COMPILE`` is read before the seam, as before.

Other compiled functions (``direct_compile`` stand-ins in tests): only the
binding and canonicalisation are skipped; the call goes to the function itself.

Threads: lookups take no lock (dict reads, an immutable per-snapshot state
object swapped atomically); learning holds ``_lock``.

Engagement: one line per (op, used, why):
"[dsv41] site=compiled_op_fast_call used=True why=artifact|bind op=..." on the
first learned fingerprint, "used=False why=node|clone|default" on the first one
that cannot be learned; every 2^17 hits a ``stats=`` line.

Off (the default): the hook is not registered and the seam returns ``None``.
"""

from __future__ import annotations

import logging
import math
import threading
from typing import Any

import torch
from torch.utils._pytree import SUPPORTED_NODES, is_namedtuple_class

logger = logging.getLogger(__name__)

MISS = object()

_ATTR = "_cop_fast_state"
# Learned fingerprints per compiled function (shapes are bucketed, so a handful).
_MAX_ENTRIES = 1024
_LOG_EVERY = 1 << 17

_Tensor = torch.Tensor
_STRIDED = torch.strided
_SCALARS = frozenset({int, float, bool, str, type(None), torch.dtype})

_lock = threading.Lock()
_logged: set = set()
# Best-effort counters (unlocked increments, may lose updates across threads);
# _log_once may log a line twice under a race. Neither affects which artifact runs.
STATS = {"hit": 0, "miss": 0, "learned": 0, "uncacheable": 0, "reset": 0}


class _Uncacheable(Exception):
    pass


def _tensor_leaf(x: Any) -> tuple:
    # Only strided, non-conjugated, non-negated tensors: anything else (sparse,
    # nested, conj / neg views, a subclass without strides) takes the generic path.
    if x.layout is not _STRIDED or x.is_conj() or x.is_neg():
        raise _Uncacheable
    try:
        return (
            x.shape,
            x.stride(),
            x.storage_offset(),
            x.dtype,
            x.device,
            x._base is None,
        )
    except (RuntimeError, NotImplementedError, AttributeError) as e:
        raise _Uncacheable from e


def _leaf(x: Any) -> Any:
    t = type(x)
    if t is _Tensor:
        return _tensor_leaf(x)
    if t in _SCALARS:
        if t is float:
            if math.isnan(x):
                raise _Uncacheable
            return (t, x, math.copysign(1.0, x))  # -0.0 apart from 0.0
        return (t, x)
    if t is tuple or t is list:
        return (t, tuple([_leaf(v) for v in x]))
    if t is dict:
        out = [t]
        for k, v in x.items():
            if type(k) is not str:
                raise _Uncacheable
            out.append(k)
            out.append(_leaf(v))
        return tuple(out)
    if is_namedtuple_class(t) and _plain_namedtuple(t):
        # torch's pytree flattens every namedtuple by position, its type the context.
        return (t, tuple([_leaf(v) for v in x]))
    if isinstance(x, _Tensor) and t not in SUPPORTED_NODES:
        # A tensor subclass: a leaf to the key, like a tensor; its type is kept.
        return (t, *_tensor_leaf(x))
    raise _Uncacheable


_PLAIN_NAMEDTUPLES: dict = {}


def _plain_namedtuple(t: type) -> bool:
    """The constructor torch's unflatten calls (``t(*values)``) is the one
    ``collections.namedtuple`` generates (typing.NamedTuple forbids overriding
    it), with no ``__init__`` and no metaclass: it only stores the values. A
    custom ``__new__`` or metaclass ``__call__`` could transform them (a clone)
    on the generic path's rebuild."""
    plain = _PLAIN_NAMEDTUPLES.get(t)
    if plain is None:
        new = t.__new__
        plain = (
            type(t) is type  # no metaclass __call__ around the constructor
            and t.__init__ is object.__init__
            and getattr(new, "__name__", None) == "__new__"
            and (getattr(new, "__doc__", None) or "").startswith(
                "Create new instance of "
            )
            # collections.namedtuple builds it with eval: no source file.
            and getattr(getattr(new, "__code__", None), "co_filename", None)
            == "<string>"
        )
        _PLAIN_NAMEDTUPLES[t] = plain
    return plain


def fingerprint(args: tuple, kwargs: dict) -> tuple:
    """The raw call's fingerprint; raises ``_Uncacheable`` for any other node."""
    for name in kwargs:
        # A str subclass name would bind under its own type on the generic path.
        if type(name) is not str:
            raise _Uncacheable
    fp = [tuple(kwargs)]
    for v in args:
        fp.append(_leaf(v))
    for v in kwargs.values():
        fp.append(_leaf(v))
    return tuple(fp)


class _Pos:
    __slots__ = ("i",)

    def __init__(self, i: int) -> None:
        self.i = i


class _Kw:
    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name


def _source(value: Any) -> tuple:
    if type(value) is _Pos:
        return (0, value.i)
    if type(value) is _Kw:
        return (1, value.name)
    # A default: only immutable scalars may be baked into a plan.
    if type(value) not in _SCALARS or (type(value) is float and math.isnan(value)):
        raise _Uncacheable
    return (2, value)


def _plan(signature, args: tuple, kwargs: dict):
    """How bind + apply_defaults places this call's arguments; ``None`` = as is."""
    bound = signature.bind(
        *[_Pos(i) for i in range(len(args))], **{n: _Kw(n) for n in kwargs}
    )
    bound.apply_defaults()
    pa = tuple(_source(v) for v in bound.args)
    pk = tuple((n, _source(v)) for n, v in bound.kwargs.items())
    if pa == tuple((0, i) for i in range(len(args))) and pk == tuple(
        (n, (1, n)) for n in kwargs
    ):
        return None
    return pa, pk


def _pick(source: tuple, args: tuple, kwargs: dict) -> Any:
    kind, where = source
    return args[where] if kind == 0 else kwargs[where] if kind == 1 else where


def _apply(plan, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    if plan is None:
        return args, kwargs
    pa, pk = plan
    return (
        tuple([_pick(s, args, kwargs) for s in pa]),
        {n: _pick(s, args, kwargs) for n, s in pk},
    )


def _same(a: Any, b: Any) -> bool:
    """``b`` is ``a`` leaf for leaf: the same tensors, equal typed scalars, the
    same container types, lengths and key order."""
    ta = type(a)
    if ta is not type(b):
        return False
    if isinstance(a, _Tensor):
        return a is b
    if ta is tuple or ta is list or is_namedtuple_class(ta):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if ta is dict:
        return list(a) == list(b) and all(_same(a[k], b[k]) for k in a)
    if ta is float:
        return (a == b and math.copysign(1.0, a) == math.copysign(1.0, b)) or a is b
    if ta in _SCALARS:
        return a == b or a is b
    return False


def _uses_artifacts(compiled_fn: Any) -> bool:
    """A direct_compile CompiledFunction whose call is ``_get_artifact`` +
    ``artifact((args, kwargs))`` (not overridden)."""
    cls = type(compiled_fn)
    # Found through the MRO, not imported: a CompiledFunction instance implies
    # its module, and this module stays importable without the TPU stack.
    for base in cls.__mro__:
        if (
            base.__name__ == "CompiledFunction"
            and base.__module__ == "sglang_tpu.compilation.direct_compile"
        ):
            return (
                cls.__call__ is base.__call__
                and cls._get_artifact is base._get_artifact
            )
    return False


class _State:
    """Learned entries of one compiled function for one cache snapshot."""

    __slots__ = ("artifacts", "cache", "n", "gen", "entries")

    def __init__(self, compiled_fn: Any, artifacts: bool) -> None:
        cache = compiled_fn.cache if artifacts else None
        # direct_compile's _ArtifactCache counts every mutation; a cache without
        # the count (replaced by a plain dict) keeps only the binding plans.
        gen = getattr(cache, "generation", None)
        self.artifacts = artifacts and gen is not None
        self.cache = cache if self.artifacts else None
        self.n = len(cache) if self.artifacts else 0
        self.gen = gen
        # fingerprint -> (plan, artifact or None, key or None), or None: not
        # learnable (the generic path clones a leaf, or a default is not a scalar)
        self.entries: dict = {}

    def stale(self, compiled_fn: Any) -> bool:
        if not self.artifacts:
            return False
        cache = compiled_fn.cache
        return (
            cache is not self.cache
            or cache.generation != self.gen
            or len(cache) != self.n
        )


def call(compiled_fn: Any, args: tuple, kwargs: dict) -> Any:
    """The serving call's result through a learned fingerprint, else ``MISS``."""
    state = getattr(compiled_fn, _ATTR, None)
    if state is None:
        return MISS
    if state.artifacts and (
        compiled_fn.cache is not state.cache
        or state.cache.generation != state.gen
        or len(state.cache) != state.n
    ):
        STATS["miss"] += 1
        return MISS
    try:
        entry = state.entries.get(fingerprint(args, kwargs))
    except Exception:  # _Uncacheable, an unhashable (symbolic) size, any other:
        entry = None  # the generic path decides (and raises if it would)
    if entry is None:
        STATS["miss"] += 1
        return MISS
    plan, artifact, _ = entry
    if plan is not None:
        args, kwargs = _apply(plan, args, kwargs)
    hits = STATS["hit"] = STATS["hit"] + 1
    if hits % _LOG_EVERY == 0:
        logger.info("[dsv41] site=compiled_op_fast_call used=True stats=%s", STATS)
    if artifact is None:
        return compiled_fn(*args, **kwargs)
    return artifact((args, kwargs))


def learn(compiled_fn: Any, signature, raw: tuple, canonical: tuple) -> None:
    """Record a generic call's binding (and artifact) under its fingerprint.
    Runs after the generic call succeeded: it never raises."""
    try:
        _learn(compiled_fn, signature, raw, canonical)
    except Exception:
        STATS["uncacheable"] += 1
        _log_once(compiled_fn, False, "error")
        logger.debug("[dsv41] compiled_op_fast_call learn failed", exc_info=True)


def _learn(compiled_fn: Any, signature, raw: tuple, canonical: tuple) -> None:
    args, kwargs = raw
    try:
        fp = fingerprint(args, kwargs)
        hash(fp)
    except (_Uncacheable, TypeError):
        STATS["uncacheable"] += 1
        _log_once(compiled_fn, False, "node")
        return
    with _lock:
        state = getattr(compiled_fn, _ATTR, None)
        if state is None or state.stale(compiled_fn):
            if state is not None:
                STATS["reset"] += 1
            state = _State(compiled_fn, _uses_artifacts(compiled_fn))
            setattr(compiled_fn, _ATTR, state)
        if fp in state.entries or len(state.entries) >= _MAX_ENTRIES:
            return
        why = None
        try:
            plan = _plan(signature, args, kwargs)
        except _Uncacheable:
            why = "default"  # a non-scalar default
        if why is None:
            fast_args, fast_kwargs = _apply(plan, args, kwargs)
            if not (
                _same(fast_args, canonical[0]) and _same(fast_kwargs, canonical[1])
            ):
                why = "clone"  # a tensor was cloned to canonical form
        if why is not None:
            # Negative entry (a miss in ``call``): later calls skip this check.
            state.entries[fp] = None
            STATS["uncacheable"] += 1
            _log_once(compiled_fn, False, why)
            return
        artifact = key = None
        if state.artifacts:
            key = compiled_fn.specialization_key(*canonical[0], **canonical[1])
            artifact = compiled_fn.cache.get(key)
            if artifact is None:
                return
        if state.stale(compiled_fn):
            return  # the cache moved while learning: the next call relearns
        state.entries[fp] = (plan, artifact, key)
        STATS["learned"] += 1
        _log_once(compiled_fn, True, "artifact" if state.artifacts else "bind")


def _log_once(compiled_fn: Any, used: bool, why: str) -> None:
    fn = getattr(compiled_fn, "fn", None)
    label = (
        getattr(compiled_fn, "_label_name", None)
        or getattr(fn, "__qualname__", None)
        or type(compiled_fn).__name__
    )
    if (label, used, why) in _logged:
        return
    _logged.add((label, used, why))
    logger.info(
        "[dsv41] site=compiled_op_fast_call used=%s why=%s op=%s", used, why, label
    )


def reset_stats() -> None:
    for k in STATS:
        STATS[k] = 0


def forget(compiled_fn: Any) -> None:
    """Drop a compiled function's learned entries (tests)."""
    with _lock:
        try:
            delattr(compiled_fn, _ATTR)
        except AttributeError:
            pass


class _FastCall:
    MISS = MISS
    call = staticmethod(call)
    learn = staticmethod(learn)


FAST_CALL = _FastCall()


def installed_fast_call() -> _FastCall:
    """REPLACE hook for ``compiled_op.compiled_op_fast_call``."""
    return FAST_CALL
