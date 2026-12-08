# SPDX-License-Identifier: Apache-2.0
"""Serve hot ``EnvField.get()`` reads from a validated memo after warmup.

``EnvField.get`` looks the variable up in ``os.environ`` and parses it on
every call (about 1-2 us). A busy DSV4.1 decode cycle makes 60 or more such
reads (slot-table prepare, Stage B, the spec-worker step, compiled-op
wrappers, direct_compile launches).

With ``SGLANG_TPU_DSV41_FREEZE_ENV_READS`` set (read once, when the TPU
patches are applied), the scheduler's post-warmup ``handle_freeze_gc`` gives
each frozen field an instance-level ``get``. The fields are every field of
the plugin registry (``TpuEnvs``) plus the core fields in
``_CORE_HOT_FIELDS``. The new ``get`` keeps a memo: an ``os.environ`` value
object (from ``os.environ._data``, the encoded mapping ``os.getenv`` reads),
the field's ``_set_to_none`` flag, and the value the class ``get`` gives for
exactly that value object and flag, derived from them alone. A read returns
the memo's value only while the stored value object and the flag are the same
objects, the field's class ``get`` is the unpatched one and ``os.environ`` (and
its mapping) were not replaced; otherwise it calls the class ``get`` and
refreshes the memo. Bytes objects are immutable, so an identical object means
identical text, even when CPython reuses it. Every Python-level write to
``os.environ`` (``EnvField.set`` / ``override`` / ``clear``,
``os.environ[...] =``, ``pop``, ``patch.dict(os.environ)``,
``monkeypatch.setenv``) stores another value object or removes the key, so the
next read re-parses: a read returns what ``EnvField.get`` would return at that
moment. Like ``os.getenv``, neither sees C-level ``setenv`` calls.

The class ``get`` is still used, with no memo, where its result can depend on
more than this one value: a parser other than the bool / int / float / str /
tuple ones (``EnvJSON`` may read a file), a field class with its own ``get``,
an unset field with a callable default, a malformed
value (the class ``get`` warns on every read), and values that are not
immutable scalars or tuples. Fields with a deprecated alias (they read a
second variable; none is hot) are not frozen.

Not supported while frozen (``unfreeze()`` first; nothing in serving does
any of these): copying or pickling a frozen field (its ``__dict__`` holds a
closure), mutating a field's ``default``, patching a parser or
``_resolve_default`` at class level after the freeze, and replacing
``os.environ``'s ``encodekey`` / ``decodevalue``. Patches of ``EnvField.get``
and replacing ``os.environ`` or its mapping are honoured.

Each memo is one tuple, replaced whole, so concurrent readers see either the
old or the new memo. Off, nothing is installed.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, Iterable, Optional, Tuple

from sglang.srt.environ import (
    EnvBool,
    EnvField,
    EnvFloat,
    EnvInt,
    EnvStr,
    EnvTuple,
    _DeprecatedEnvFallback,
)
from sglang.srt.environ import envs as _core_envs
from sglang_tpu._logging import get_logger
from sglang_tpu.envs import TpuEnvs
from sglang_tpu.envs import envs as tpu_envs

logger = get_logger(__name__)

# Core fields read on every busy step: compiled_op's wrapper reads both on each
# call (about 8 calls per busy spec step).
_CORE_HOT_FIELDS = (
    "SGLANG_ENABLE_TORCH_COMPILE",
    "SGLANG_OPT_COMPILED_OP_STRIDE_CACHE",
)

_IMMUTABLE = (bool, int, float, str, type(None))
# Parsers that depend on the value text alone (EnvJSON may read a file).
_PURE_PARSERS = frozenset(
    cls.parse for cls in (EnvBool, EnvInt, EnvFloat, EnvStr, EnvTuple)
)
# The unpatched class get; any other get (a subclass override, a test or census
# patch of EnvField.get) is called on every read. Captured at import: serving
# imports this module from apply_tpu_patches, before anything could patch
# EnvField; a test that imports it inside such a patch gets no memo hits.
_FIELD_GET = EnvField.get
_RESOLVE_DEFAULT = EnvField._resolve_default
# Matches no os.environ value: forces the class get on every read.
_NEVER = object()
_ATTR = "get"

_frozen: Dict[int, EnvField] = {}


def _immutable(value: Any) -> bool:
    if isinstance(value, tuple):
        return all(isinstance(item, _IMMUTABLE) for item in value)
    return isinstance(value, _IMMUTABLE)


def _derive(field: EnvField, environ: Any, raw: Optional[bytes], flag: bool):
    """What the class get returns for this stored value and flag, when that
    depends on nothing else; otherwise _NEVER. Mirrors EnvField.get."""
    cls = type(field)
    if (
        cls.get is not _FIELD_GET
        or cls._resolve_default is not _RESOLVE_DEFAULT
        or cls.parse not in _PURE_PARSERS
        or "parse" in field.__dict__
        or "_resolve_default" in field.__dict__
    ):
        return _NEVER
    if flag:
        # The class get asserts the variable reads "None".
        if raw is None or environ.decodevalue(raw) != "None":
            return _NEVER
        return None
    if raw is None:
        if callable(field.default):
            return _NEVER  # may depend on other variables
        value = field.default
    else:
        try:
            value = cls.parse(field, environ.decodevalue(raw))
        except ValueError:
            return _NEVER  # the class get warns on every read
    return value if _immutable(value) else _NEVER


def _fill(field: EnvField, environ: Any, key: bytes, data: dict):
    """(memo, value): this read's value from the class get, and a memo whose
    value is derived from the stored value object it holds. ``environ`` is the
    os.environ whose mapping is ``data`` (never re-read from the os module)."""
    raw = data.get(key)
    flag = field._set_to_none
    derived = _derive(field, environ, raw, flag)
    # Resolved per call, so a patched class get is used.
    value = type(field).get(field)
    if derived is _NEVER:
        return (_NEVER, flag, None), value
    return (raw, flag, derived), value


def _frozen_get(
    field: EnvField, environ: Any, data: dict, key: bytes, memo: Tuple
) -> Callable[[], Any]:
    cls = type(field)
    lookup = data.get

    def get() -> Any:
        nonlocal memo
        m = memo
        if (
            lookup(key) is m[0]
            and field._set_to_none is m[1]
            and cls.get is _FIELD_GET
            and os.environ is environ
            and environ._data is data
        ):
            return m[2]
        if os.environ is not environ or environ._data is not data:
            return cls.get(field)  # os.environ replaced: not memoized
        memo, value = _fill(field, environ, key, data)
        return value

    get._tpu_env_freeze = True
    return get


def frozen_fields() -> Iterable[EnvField]:
    """The fields freeze() covers: the plugin registry and the hot core fields."""
    for value in vars(TpuEnvs).values():
        if isinstance(value, EnvField):
            yield value
    for name in _CORE_HOT_FIELDS:
        yield getattr(_core_envs, name)


def _environ_data() -> Tuple[Any, Optional[dict]]:
    environ = os.environ
    data = getattr(environ, "_data", None)
    if not isinstance(environ, os._Environ) or not isinstance(data, dict):
        return environ, None
    return environ, data


def freeze(fields: Optional[Iterable[EnvField]] = None) -> Tuple[int, int]:
    """Install the memoized get on ``fields`` (default: frozen_fields()).

    Returns (fields frozen, fields whose current value is memoized). Fields
    with a deprecated alias keep the class get; a field that already has an
    instance-level get of another origin (a test patch) is left alone. Idempotent: a
    second call replaces the memos (re-reads every field).
    """
    environ, data = _environ_data()
    if data is None:
        return 0, 0
    fields = list(frozen_fields() if fields is None else fields)
    frozen = memoized = 0
    for field in fields:
        if isinstance(field, _DeprecatedEnvFallback):
            continue  # reads a second variable; never hot
        if _ATTR in field.__dict__ and not is_frozen(field):
            continue  # someone else's instance get (a test patch): keep it
        key = environ.encodekey(field.name)
        # Derived only (no class get): no warnings, asserts or file reads here.
        raw, flag = data.get(key), field._set_to_none
        derived = _derive(field, environ, raw, flag)
        memo = (_NEVER, flag, None) if derived is _NEVER else (raw, flag, derived)
        memoized += derived is not _NEVER
        field.__dict__[_ATTR] = _frozen_get(field, environ, data, key, memo)
        _frozen[id(field)] = field
        frozen += 1
    return frozen, memoized


def unfreeze() -> None:
    """Remove the memoized get from every frozen field (tests)."""
    for field in list(_frozen.values()):
        if is_frozen(field):
            field.__dict__.pop(_ATTR, None)
    _frozen.clear()


def is_frozen(field: EnvField) -> bool:
    return getattr(field.__dict__.get(_ATTR), "_tpu_env_freeze", False)


def install(scheduler_cls: Optional[type] = None) -> bool:
    """Freeze after the scheduler's post-warmup handle_freeze_gc, if enabled.

    The flag is read here, once. Off, nothing is wrapped.
    """
    if not tpu_envs.SGLANG_TPU_DSV41_FREEZE_ENV_READS.get():
        return False
    if scheduler_cls is None:
        from sglang.srt.managers.scheduler import Scheduler as scheduler_cls

    orig = scheduler_cls.handle_freeze_gc
    if getattr(orig, "_tpu_env_freeze", False):
        return True

    def handle_freeze_gc(self, *args, **kwargs):
        result = orig(self, *args, **kwargs)
        fields, memoized = freeze()
        logger.info(
            "[dsv41] site=env_freeze used=%s why=%s fields=%d memoized=%d",
            fields > 0,
            "post_warmup" if fields else "no_environ_data",
            fields,
            memoized,
        )
        return result

    handle_freeze_gc._tpu_env_freeze = True
    scheduler_cls.handle_freeze_gc = handle_freeze_gc
    return True
