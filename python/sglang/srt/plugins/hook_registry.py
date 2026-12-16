"""
Hook registry for SGLang plugins.

Provides before/after/around/replace hooks that can be applied to any
function, method, or class in the sglang codebase. Hooks are registered
during plugin loading and applied before the engine starts.

Usage:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    def my_timer(original_fn, *args, **kwargs):
        start = time.perf_counter()
        result = original_fn(*args, **kwargs)
        print(f"Elapsed: {time.perf_counter() - start:.3f}s")
        return result

    HookRegistry.register(
        "sglang.srt.managers.scheduler.Scheduler.schedule",
        my_timer,
        HookType.AROUND,
    )
"""

from __future__ import annotations

import contextvars
import functools
import logging
import pkgutil
import sys
import types
from collections import defaultdict
from collections.abc import Callable
from enum import Enum
from typing import NamedTuple

from sglang.srt.plugins.oot_classes import OotReplaceable, register_oot_replacement

logger = logging.getLogger(__name__)


class HookSource(NamedTuple):
    """Identifies which plugin registered a hook."""

    plugin_name: str  # entry_point name, e.g. "xpu_hooks"
    dist_name: str | None  # distribution name, e.g. "sglang_xpu_platform"


# Set by load_plugins() around each plugin's func() call, read by register().
_current_plugin_source: contextvars.ContextVar[HookSource | None] = (
    contextvars.ContextVar("_current_plugin_source", default=None)
)


def _format_source(source: HookSource | None) -> str:
    """Format source info for log messages."""
    if source is None:
        return "unknown"
    if source.dist_name:
        return f"plugin={source.plugin_name}, dist={source.dist_name}"
    return f"plugin={source.plugin_name}"


class HookType(Enum):
    """Types of hooks that can be applied to functions or classes."""

    BEFORE = "before"  # Execute before original; can modify args
    AFTER = "after"  # Execute after original; can modify return value
    AROUND = "around"  # Wrap original; full control over execution
    # Replace the original function or class entirely. On a class that mixes in
    # OotReplaceable, only construction is replaced; see HookRegistry.register.
    REPLACE = "replace"


class HookRegistry:
    """
    Global registry for function/method/class hooks.

    Thread safety: All registration should happen during load_plugins()
    phase (single-threaded). apply_hooks() should be called once before the
    engine starts serving requests.
    """

    _hooks: dict[str, list[tuple[HookType, Callable, HookSource | None]]] = defaultdict(
        list
    )
    _patched: set[str] = set()
    # Class REPLACE targets applied as OotReplaceable substitutions.
    _substituted: set[str] = set()

    @classmethod
    def register(
        cls,
        target: str,
        hook: Callable,
        hook_type: HookType = HookType.AFTER,
        *,
        source: HookSource | None = None,
    ):
        """
        Register a hook on a target function, method, or class.

        Args:
            target: Fully-qualified dotted path to the target.
                    e.g. "sglang.srt.managers.scheduler.Scheduler.schedule"
                    or   "sglang.srt.managers.scheduler.Scheduler" (class)
            hook: The hook callable (function or class). Signature depends on hook_type:
                - BEFORE:  fn(*args, **kwargs) -> (args, kwargs) or None
                - AFTER:   fn(result, *args, **kwargs) -> new_result or None
                - AROUND:  fn(original_fn, *args, **kwargs) -> result
                - REPLACE: fn(*args, **kwargs) -> result   (function replacement)
                           MyClass                         (class replacement)
            hook_type: Type of hook (default: AFTER).
            source: Optional source info. If None, auto-read from context var
                set by ``load_plugins()``.

        A class REPLACE on a class that mixes in ``OotReplaceable`` replaces
        construction only: wherever code builds exactly that class it gets
        ``MyClass`` instead, and the name, ``isinstance`` checks and subclasses
        defined elsewhere keep meaning the original class (see
        ``sglang.srt.plugins.oot_classes``). It must be the only kind of hook on
        that target, and a failure to apply it raises instead of being logged.

        Raises:
            TypeError: If a class is passed with a hook_type other than REPLACE.
        """
        if isinstance(hook, type) and hook_type != HookType.REPLACE:
            raise TypeError(
                f"Class {hook.__name__} can only be used with HookType.REPLACE, "
                f"got HookType.{hook_type.name}. "
                f"Use a function for BEFORE/AFTER/AROUND hooks."
            )
        resolved_source = source or _current_plugin_source.get()
        # Warn on duplicate REPLACE for the same target
        if hook_type == HookType.REPLACE and not _is_oot_replacement(hook):
            existing_replace = [
                (h, src) for ht, h, src in cls._hooks[target] if ht == HookType.REPLACE
            ]
            if existing_replace:
                prev, prev_src = existing_replace[-1]
                prev_name = getattr(prev, "__qualname__", None) or repr(prev)
                new_name = getattr(hook, "__qualname__", None) or repr(hook)
                logger.warning(
                    "Multiple REPLACE hooks on '%s': previous (%s [%s]) will be "
                    "overridden by (%s [%s]). The last registered REPLACE takes effect.",
                    target,
                    prev_name,
                    _format_source(prev_src),
                    new_name,
                    _format_source(resolved_source),
                )
        cls._hooks[target].append((hook_type, hook, resolved_source))
        logger.debug(
            "Registered %s hook on %s [%s]",
            hook_type.value,
            target,
            _format_source(resolved_source),
        )

    @classmethod
    def apply_hooks(cls):
        """
        Apply all registered hooks to their target functions/classes.

        This performs the actual monkey-patching. Should be called once after
        all plugins have been loaded and before the engine starts.

        Targets with class REPLACE hooks are applied first, so that
        subsequent method-level hooks (AROUND, BEFORE, AFTER) on child
        attributes resolve against the *replaced* class rather than the
        original.

        A class REPLACE on an ``OotReplaceable`` class registers an OOT
        substitution instead of patching. Its errors propagate: a substitution
        that silently failed would run the core implementation on a platform
        that cannot.
        """
        index = _PatchPropagationIndex()
        sorted_items = sorted(cls._hooks.items(), key=cls._target_sort_key)
        for target, hooks in sorted_items:
            if target in cls._patched or target in cls._substituted:
                continue
            if any(_is_oot_replacement(h) for _, h, _ in hooks):
                cls._apply_oot_replacement(target, hooks)
                cls._substituted.add(target)
                continue
            try:
                cls._apply_target(target, hooks, propagation_index=index)
                cls._patched.add(target)
            except Exception:
                logger.exception("Failed to apply hooks to %s", target)

    @staticmethod
    def _apply_oot_replacement(target: str, hooks: list):
        """Register each class REPLACE on ``target`` as an OOT substitution."""
        not_class_replace = [
            ht.value
            for ht, h, _ in hooks
            if ht != HookType.REPLACE or not isinstance(h, type)
        ]
        if not_class_replace:
            raise TypeError(
                f"'{target}' has a class REPLACE onto an OotReplaceable class, "
                f"which must be its only kind of hook (also got "
                f"{', '.join(not_class_replace)}). Hook '{target}.<method>' instead."
            )
        base = pkgutil.resolve_name(target)
        for _, replacement, _ in hooks:
            # Raises unless base mixes in OotReplaceable and replacement is a
            # proper subclass; the same pair again is a no-op.
            register_oot_replacement(base, replacement)
        sources = sorted({_format_source(src) for _, _, src in hooks})
        logger.info(
            "Substituted %s for %s at construction (from: %s)",
            hooks[0][1].__qualname__,
            target,
            ", ".join(sources),
        )

    @staticmethod
    def _target_sort_key(item):
        """Sort key: class REPLACE targets (tier 0) before all others (tier 1).

        This ensures that when a class is replaced, subsequent method-level
        hooks on ``ClassName.method`` resolve against the replacement class.
        """
        _target, hooks = item
        has_class_replace = any(
            isinstance(h, type) and ht == HookType.REPLACE for ht, h, _ in hooks
        )
        return (0 if has_class_replace else 1, _target)

    @classmethod
    def _apply_target(
        cls,
        target: str,
        hooks: list,
        propagation_index: _PatchPropagationIndex | None = None,
    ):
        """Resolve target, build wrapper chain, and replace the original."""
        parts = target.rsplit(".", 1)
        if len(parts) != 2:
            raise ValueError(
                f"Invalid target path (need at least module.attr): {target}"
            )

        obj_path, attr_name = parts
        obj = pkgutil.resolve_name(obj_path)

        # Check if the original is a classmethod or staticmethod by
        # inspecting __dict__ before getattr() triggers the descriptor
        # protocol (which would lose the wrapper type for classmethod).
        original = getattr(obj, attr_name)
        is_classmethod = False
        is_staticmethod = False
        if isinstance(obj, type):
            raw_attr = obj.__dict__.get(attr_name)
            if isinstance(raw_attr, classmethod):
                is_classmethod = True
                original = raw_attr.__func__
            elif isinstance(raw_attr, staticmethod):
                is_staticmethod = True
                original = raw_attr.__func__

        # Cross-target conflict detection: if the parent object is a class
        # that was already class-REPLACE'd, and the replacement class defines
        # its own version of this method, a method REPLACE here will silently
        # override the replacement class's implementation.
        if isinstance(obj, type) and obj_path in cls._patched:
            has_method_replace = any(ht == HookType.REPLACE for ht, _, _ in hooks)
            if has_method_replace and attr_name in obj.__dict__:
                replace_sources = [
                    _format_source(src)
                    for ht, _, src in hooks
                    if ht == HookType.REPLACE
                ]
                logger.warning(
                    "Method REPLACE on '%s' will override the class REPLACE's "
                    "own implementation of '%s'. If this is unintended, remove "
                    "the method REPLACE and modify the replacement class "
                    "directly, or use AROUND to wrap it. (from: %s)",
                    target,
                    attr_name,
                    ", ".join(replace_sources),
                )

        # Guard: if the target is a class, only REPLACE is safe. Wrapping a
        # class in a function would break isinstance/issubclass/inheritance.
        if isinstance(original, type):
            bad = [ht for ht, _, _ in hooks if ht != HookType.REPLACE]
            if bad:
                raise TypeError(
                    f"Target '{target}' is a class. Only HookType.REPLACE is "
                    f"allowed for class targets (got {bad[0].value}). "
                    f"To hook a method, use '{target}.<method_name>' instead."
                )

        # Warn about risky hook combinations
        hook_types = [ht for ht, _, _ in hooks]
        around_count = hook_types.count(HookType.AROUND)
        has_replace = HookType.REPLACE in hook_types
        has_others = any(ht != HookType.REPLACE for ht in hook_types)

        if around_count > 1:
            around_sources = [
                _format_source(src) for ht, _, src in hooks if ht == HookType.AROUND
            ]
            logger.warning(
                "Multiple AROUND hooks on '%s' (%d hooks, from: %s). If any AROUND hook "
                "skips calling original_fn, inner hooks will be bypassed.",
                target,
                around_count,
                ", ".join(around_sources),
            )
        if has_replace and has_others:
            logger.info(
                "Target '%s' has both REPLACE and %s hooks. "
                "REPLACE will be applied first, then wrapped by other hooks.",
                target,
                ", ".join(
                    sorted({ht.value for ht in hook_types if ht != HookType.REPLACE})
                ),
            )

        # Build the wrapper chain.
        # Sort: REPLACE hooks first (stable sort preserves registration order
        # within the same type). This ensures AROUND/BEFORE/AFTER always wrap
        # the replaced function, regardless of registration order.
        sorted_hooks = sorted(hooks, key=lambda h: 0 if h[0] == HookType.REPLACE else 1)
        wrapped = original
        for hook_type, hook, _src in sorted_hooks:
            if isinstance(hook, type) and hook_type == HookType.REPLACE:
                # Class replacement: direct substitution to preserve type identity.
                # This keeps isinstance(), issubclass(), and inheritance working.
                wrapped = hook
            else:
                wrapped = _wrap_fn(wrapped, hook, hook_type)

        # Restore classmethod/staticmethod decorator if the original had one.
        raw_wrapped = wrapped
        if is_classmethod:
            wrapped = classmethod(raw_wrapped)
            logger.debug("Preserved @classmethod decorator for %s", target)
        elif is_staticmethod:
            wrapped = staticmethod(raw_wrapped)
            logger.debug("Preserved @staticmethod decorator for %s", target)

        setattr(obj, attr_name, wrapped)

        # Propagate the patch to all other modules that imported the original
        # via ``from source_module import name``.  Python's ``from X import Y``
        # copies the reference at import time; patching X alone leaves
        # importers with a stale binding.
        if raw_wrapped is not original:
            extra = _propagate_patch(
                original, raw_wrapped, obj, index=propagation_index
            )
            if extra:
                logger.debug(
                    "Propagated patch for %s to %d additional binding(s)",
                    target,
                    extra,
                )

        sources = sorted({_format_source(src) for _, _, src in hooks})
        logger.info(
            "Applied %d hook(s) to %s (from: %s)",
            len(hooks),
            target,
            ", ".join(sources),
        )

    @classmethod
    def reset(cls):
        """Reset all hooks and patches. Primarily for testing."""
        cls._hooks.clear()
        cls._patched.clear()
        cls._substituted.clear()


def _is_oot_replacement(hook: object) -> bool:
    """Whether ``hook`` is a class REPLACE that goes through OotReplaceable."""
    return isinstance(hook, type) and issubclass(hook, OotReplaceable)


def _is_type_from_pytype(obj_type: type) -> bool:
    return obj_type is type or issubclass(obj_type, type)


def _is_patchable_value_type(obj_type: type) -> bool:
    """True for functions, callables, and classes without invoking descriptors."""
    return (
        obj_type is types.FunctionType
        or _is_type_from_pytype(obj_type)
        or hasattr(obj_type, "__call__")
    )


class _PatchPropagationIndex:
    """Incremental reverse index of module and class bindings in ``sys.modules``.

    Indexing once per ``apply_hooks()`` run (updating only newly imported modules
    between targets) avoids rescanning thousands of third-party modules/classes
    on every hook while catching class-body ``staticmethod``/``classmethod``
    aliases such as ``Scheduler.resolve_forward_inputs``.
    """

    def __init__(self) -> None:
        self._seen_mods: set[int] = set()
        self._seen_classes: set[int] = set()
        self._refs: dict[int, list[tuple[object, str, type | None]]] = {}

    def _sync_sys_modules(self) -> None:
        for mod in list(sys.modules.values()):
            if mod is None or not isinstance(mod, types.ModuleType):
                continue
            mod_id = id(mod)
            if mod_id in self._seen_mods:
                continue
            self._seen_mods.add(mod_id)
            try:
                mod_items = list(vars(mod).items())
            except TypeError:
                continue
            for attr_name, attr_value in mod_items:
                val_type = type(attr_value)
                if _is_type_from_pytype(val_type):
                    self._refs.setdefault(id(attr_value), []).append(
                        (mod, attr_name, None)
                    )
                    self._index_class(attr_value)
                elif _is_patchable_value_type(val_type):
                    self._refs.setdefault(id(attr_value), []).append(
                        (mod, attr_name, None)
                    )

    def _index_class(self, cls: type) -> None:
        cls_id = id(cls)
        if cls_id in self._seen_classes:
            return
        self._seen_classes.add(cls_id)
        try:
            cls_items = list(cls.__dict__.items())
        except (AttributeError, TypeError):
            return
        for attr_name, raw_val in cls_items:
            raw_type = type(raw_val)
            if raw_type is staticmethod or raw_type is classmethod:
                self._refs.setdefault(id(raw_val.__func__), []).append(
                    (cls, attr_name, raw_type)
                )
            elif _is_patchable_value_type(raw_type):
                self._refs.setdefault(id(raw_val), []).append((cls, attr_name, None))

    def propagate(self, original: object, wrapped: object, source_obj: object) -> int:
        self._sync_sys_modules()
        patched_count = 0
        orig_id = id(original)
        wrapped_id = id(wrapped)

        remaining = []
        for container, attr_name, wrapper_type in self._refs.pop(orig_id, ()):
            if container is source_obj:
                remaining.append((container, attr_name, wrapper_type))
                continue
            try:
                is_cls = _is_type_from_pytype(type(container))
                raw_val = (
                    container.__dict__.get(attr_name)
                    if is_cls
                    else getattr(container, attr_name, None)
                )
                matches = (
                    raw_val is original
                    if wrapper_type is None
                    else type(raw_val) is wrapper_type and raw_val.__func__ is original
                )
                if not matches:
                    continue
                new_val = wrapped if wrapper_type is None else wrapper_type(wrapped)
                setattr(container, attr_name, new_val)
                patched_count += 1
                self._refs.setdefault(wrapped_id, []).append(
                    (container, attr_name, wrapper_type)
                )
            except (AttributeError, TypeError):
                pass
        if remaining:
            self._refs[orig_id] = remaining

        return patched_count


def _propagate_patch(
    original: object,
    wrapped: object,
    source_obj: object,
    *,
    index: _PatchPropagationIndex | None = None,
) -> int:
    """Propagate a monkey-patch to modules and classes holding stale bindings.

    After ``setattr(source_obj, name, wrapped)`` updates the defining module
    or class, other modules that did ``from source_module import name`` — and
    classes in those modules that bound it directly or via ``staticmethod`` /
    ``classmethod`` — still hold a direct reference to *original*.  Walk
    ``sys.modules`` and replace every stale binding with *wrapped*.

    Returns the number of additional bindings that were patched.
    """
    if index is None:
        index = _PatchPropagationIndex()
    return index.propagate(original, wrapped, source_obj)


def _wrap_fn(original_fn: Callable, hook: Callable, hook_type: HookType) -> Callable:
    """Create a wrapper function based on the hook type."""
    if hook_type == HookType.REPLACE:

        @functools.wraps(original_fn)
        def wrapper(*args, **kwargs):
            return hook(*args, **kwargs)

        wrapper.__wrapped__ = original_fn
        return wrapper

    elif hook_type == HookType.BEFORE:

        @functools.wraps(original_fn)
        def wrapper(*args, **kwargs):
            result = hook(*args, **kwargs)
            if result is not None:
                args, kwargs = result
            return original_fn(*args, **kwargs)

        wrapper.__wrapped__ = original_fn
        return wrapper

    elif hook_type == HookType.AFTER:

        @functools.wraps(original_fn)
        def wrapper(*args, **kwargs):
            result = original_fn(*args, **kwargs)
            modified = hook(result, *args, **kwargs)
            return modified if modified is not None else result

        wrapper.__wrapped__ = original_fn
        return wrapper

    elif hook_type == HookType.AROUND:

        @functools.wraps(original_fn)
        def wrapper(*args, **kwargs):
            return hook(original_fn, *args, **kwargs)

        wrapper.__wrapped__ = original_fn
        return wrapper

    else:
        raise ValueError(f"Unknown hook type: {hook_type}")


def plugin_hook(
    target: str,
    type: HookType = HookType.AFTER,
) -> Callable:
    """Decorator that registers a function or class as a hook on *target*.

    Usage::

        # Function hook (AROUND)
        @plugin_hook("sglang.srt.managers.scheduler.Scheduler.schedule",
                      type=HookType.AROUND)
        def my_timer(original_fn, *args, **kwargs):
            start = time.perf_counter()
            result = original_fn(*args, **kwargs)
            print(f"Elapsed: {time.perf_counter() - start:.3f}s")
            return result

        # Class replacement (REPLACE)
        @plugin_hook("sglang.srt.managers.scheduler.Scheduler",
                      type=HookType.REPLACE)
        class MyScheduler(Scheduler):
            ...

    The decorated function/class is returned unchanged so it can still be
    used directly if needed.
    """

    def decorator(hook: Callable) -> Callable:
        HookRegistry.register(target, hook, type)
        return hook

    return decorator
