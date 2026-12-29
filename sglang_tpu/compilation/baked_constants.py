"""Small static model tensors baked into direct_compile graphs as constants.

Every model tensor a direct_compile graph reads is a PJRT argument, and each
argument costs host time on every launch. ``direct_compile(bake_constants=...)``
instead builds the selected tensors into the graph as compile-time constants
(``tpu_torch_compile.make_constant_tensor`` of a host copy), so the executable
stops binding them.

A baked graph serves the values the tensors had when it was traced. So:

* the selection runs only on the live model tensors, after the weights loaded
  (``BakeConstants.ready``), never while they are released;
* the values key the graph: their digest (``constants_digest``) joins the
  binding digest shared compilation and the lowered-graph store compare;
* nothing may change a baked tensor afterwards. ``check_frozen`` (at warmup
  end) checks that each one still resolves to the same tensor, with the same
  version counter and the same bytes.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BakeConstants:
    """What ``direct_compile`` bakes, and when it may.

    ``select(names, tensor)`` returns the allow-list rule that bakes ``tensor``
    (registered under every name in ``names``), or None to keep it an input.
    ``ready()`` returns why the model tensors may not be baked yet, or None.
    ``flag`` names the switch in error messages.
    """

    select: Callable[[Sequence[str], torch.Tensor], str | None]
    flag: str
    ready: Callable[[], str | None] = field(default=lambda: None)


@dataclass(frozen=True, eq=False)
class BakedInput:
    """One model tensor a graph holds as a constant."""

    index: int
    """Its model-input position before pruning."""
    name: str
    """Its first registered name or ``model_extra_tensor_attrs`` path."""
    rule: str
    tensor: torch.Tensor
    """The live tensor it was copied from (identity checked at freeze)."""
    version: int | None
    host: torch.Tensor
    """The host copy the constant was built from."""
    sources: tuple
    """Every ``("module", model, name)`` and ``("attr", owner, name)`` it is
    reachable through, as direct_compile resolves them; each must still give
    ``tensor``. Sources name their root, so one tensor shared by two models
    (target and draft, or a model and its submodule) is checked in both."""
    value_digest: bytes = b""
    """sha256 of its host bytes, computed once with the host copy."""
    flag: str = "bake_constants"

    @property
    def nbytes(self) -> int:
        return self.host.numel() * self.host.element_size()


def _version(tensor: torch.Tensor) -> int | None:
    try:
        return tensor._version
    except RuntimeError:  # inference tensors have no version counter
        return None


# id(tensor) -> (weakref, version, host copy, value digest): one device-to-host
# copy and one hash per tensor, shared by every graph that bakes it.
_HOST_COPIES: dict[int, tuple[Any, int | None, torch.Tensor, bytes]] = {}
# id(tensor) -> BakedInput, for check_frozen.
_BAKED: dict[int, BakedInput] = {}


def _view(host: torch.Tensor) -> memoryview:
    """The raw bytes of a contiguous host tensor, without copying them."""
    if host.numel() == 0:
        return memoryview(b"")
    return memoryview(host.reshape(-1).view(torch.uint8).numpy())


def host_copy(tensor: torch.Tensor) -> tuple[torch.Tensor, bytes]:
    """A contiguous host copy of ``tensor`` (never ``tensor`` itself) and the
    sha256 of its bytes."""
    key = id(tensor)
    version = _version(tensor)
    cached = _HOST_COPIES.get(key)
    if cached is not None and cached[0]() is tensor and cached[1] == version:
        return cached[2], cached[3]
    host = tensor.detach().to("cpu", copy=True).contiguous()
    value = hashlib.sha256(_view(host)).digest()
    _HOST_COPIES[key] = (weakref.ref(tensor), version, host, value)
    return host, value


def _source_key(source: tuple) -> tuple:
    # Models and helper objects (e.g. SimpleNamespace, unhashable) key by identity.
    return (source[0], id(source[1]), source[2])


def bake(
    index: int,
    name: str,
    rule: str,
    tensor: torch.Tensor,
    sources: tuple,
    flag: str = "bake_constants",
) -> BakedInput:
    """Snapshot ``tensor`` for baking and register it for ``check_frozen``."""
    host, value = host_copy(tensor)
    baked = BakedInput(
        index=index,
        name=name,
        rule=rule,
        tensor=tensor,
        version=_version(tensor),
        host=host,
        sources=sources,
        value_digest=value,
        flag=flag,
    )
    known = _BAKED.get(id(tensor))
    if known is not None and known.tensor is tensor:
        # Another graph may reach it through other paths: check them all.
        seen = {_source_key(source) for source in known.sources}
        extra = tuple(s for s in sources if _source_key(s) not in seen)
        if extra:
            _BAKED[id(tensor)] = dataclasses.replace(
                known, sources=(*known.sources, *extra)
            )
    else:
        _BAKED[id(tensor)] = baked
    return baked


# Baked sets repeat across a function's specializations: memoize their digest.
_SET_DIGESTS: dict[tuple, str] = {}


def constants_digest(baked: Sequence[BakedInput]) -> str:
    """sha256 over (name, dtype, shape, sha256 of the raw bytes) of each baked
    tensor, in order. Byte hashes are computed once per tensor, set digests
    once per distinct set."""
    key = tuple(
        (item.name, item.host.dtype, tuple(item.host.shape), item.value_digest)
        for item in baked
    )
    known = _SET_DIGESTS.get(key)
    if known is None:
        known = _SET_DIGESTS[key] = _constants_digest(baked)
    return known


def _constants_digest(baked: Sequence[BakedInput]) -> str:
    digest = hashlib.sha256()
    for item in baked:
        host = item.host
        digest.update(item.name.encode() + b"\0" + str(host.dtype).encode() + b"\0")
        digest.update(repr(tuple(host.shape)).encode() + b"\0")
        digest.update(item.value_digest)
    return digest.hexdigest()


def _resolve(source: tuple) -> Any:
    if source[0] == "module":
        try:
            return source[1].get_parameter(source[2])
        except AttributeError:
            return source[1].get_buffer(source[2])
    return getattr(source[1], source[2])


def _label(source: tuple) -> str:
    if source[0] == "module":
        return source[2]
    return f"{type(source[1]).__name__}.{source[2]}"


def frozen_violations() -> list[str]:
    """Why each baked tensor no longer holds the value its graphs embed."""
    problems = []
    for item in _BAKED.values():
        rebound = False
        for source in item.sources:
            try:
                live = _resolve(source)
            except AttributeError as error:
                problems.append(f"{_label(source)}: no longer resolvable ({error})")
                rebound = True
                continue
            if live is not item.tensor:
                problems.append(f"{_label(source)}: rebound to another tensor")
                rebound = True
        if rebound:
            continue
        if _version(item.tensor) != item.version:
            problems.append(
                f"{item.name}: written in place (version {item.version} -> "
                f"{_version(item.tensor)})"
            )
        elif _view(item.tensor.detach().to("cpu", copy=True).contiguous()) != _view(
            item.host
        ):
            problems.append(f"{item.name}: value changed")
    return problems


def check_frozen(flag: str | None = None) -> int:
    """Raise if any baked tensor changed since its graphs were traced; return
    how many were checked. Called once warmup finished compiling."""
    problems = frozen_violations()
    flag = flag or ", ".join(sorted({item.flag for item in _BAKED.values()}))
    if problems:
        raise RuntimeError(
            f"{flag}: {len(problems)} of {len(_BAKED)} baked model tensors changed "
            "after their graphs were compiled, so the executables would serve stale "
            f"values: {problems[:8]}. Restart without {flag}."
        )
    if _BAKED:
        logger.info(
            "[direct_compile] baked constants unchanged at freeze: %d tensors",
            len(_BAKED),
        )
    return len(_BAKED)


def reset() -> None:
    """Forget every snapshot (tests)."""
    _HOST_COPIES.clear()
    _BAKED.clear()
    _SET_DIGESTS.clear()
