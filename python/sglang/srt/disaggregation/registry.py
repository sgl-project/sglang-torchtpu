# SPDX-License-Identifier: Apache-2.0
"""Extensible registry for disaggregated KV transfer backends."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from enum import Enum, EnumMeta
from typing import TYPE_CHECKING, Literal, Optional, Type, Union, overload

from sglang.srt.arg_groups.choices import (
    DISAGG_DCP_TRANSFER_BACKEND_CHOICES,
    DISAGG_TRANSFER_BACKEND_CHOICES,
    add_disagg_dcp_transfer_backend_choices,
    add_disagg_transfer_backend_choices,
)

if TYPE_CHECKING:
    from sglang.srt.disaggregation.base.conn import KVArgs
    from sglang.srt.disaggregation.common.conn import (
        CommonKVBootstrapServer,
        CommonKVManager,
        CommonKVReceiver,
        CommonKVSender,
    )


class KVClassType(Enum):
    KVARGS = "kvargs"
    MANAGER = "manager"
    SENDER = "sender"
    RECEIVER = "receiver"
    BOOTSTRAP_SERVER = "bootstrap_server"


TransferBackendLoader = Callable[[], Mapping[KVClassType, Type]]


class CustomTransferBackend:
    """Plugin-registered transfer backend token, duck-typing ``TransferBackend``."""

    __slots__ = ("value",)

    def __init__(self, value: str) -> None:
        self.value = value

    @property
    def name(self) -> str:
        return self.value.upper().replace("-", "_")

    def __repr__(self) -> str:
        return f"CustomTransferBackend({self.value!r})"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, CustomTransferBackend):
            return self.value == other.value
        return NotImplemented

    def __hash__(self) -> int:
        return hash((CustomTransferBackend, self.value))

    def __reduce__(self):
        return (_unpickle_custom_transfer_backend, (self.value,))


_CUSTOM_BACKENDS: dict[str, CustomTransferBackend] = {}
_CUSTOM_LOADERS: dict[str, TransferBackendLoader] = {}
_CUSTOM_ALIASES: dict[str, str] = {}
_CUSTOM_BACKEND_ALIASES: dict[str, tuple[str, ...]] = {}
# Tracks CLI/DCP choices added by each custom backend so unregister can clean up in tests.
_CUSTOM_CLI_CHOICES: dict[str, tuple[str, ...]] = {}
_CUSTOM_DCP_CHOICES: dict[str, tuple[str, ...]] = {}


def _unpickle_custom_transfer_backend(value: str) -> CustomTransferBackend:
    canonical = _CUSTOM_ALIASES.get(value, value)
    return _CUSTOM_BACKENDS.get(canonical) or CustomTransferBackend(canonical)


class _TransferBackendMeta(EnumMeta):
    # Use EnumMeta (not EnumType) for Python 3.10 compatibility.
    def __call__(cls, value, *args, **kwargs):
        if not args and not kwargs:
            if isinstance(value, CustomTransferBackend):
                canonical = _CUSTOM_ALIASES.get(value.value, value.value)
                custom = _CUSTOM_BACKENDS.get(canonical)
                if custom is not None:
                    return custom
            elif isinstance(value, str):
                canonical = _CUSTOM_ALIASES.get(value, value)
                custom = _CUSTOM_BACKENDS.get(canonical)
                if custom is not None:
                    return custom
        return super().__call__(value, *args, **kwargs)


class TransferBackend(Enum, metaclass=_TransferBackendMeta):
    MOONCAKE = "mooncake"
    MORI = "mori"
    NIXL = "nixl"
    ASCEND = "ascend"
    FAKE = "fake"


TransferBackendLike = Union[TransferBackend, CustomTransferBackend]
_BUILT_IN_VALUES = frozenset(m.value for m in TransferBackend)


def register_transfer_backend(
    name: str,
    loader: TransferBackendLoader,
    *,
    aliases: Sequence[str] = (),
    add_cli_choice: bool = True,
    dcp_supported: bool = False,
) -> CustomTransferBackend:
    """Register an out-of-tree KV transfer backend.

    ``loader`` is called lazily on ``get_kv_class(...)`` and must return a
    mapping from ``KVClassType`` to the backend's implementation classes.
    Re-registering the same ``name`` with the exact same ``loader`` and
    ``aliases`` is idempotent; conflicting registrations raise ``ValueError``.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("Transfer backend name must be a non-empty string")
    if name in _BUILT_IN_VALUES:
        raise ValueError(f"Transfer backend {name!r} is already built in")

    normalized_aliases = tuple(dict.fromkeys(aliases))
    for alias in normalized_aliases:
        if not isinstance(alias, str) or not alias:
            raise ValueError("Transfer backend alias must be a non-empty string")
        if alias == name:
            raise ValueError(
                f"Transfer backend alias {alias!r} must differ from canonical name"
            )
        if alias in _BUILT_IN_VALUES:
            raise ValueError(
                f"Transfer backend alias {alias!r} conflicts with a built-in backend"
            )

    existing_alias_target = _CUSTOM_ALIASES.get(name)
    if existing_alias_target is not None:
        raise ValueError(
            f"Transfer backend {name!r} is already registered as an alias of "
            f"{existing_alias_target!r}"
        )

    existing_backend = _CUSTOM_BACKENDS.get(name)
    if existing_backend is not None:
        if (
            _CUSTOM_LOADERS[name] is not loader
            or _CUSTOM_BACKEND_ALIASES[name] != normalized_aliases
        ):
            raise ValueError(
                f"Transfer backend {name!r} is already registered with a different "
                "loader or aliases"
            )
        _ensure_cli_choices(
            name,
            (name, *normalized_aliases),
            add_cli_choice=add_cli_choice,
            dcp_supported=dcp_supported,
        )
        return existing_backend

    for alias in normalized_aliases:
        if alias in _CUSTOM_BACKENDS:
            raise ValueError(
                f"Transfer backend alias {alias!r} conflicts with registered backend "
                f"{alias!r}"
            )
        target = _CUSTOM_ALIASES.get(alias)
        if target is not None and target != name:
            raise ValueError(
                f"Transfer backend alias {alias!r} is already registered for {target!r}"
            )

    token = CustomTransferBackend(name)
    _CUSTOM_BACKENDS[name] = token
    _CUSTOM_LOADERS[name] = loader
    _CUSTOM_BACKEND_ALIASES[name] = normalized_aliases
    for alias in normalized_aliases:
        _CUSTOM_ALIASES[alias] = name
    _ensure_cli_choices(
        name,
        (name, *normalized_aliases),
        add_cli_choice=add_cli_choice,
        dcp_supported=dcp_supported,
    )
    return token


def _ensure_cli_choices(
    name: str,
    names: tuple[str, ...],
    *,
    add_cli_choice: bool,
    dcp_supported: bool,
) -> None:
    if add_cli_choice:
        added = tuple(c for c in names if c not in DISAGG_TRANSFER_BACKEND_CHOICES)
        if added:
            add_disagg_transfer_backend_choices(added)
            _CUSTOM_CLI_CHOICES[name] = _CUSTOM_CLI_CHOICES.get(name, ()) + added
    if dcp_supported:
        added_dcp = tuple(
            c for c in names if c not in DISAGG_DCP_TRANSFER_BACKEND_CHOICES
        )
        if added_dcp:
            add_disagg_dcp_transfer_backend_choices(added_dcp)
            _CUSTOM_DCP_CHOICES[name] = _CUSTOM_DCP_CHOICES.get(name, ()) + added_dcp


def unregister_transfer_backend(name: str) -> None:
    """Remove a previously registered custom transfer backend (primarily for tests)."""
    _CUSTOM_BACKENDS.pop(name, None)
    _CUSTOM_LOADERS.pop(name, None)
    aliases = _CUSTOM_BACKEND_ALIASES.pop(name, ())
    for alias in aliases:
        if _CUSTOM_ALIASES.get(alias) == name:
            _CUSTOM_ALIASES.pop(alias, None)
    for choice in _CUSTOM_CLI_CHOICES.pop(name, ()):
        if choice in DISAGG_TRANSFER_BACKEND_CHOICES:
            DISAGG_TRANSFER_BACKEND_CHOICES.remove(choice)
    for choice in _CUSTOM_DCP_CHOICES.pop(name, ()):
        if choice in DISAGG_DCP_TRANSFER_BACKEND_CHOICES:
            DISAGG_DCP_TRANSFER_BACKEND_CHOICES.remove(choice)


@overload
def get_kv_class(
    transfer_backend: TransferBackendLike, class_type: Literal[KVClassType.KVARGS]
) -> Type[KVArgs]: ...
@overload
def get_kv_class(
    transfer_backend: TransferBackendLike, class_type: Literal[KVClassType.MANAGER]
) -> Type[CommonKVManager]: ...
@overload
def get_kv_class(
    transfer_backend: TransferBackendLike, class_type: Literal[KVClassType.SENDER]
) -> Type[CommonKVSender]: ...
@overload
def get_kv_class(
    transfer_backend: TransferBackendLike, class_type: Literal[KVClassType.RECEIVER]
) -> Type[CommonKVReceiver]: ...
@overload
def get_kv_class(
    transfer_backend: TransferBackendLike,
    class_type: Literal[KVClassType.BOOTSTRAP_SERVER],
) -> Type[CommonKVBootstrapServer]: ...


def get_kv_class(
    transfer_backend: TransferBackendLike, class_type: KVClassType
) -> Optional[Type]:
    from sglang.srt.disaggregation.base import KVArgs

    # Every backend shares the same KVArgs container.
    if class_type == KVClassType.KVARGS:
        return KVArgs

    if isinstance(transfer_backend, CustomTransferBackend):
        loader = _CUSTOM_LOADERS.get(transfer_backend.value)
        if loader is None:
            raise ValueError(f"Unsupported transfer backend: {transfer_backend}")
        return loader().get(class_type)

    if transfer_backend == TransferBackend.MOONCAKE:
        from sglang.srt.disaggregation.mooncake import (
            MooncakeKVBootstrapServer,
            MooncakeKVManager,
            MooncakeKVReceiver,
            MooncakeKVSender,
        )

        class_mapping = {
            KVClassType.MANAGER: MooncakeKVManager,
            KVClassType.SENDER: MooncakeKVSender,
            KVClassType.RECEIVER: MooncakeKVReceiver,
            KVClassType.BOOTSTRAP_SERVER: MooncakeKVBootstrapServer,
        }
    elif transfer_backend == TransferBackend.MORI:
        from sglang.srt.disaggregation.mori import (
            MoriKVBootstrapServer,
            MoriKVManager,
            MoriKVReceiver,
            MoriKVSender,
        )

        class_mapping = {
            KVClassType.MANAGER: MoriKVManager,
            KVClassType.SENDER: MoriKVSender,
            KVClassType.RECEIVER: MoriKVReceiver,
            KVClassType.BOOTSTRAP_SERVER: MoriKVBootstrapServer,
        }
    elif transfer_backend == TransferBackend.ASCEND:
        from sglang.srt.disaggregation.ascend import (
            AscendKVBootstrapServer,
            AscendKVManager,
            AscendKVReceiver,
            AscendKVSender,
        )

        class_mapping = {
            KVClassType.MANAGER: AscendKVManager,
            KVClassType.SENDER: AscendKVSender,
            KVClassType.RECEIVER: AscendKVReceiver,
            KVClassType.BOOTSTRAP_SERVER: AscendKVBootstrapServer,
        }
    elif transfer_backend == TransferBackend.NIXL:
        from sglang.srt.disaggregation.nixl import (
            NixlKVBootstrapServer,
            NixlKVManager,
            NixlKVReceiver,
            NixlKVSender,
        )

        class_mapping = {
            KVClassType.MANAGER: NixlKVManager,
            KVClassType.SENDER: NixlKVSender,
            KVClassType.RECEIVER: NixlKVReceiver,
            KVClassType.BOOTSTRAP_SERVER: NixlKVBootstrapServer,
        }
    elif transfer_backend == TransferBackend.FAKE:
        from sglang.srt.disaggregation.fake import (
            FakeKVManager,
            FakeKVReceiver,
            FakeKVSender,
        )

        # No bootstrap server: the fake backend never registers one.
        class_mapping = {
            KVClassType.MANAGER: FakeKVManager,
            KVClassType.SENDER: FakeKVSender,
            KVClassType.RECEIVER: FakeKVReceiver,
        }
    else:
        raise ValueError(f"Unsupported transfer backend: {transfer_backend}")

    return class_mapping.get(class_type)
