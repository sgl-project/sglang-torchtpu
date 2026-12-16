"""TPU P/D disaggregation helpers and backend constants."""

from __future__ import annotations

TPU_DISAGG_TRANSFER_BACKEND = "tpu-sync"
TPU_DISAGG_TRANSFER_BACKEND_ALIASES = frozenset({"tpu-sync", "raiden"})


def is_tpu_sync_transfer_backend(backend: str | None) -> bool:
    """True when ``backend`` is ``tpu-sync`` or its deprecated ``raiden`` alias."""
    return backend in TPU_DISAGG_TRANSFER_BACKEND_ALIASES
