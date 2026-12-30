"""TPU P/D disaggregation helpers and backend constants."""

from __future__ import annotations

TPU_DISAGG_TRANSFER_BACKEND = "tpu-sync"
TPU_DISAGG_TRANSFER_BACKEND_ALIASES = frozenset({"tpu-sync", "raiden"})


def is_tpu_sync_transfer_backend(backend: str | None) -> bool:
    """True when ``backend`` is ``tpu-sync`` or its deprecated ``raiden`` alias."""
    return backend in TPU_DISAGG_TRANSFER_BACKEND_ALIASES


def _load_raiden_kv_classes():
    from sglang.srt.disaggregation.registry import KVClassType
    from sglang_tpu.disaggregation.raiden import (
        RaidenKVBootstrapServer,
        RaidenKVManager,
        RaidenKVReceiver,
        RaidenKVSender,
    )

    return {
        KVClassType.MANAGER: RaidenKVManager,
        KVClassType.SENDER: RaidenKVSender,
        KVClassType.RECEIVER: RaidenKVReceiver,
        KVClassType.BOOTSTRAP_SERVER: RaidenKVBootstrapServer,
    }


def register_tpu_transfer_backend() -> None:
    """Register the TPU transfer backend ('tpu-sync', alias 'raiden'). Idempotent."""
    from sglang.srt.disaggregation.registry import register_transfer_backend

    register_transfer_backend(
        TPU_DISAGG_TRANSFER_BACKEND,
        _load_raiden_kv_classes,
        aliases=("raiden",),
        add_cli_choice=True,
        dcp_supported=True,
    )
