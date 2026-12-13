# SPDX-License-Identifier: Apache-2.0
"""Sliding-window attention backup policy for HiCache storage."""

from dataclasses import replace

from sglang.srt.environ import envs as shared_envs


class SWABackupPolicy:
    """Use the active backend's SWA backup default unless explicitly overridden."""

    @staticmethod
    def is_tail_only(backend) -> bool:
        flag = shared_envs.SGLANG_ENABLE_HICACHE_SWA_TAIL_ONLY_BACKUP
        if flag.is_set():
            return flag.get()
        from sglang.srt.mem_cache.hicache_storage import HiCacheStorageFailureInjector

        if isinstance(backend, HiCacheStorageFailureInjector):
            backend = backend._backend
        return getattr(backend, "swa_tail_only_by_default", False)

    @staticmethod
    def trim_transfers(transfers, tail_pages: int):
        """Keep keys and their host indices aligned for a restore at the node end."""
        trimmed = []
        for transfer in transfers:
            if len(transfer.keys) > tail_pages:
                indices_per_page = len(transfer.host_indices) // len(transfer.keys)
                transfer = replace(
                    transfer,
                    keys=transfer.keys[-tail_pages:],
                    host_indices=transfer.host_indices[
                        -tail_pages * indices_per_page :
                    ],
                )
            trimmed.append(transfer)
        return trimmed
