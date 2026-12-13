# SPDX-License-Identifier: Apache-2.0
"""Validate bucket access and share GCS clients within the process."""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from typing import Any, Dict

from .layout import GcsStorageLayout
from .rust_extension import load_gcs_client_extension

logger = logging.getLogger(__name__)

# Internal constants
# Each rank requests this many DirectPath slots and the same number of TLS channels.
_GRPC_CHANNELS_PER_POOL = 8
# Allow an hour for startup even with short GC intervals.
_PROBE_GC_WINDOW_SEC = 3600

_CLIENT_LOCK = threading.Lock()
# Only clients that passed the startup probe are shared.
_CLIENTS: Dict[str, Any] = {}


def get_gcs_client(bucket: str, *, probe_prefix: str) -> Any:
    """Reuse one validated native client per bucket in this process."""
    ext = load_gcs_client_extension()
    bucket = bucket.strip().removeprefix("gs://").strip("/")
    with _CLIENT_LOCK:
        client = _CLIENTS.get(bucket)
        if client is None:
            client = _GcsClientProbe(ext, bucket, probe_prefix).run()
            _CLIENTS[bucket] = client
            stats = client.stats()
            directpath_channels = stats.get("directpath_channels", 0)
            logger.info(
                "Initialized GCS client for gs://%s "
                "(directpath=%s, dp_channels=%s, control_channels=%s)",
                bucket,
                int(directpath_channels > 0),
                directpath_channels,
                stats.get("control_channels", 0),
            )
        return client


def delete_abandoned_probes(client, layout: GcsStorageLayout, now: float) -> None:
    """Each probe attempt has a fresh UUID, so an expired name cannot be reused."""
    cutoff_us = int((now - _PROBE_GC_WINDOW_SEC) * 1_000_000)
    expired = [
        name
        for name, _, created_us in client.list_objects(layout.probe_dir(layout.root))
        if 0 < created_us <= cutoff_us and layout.is_probe_path(name)
    ]
    if expired:
        count, error = client.batch_delete(expired)
        if count != len(expired):
            raise RuntimeError(
                f"Deleted {count} of {len(expired)} abandoned probes: {error}"
            )


class _GcsClientProbe:
    """Select a working write protocol and verify access before sharing a client."""

    _ATTEMPTS = 3
    _RETRY_SECS = 10
    _PROBE_SIZE_BYTES = 4096

    def __init__(self, extension, bucket: str, prefix: str):
        self._extension = extension
        self._bucket = bucket
        self._prefix = prefix
        self._clients = {}

    def run(self) -> Any:
        """Prefer create-only writes and try appendable writes if creation fails."""
        for attempt in range(self._ATTEMPTS):
            if attempt:
                time.sleep(self._RETRY_SECS * attempt)
            for appendable in (False, True):
                client = self._get_or_create_client(appendable)
                written, verified = self._probe(client)
                if verified:
                    return client
                if written:
                    # End this round after a successful write with failed verification.
                    break
        raise RuntimeError(
            f"GCS L3 could not write and read back a probe under gs://{self._bucket}/{self._prefix} "
            f"after {self._ATTEMPTS} attempts. Check permissions, quota and client logs."
        )

    def _get_or_create_client(self, appendable: bool) -> Any:
        if appendable not in self._clients:
            self._clients[appendable] = self._extension.GcsClient(
                self._bucket, _GRPC_CHANNELS_PER_POOL, appendable=appendable
            )
        return self._clients[appendable]

    def _probe(self, client) -> tuple[bool, bool]:
        """Verify metadata visibility and contents, then delete the temporary object."""
        key = GcsStorageLayout.probe_path(self._prefix, uuid.uuid4().hex)
        data = os.urandom(self._PROBE_SIZE_BYTES)
        try:
            written = client.put_bytes(key, data)
            if written and client.batch_exists([key]) != [True]:
                logger.warning(
                    "GCS metadata lookup failed to confirm the startup probe gs://%s/%s",
                    self._bucket,
                    key,
                )
                return True, False
            verified = written and client.get_bytes(key, len(data)) == data
        finally:
            deleted, error = client.batch_delete([key])
            if deleted != 1:
                raise RuntimeError(
                    f"GCS L3 could not delete its startup probe gs://{self._bucket}/{key}: {error}. "
                    "The identity needs object delete on the bucket."
                )
        return written, verified
