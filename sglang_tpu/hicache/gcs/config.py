# SPDX-License-Identifier: Apache-2.0
"""Configuration for a shared GCS HiCache namespace."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GcsConfig:
    """Validated settings shared by argument resolution and backend construction."""

    # Shards have two-digit decimal names (00 through 99).
    DEFAULT_NUM_SHARDS = 16
    # All servers in a namespace must use the same GC window duration.
    DEFAULT_GC_INTERVAL_SEC = 900
    # <bucket>[/<segment>...]: no port, userinfo, query, fragment, space, control character,
    # empty segment or dot segment.
    _URI_REGEXP = re.compile(
        r"[a-z0-9][a-z0-9._-]*(?:/(?!\.{1,2}(?:/|$))[A-Za-z0-9._=+@-]+)*/?"
    )
    _KNOWN_KEYS = {
        "gcs_uri",
        "gcs_max_gb",
        "gcs_num_shards",
        "gcs_gc_interval_sec",
    }

    bucket: str
    prefix: str
    num_shards: int
    gc_interval_sec: int
    max_bytes: int

    @staticmethod
    def validate_server_mode(mode: str) -> None:
        # Prefill sends the full KV to decode, so decode never reads L3.
        if mode == "decode":
            raise ValueError("GCS L3 is not supported on a decode server.")

    @classmethod
    def validate_startup(cls, raw_config: str | None) -> None:
        """Validate inline settings and the native extension before weights load."""
        if raw_config and raw_config.startswith("@"):
            # Core reads config files later. The backend validates them at construction.
            return
        from .rust_extension import load_gcs_client_extension

        cls.from_extra_config(json.loads(raw_config or "{}"))
        load_gcs_client_extension()

    @classmethod
    def from_extra_config(cls, extra: dict[str, Any]) -> GcsConfig:
        """Parse GCS options and leave core HiCache options to the controller."""
        if not isinstance(extra, dict):
            raise ValueError("the storage backend extra config must be a JSON object")
        unknown = sorted(
            k for k in extra if k.startswith("gcs_") and k not in cls._KNOWN_KEYS
        )
        if unknown:
            raise ValueError(
                f"unknown GCS option(s) {unknown}; known: {sorted(cls._KNOWN_KEYS)}"
            )
        bucket, prefix = cls._parse_uri(extra.get("gcs_uri", ""))
        num_shards = extra.get("gcs_num_shards", cls.DEFAULT_NUM_SHARDS)
        if type(num_shards) is not int or not 1 <= num_shards <= 100:
            raise ValueError(
                f"gcs_num_shards must be an integer from 1 to 100, got {num_shards!r}"
            )
        interval = extra.get("gcs_gc_interval_sec", cls.DEFAULT_GC_INTERVAL_SEC)
        if type(interval) is not int or interval <= 0:
            raise ValueError(
                f"gcs_gc_interval_sec must be a positive integer, got {interval!r}"
            )
        max_gb = extra.get("gcs_max_gb")
        if type(max_gb) is not int or max_gb <= 0:
            raise ValueError(
                "gcs_max_gb is required and must be a positive integer "
                f"for the shared cache capacity in GiB, got {max_gb!r}"
            )
        return cls(
            bucket=bucket,
            prefix=prefix,
            num_shards=num_shards,
            gc_interval_sec=interval,
            max_bytes=max_gb * 2**30,
        )

    @classmethod
    def _parse_uri(cls, uri: str) -> tuple[str, str]:
        """Reject ambiguous paths before splitting the bucket and deployment prefix."""
        if isinstance(uri, str) and "{" in uri:
            raise ValueError(
                "gcs_uri takes no placeholders such as {tp_rank}: "
                "all ranks and servers share one prefix"
            )
        # Normalizing whitespace or control characters could alias another prefix.
        if (
            not isinstance(uri, str)
            or not uri.startswith("gs://")
            or not cls._URI_REGEXP.fullmatch(uri[5:])
        ):
            raise ValueError("The gcs backend requires a gs://<bucket>/<prefix> URI")
        bucket, _, prefix = uri[5:].partition("/")
        if not prefix:
            raise ValueError("gcs_uri needs a dedicated prefix: gs://<bucket>/<prefix>")
        return bucket, prefix.rstrip("/")
