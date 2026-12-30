# SPDX-License-Identifier: Apache-2.0
"""Shared TraceMe span-metadata helpers for TPU profiling."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

# Delimiters that would corrupt ``Name#k1=v1,k2=v2#`` TraceMe metadata parsing.
_METADATA_DELIMITER_RE = re.compile(r"[,#=\s]+")


def clean_req_id(req_id: Any) -> str:
    """Sanitize a value so it can be embedded safely in a TraceMe metadata block.

    Preserves SGLang ``rid`` strings (including parallel-sampling ``_0``, ``_1``
    suffixes) while replacing ``,``, ``#``, ``=``, and whitespace with ``_``.
    """
    text = str(req_id).strip()
    if not text:
        return ""
    return _METADATA_DELIMITER_RE.sub("_", text)


def append_span_metadata(
    span_name: str,
    metadata: Mapping[str, Any],
    *,
    sanitize: bool = True,
) -> str:
    """Append ``#k1=v1,k2=v2#`` TraceMe metadata to ``span_name``.

    If ``span_name`` already ends with a ``#...#`` metadata block, merges only
    keys not already present into that trailing block so chained hooks do not
    emit duplicate keys. Set ``sanitize=False`` when string values are already
    cleaned.
    """
    if not metadata:
        return span_name
    existing_keys: set[str] = set()
    has_trailing_block = span_name.endswith("#") and "#" in span_name[:-1]
    if has_trailing_block and not span_name.endswith("##"):
        block_start = span_name.rfind("#", 0, -1)
        for entry in span_name[block_start + 1 : -1].split(","):
            if "=" in entry:
                existing_keys.add(entry.split("=", 1)[0])
    pairs = [
        f"{k}={clean_req_id(v) if sanitize and isinstance(v, str) else v}"
        for k, v in metadata.items()
        if k not in existing_keys
    ]
    if not pairs:
        return span_name
    encoded = ",".join(pairs)
    if span_name.endswith("##"):
        return f"{span_name[:-1]}{encoded}#"
    if has_trailing_block:
        return f"{span_name[:-1]},{encoded}#"
    return f"{span_name}#{encoded}#"
