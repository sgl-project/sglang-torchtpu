"""Types shared between core profiling and a platform's vendor profilers."""

from __future__ import annotations

from typing import Any

import msgspec


class VendorProfileContext(msgspec.Struct, frozen=True, kw_only=True):
    """One rank's capture, as handed to ``SRTPlatform.get_vendor_profiler``.

    ``output_dir`` is unique to the rank and the capture. ``activities`` is the
    whole request, so a vendor profiler that can also record the host does so
    only when ``"CPU"`` is named.
    """

    output_dir: str
    cpu_group: Any
    tp_rank: int
    first_rank_in_node: bool
    activities: tuple[str, ...] = ()
