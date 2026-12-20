"""Types shared between core profiling and a platform's vendor profilers."""

from __future__ import annotations

from typing import Any

import msgspec


class VendorProfileContext(msgspec.Struct, frozen=True, kw_only=True):
    """One rank's capture, as handed to ``SRTPlatform.get_vendor_profiler``.

    Matches the four-field ``VendorProfileContext`` in sgl-project/sglang#55916
    (``output_dir``, ``cpu_group``, ``tp_rank``, ``first_rank_in_node``) where
    ``output_dir`` is the shared capture root, plus two explicit fork extensions
    carried until upstream adopts them:

    - ``capture_stem``: rank- and stage-specific stem (for example
      ``profile-<id>-<stage>-TP-<r>``) so host-named vendor traces do not
      overwrite each other across ranks on one host or across stages.
    - ``activities``: the full requested activity tuple, or ``None`` if not
      forwarded by the caller, so a vendor profiler that can also capture host
      CPU activity enables the host plane only when ``"CPU"`` is requested.
    """

    output_dir: str
    cpu_group: Any
    tp_rank: int
    first_rank_in_node: bool
    capture_stem: str = ""
    activities: tuple[str, ...] | None = None
