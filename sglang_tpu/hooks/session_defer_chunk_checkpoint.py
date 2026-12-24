# SPDX-License-Identifier: Apache-2.0
"""Allow mid-prefill SWA chunk-checkpoint deferral for session-radix requests.

Why: ``UnifiedRadixCache.defer_chunk_checkpoint`` bails out whenever
     ``req.session_id is not None`` so it does not touch ``StreamingSession``
     slots. Under ``--enable-session-radix-cache`` with a header such as
     ``--session-id-header X-Correlation-ID``, ordinary tree-cached requests
     set ``req.session_id`` while ``req.session`` is ``None`` and only register
     their session ref on the final finished insert. Refusing deferral forces
     every mid-prefill chunk to publish an intermediate SWA window into the
     radix tree and host SWA pool (64 windows for a 512k prompt at 8k chunks),
     evicting cold sessions' SWA windows before DRAM offload can push them.
How: AROUND hook on ``UnifiedRadixCache.defer_chunk_checkpoint``. Delegates to
     upstream first; when upstream returns ``False`` solely because
     ``req.session_id is not None`` on an ``enable_session_radix_cache`` tree
     for a non-streaming request (``req.session is None`` and
     ``session.checkpoints_into_tree(req)`` is ``True``), calls
     ``advance_unpublished_req(req)`` and returns ``True``.
Upstream PR or issue: none yet (pending core seam fixing ``defer_chunk_checkpoint``
     to check ``self.session.borrowed_slot(req) is not None`` instead of
     ``req.session_id is not None``).
Remove when: upstream ``UnifiedRadixCache.defer_chunk_checkpoint`` gates on
     ``StreamingSession`` ownership rather than ``req.session_id is not None``.
"""

from __future__ import annotations


def defer_session_radix_chunk_checkpoint(upstream, cache, req) -> bool:
    if upstream(cache, req):
        return True
    if (
        getattr(cache, "disable", True)
        or not cache.supports_swa()
        or cache.supports_mamba()
        or not getattr(cache, "enable_session_radix_cache", False)
        or getattr(req, "session_id", None) is None
        or getattr(req, "session", None) is not None
        or req.finished()
    ):
        return False
    session = getattr(cache, "session", None)
    if session is not None and not session.checkpoints_into_tree(req):
        return False
    cache.advance_unpublished_req(req)
    return True


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType

    return [
        (
            "sglang.srt.mem_cache.unified_radix_cache."
            "UnifiedRadixCache.defer_chunk_checkpoint",
            defer_session_radix_chunk_checkpoint,
            HookType.AROUND,
        ),
    ]
