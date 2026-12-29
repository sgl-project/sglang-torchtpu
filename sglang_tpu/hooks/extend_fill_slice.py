# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_PREPARE_EXTEND_FILL_SLICE: slice prepare_for_extend's input ids
straight out of the fill.

Why: ScheduleBatch.prepare_for_extend builds each request's input ids as
     ``get_fill_ids()[prefix_len:]``. get_fill_ids copies the whole fill up to
     extend_end (~77k tokens for a continuing chunk at c128) and the slice then
     copies the tail again, all in scheduler-thread Python on every extend.
How: AROUND sglang.srt.managers.schedule_batch.extend_fill_ids (the core seam
     prepare_for_extend calls through a module-global lookup), registered only
     with the env set. Each request's ids become one slice
     ``full_untruncated_fill_ids[prefix_len:extend_end]``, which for a
     non-negative prefix is the same array (type, typecode, values) as the
     two-step form for every prefix / extend_end / fill length relation. A
     negative prefix (no production writer) counts from the end of the copy,
     not of the fill, so it keeps the two-step form. A request that does not use
     the pinned Req.get_fill_ids (a subclass or instance override, or another
     hook on it) keeps the original expression verbatim; a Req.get_fill_ids whose
     source no longer matches the pinned digest (upstream changed; re-verify,
     re-pin) sends the whole call to the original.
     Engagement: ``[prepare_extend] site=extend_fill_slice used=True`` once.
Upstream PR or issue: not filed. The one-slice form would belong in core
     prepare_for_extend (or extend_fill_ids) itself.
Remove when: upstream extend_fill_ids / prepare_for_extend slices the fill
     directly.
"""

from __future__ import annotations

import hashlib
import inspect
import logging

logger = logging.getLogger(__name__)

# sha256 of inspect.getsource(Req.get_fill_ids): the slice is only equivalent
# while get_fill_ids is ``full_untruncated_fill_ids[: self.extend_end]``.
PINNED_GET_FILL_IDS = "48fae439efece1a3a128f3ab19e59f8d8a793b9dcc050d5d7e63d62a6997c43a"

_state: dict = {}


def _plain_get_fill_ids():
    """Req.get_fill_ids when it is the pinned upstream method, else None."""
    if "fn" not in _state:
        from sglang.srt.managers.schedule_batch import Req

        fn = Req.__dict__.get("get_fill_ids")
        ok = False
        try:
            ok = (
                fn is not None
                and not hasattr(fn, "__wrapped__")
                and hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()
                == PINNED_GET_FILL_IDS
            )
        except Exception:
            ok = False
        _state["fn"] = fn if ok else None
        if ok:
            logger.info("[prepare_extend] site=extend_fill_slice used=True")
        else:
            logger.warning(
                "[prepare_extend] site=extend_fill_slice used=False why=get_fill_ids"
            )
    return _state["fn"]


def extend_fill_ids(original, reqs):
    plain = _plain_get_fill_ids()
    if plain is None:
        return original(reqs)
    out = []
    for r in reqs:
        if (
            r.prefix_len >= 0
            and type(r).get_fill_ids is plain
            and "get_fill_ids" not in r.__dict__
        ):
            out.append(r.full_untruncated_fill_ids[r.prefix_len : r.extend_end])
        else:
            # The original expression verbatim (get_fill_ids runs before
            # prefix_len is read).
            out.append(r.get_fill_ids()[r.prefix_len :])
    return out


def hook_specs() -> list[tuple]:
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.envs import envs, extend_host_fast_flag

    if not extend_host_fast_flag(envs.SGLANG_TPU_PREPARE_EXTEND_FILL_SLICE):
        return []
    return [
        (
            "sglang.srt.managers.schedule_batch.extend_fill_ids",
            extend_fill_ids,
            HookType.AROUND,
        )
    ]
