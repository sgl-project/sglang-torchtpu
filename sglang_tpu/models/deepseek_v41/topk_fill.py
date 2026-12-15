# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 Layout 2 verify megakernel with the deferred SWA writer
(SGLANG_TPU_DSV41_L2_VERIFY_MK_WRITER=pallas_rmw_once): the pending calls' rows
are written under a candidate consumer's SparseCore top-k
(SGLANG_TPU_DSV41_L2_VERIFY_MK_TOPK_FILL).

The writer flushes every call's rows after the layer stack, where nothing hides
it (11.9 us at 12 rows, Perf Lab A-1032). Those rows depend only on calls that
already ran, while a consumer layer's (24, 28, 32, 36) SparseCore top-k idles the
TensorCore 13.6-14.5 us at 12 rows (LF-0084). With the flag on, the call led by
such a layer flushes the calls before it during its selection, and the first new
pool passes with the raw top-k IDs through one optimization barrier before the
IDs' sort: XLA's scheduler then runs the flush inside the top-k's wait (LF-0094:
87% hidden when fenced at the raw top-k, 3% unfenced). The calls after it flush
after the layer stack as before. The flag names the consumers that flush ("all"
or layer ids): each flush call pays ~2.6 us of fixed DMA round trips at 12 rows
(LF-0063: 8 calls 28.4 us, one 10.1), so fewer, larger flushes leak less when a
wait does not hide all of it. Same values: the same writer writes the same rows,
and the barrier passes both through.

l2_verify_mk arms a flush around a leading index layer's entry; the attention
backend takes it in a consumer's prepared-candidate select that runs the
SparseCore top-k (the fused TensorCore top-k has no wait to fill).
"""

import contextlib
from typing import Callable, Optional, Union

SITE = "l2_verify_mk_topk_fill"
# [the armed fill] while a call's leading index layer runs its selection.
_ARMED: list = []


def parse_layers(value: Optional[str]) -> Union[None, str, frozenset]:
    """The flag's value: None (off), "all", or the leading layer ids to fill at."""
    value = (value or "").strip().lower()
    if not value:
        return None
    if value == "all":
        return "all"
    try:
        return frozenset(int(part) for part in value.split(","))
    except ValueError:
        raise ValueError(
            f"SGLANG_TPU_DSV41_L2_VERIFY_MK_TOPK_FILL={value!r}: expected '', 'all' "
            "or comma-separated layer ids"
        ) from None


class Fill:
    """``flush(fence)`` writes the pending calls' rows, with ``fence`` around the
    first new pool; ``why`` stays set until a select takes the fill."""

    def __init__(self, flush: Callable) -> None:
        self._flush = flush
        self.why: Optional[str] = "no_prepared_select"

    def run(self, select: Callable):
        """``select(pool) -> (selected, pool)`` is the fenced selection; returns
        its selected IDs."""
        selected = []

        def fence(pool):
            ids, pool = select(pool)
            selected.append(ids)
            return pool

        self._flush(fence)
        self.why = None
        return selected[0]

    def refuse(self, why: str) -> None:
        self.why = why


@contextlib.contextmanager
def armed(fill: Optional[Fill]):
    if fill is None:
        yield
        return
    _ARMED[:] = [fill]
    try:
        yield
    finally:
        _ARMED.clear()


def take() -> Optional[Fill]:
    """The armed fill, once; None when no call armed one."""
    return _ARMED.pop() if _ARMED else None
