"""The largest single copy onto a decode rank's chips behind a pipeline prefill.

A decode feeds every step small inputs from the host (the verify plan, the
relay's values). Behind a pipeline-parallel prefill two copies onto its chips
could be gigabytes each: a request's pipeline transfer, which moved all of its
pages at once, and the restore of the prefix the decode keeps in its host
cache. While one ran, the step's inputs waited: steps of 0.5 to 2 s against a
median of 19 ms, 5 to 6% of the stepping time. A decode behind a
tensor-parallel prefill takes its pages in pieces of tens of megabytes and has
no such steps.

So both are cut to DECODE_COPY_BYTES per rank:

- the decode names the pages of one transfer in its request for a room's KV
  (RaidenPoolTransfer.register_decode), and the prefill cuts the room's
  closing transfer into parts of that many (_transfer_page_cap, _cap_closing);
  the decode takes a room's transfers one at a time;
- the restore of a host-cached prefix goes host to device in pieces of as
  many pages, one in flight at a time (raiden_transfer.PiecewiseEvent).

A transfer costs a rendezvous whatever it moves, so the pieces are not made as
small as a tensor-parallel prefill's chunks: at 1 MiB a page a 130K-token
prompt moves as two transfers and a 740K-token one as twelve. The size is a
tunable (SGLANG_RAIDEN_DECODE_COPY_MIB) so that the trade can be measured.
"""

from __future__ import annotations

from sglang.srt.runtime_context import get_disagg
from sglang_tpu.envs import envs

# Bytes of one copy onto a decode rank's chips (SGLANG_RAIDEN_DECODE_COPY_MIB,
# 256 MiB unless set; read once, when the engine starts).
DECODE_COPY_BYTES = max(1, int(envs.SGLANG_RAIDEN_DECODE_COPY_MIB.get())) * 1024**2


def copy_pages(page_bytes: int) -> int:
    """Pages of ``page_bytes`` each that one copy holds, at least one."""
    return max(1, DECODE_COPY_BYTES // max(1, int(page_bytes)))


def decode_restore_pages(page_bytes: int) -> int:
    """Pages per piece of a host-to-device restore in this process:
    ``copy_pages`` on a decode behind a pipeline prefill, and 0, the whole
    restore as one copy, anywhere else."""
    if not envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.get():
        return 0
    try:
        mode = get_disagg().disaggregation_mode
    except ValueError:  # no server configuration published in this process
        return 0
    return copy_pages(page_bytes) if mode == "decode" else 0
