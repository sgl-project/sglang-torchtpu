"""Host-to-TPU uploads that keep the host ahead of the TPU.

On torch_tpu a blocking H2D copy (``cpu.to(tpu)``, ``torch.tensor(x, device=tpu)``,
``dst.copy_(cpu)``) returns only after every program already queued on the TPU
has finished. In a decode round that stalls the host for the rest of the queue
(a whole target verify, for an upload right after its launch), and the TPU then
idles while the host catches up. Hot-path code uploads through these helpers.

A non-blocking upload still runs in queue order, so later programs read the
uploaded values. Contract for the source host tensor:
- The caller may drop an exclusively owned source right after the call; the
  runtime keeps what it needs until the copy is done.
- The caller must NOT write to or recycle the source's backing storage, directly
  or through any parent tensor, view, NumPy array or external buffer, until the
  copy has completed (a host sync, or an event/stream wait covering this upload;
  queueing a later device consumer is not enough). Staging buffers refilled in
  place need a sync or a double buffer. With TPU work queued, some torch_tpu
  builds upload bytes written after the call.
test/registered/tpu/unit/test_host_upload.py pins the queue order and the
drop-after-call property.
"""

import torch

from sglang_tpu.host_metadata_cache import HostMetadataCache


def upload(t: torch.Tensor, device) -> torch.Tensor:
    """``t.to(device)`` without waiting for queued TPU work.

    A host tensor is queued for copy and returned at once; a tensor already on
    ``device`` comes back unchanged, as with ``.to``.
    """
    return t.to(device, non_blocking=True)


_scalars = HostMetadataCache()


def device_scalar(value: int, dtype: torch.dtype, device) -> torch.Tensor:
    """A 0-d tensor on ``device`` holding ``value``, uploaded once per
    (value, dtype, device).

    Forwards still in flight share the returned tensor: callers must not
    write to it.
    """
    value = int(value)
    return _scalars.get_by_layout(
        ("scalar", value, dtype),
        lambda: torch.tensor(value, dtype=dtype),
        device,
    )
