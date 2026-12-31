# SPDX-License-Identifier: Apache-2.0
"""SGLang's expert distribution recorder on TorchTPU.

Why: core's recorder calls two functions ``torch.tpu`` lacks:
     ``is_current_stream_capturing()`` whenever a hook fires while nothing is
     recorded (e.g. the draft layers' top-k during precompile), and
     ``empty_cache()`` at the first dump. Both raise AttributeError.
     Core's circular buffer writes a pass with ``buffer[python_int] = value``;
     TorchTPU lowers the index as a constant, so every recorded pass compiled a
     new XLA program (about 58 ms a pass on a v7x 2x2x1 host).
How: registered only when SGLANG_TPU_MOE_FUSED_EP_KERNEL_IMPL is set (the fused
     EP layers feed the recorder: ``sglang_tpu.moe.fused_ep.record_expert_load``).
     AROUND _ExpertDistributionRecorderReal._hook_enabled: off unless recording.
     AROUND _StatAccumulator.dump: clears the first-dump flag, so no
     ``empty_cache()`` (a no-op on TPU anyway).
     AROUND _CircularBuffer.append: the same write with the index as a device
     tensor, so one program serves every pass (an index copied from the host
     would wait for the running forward). The unbounded buffer
     (``--expert-distribution-recorder-buffer-size -1``) keeps core's write and
     is refused with fused EP (``unmet_global_requirements``).
Upstream PR or issue: not filed.
Remove when: core asks the platform instead of ``torch.get_device_module()`` or
     ``torch.tpu`` has both functions, and TorchTPU takes a Python index as data.
"""

import torch


def hook_enabled_only_while_recording(original, recorder):
    return recorder.recording and original(recorder)


def dump_without_device_cache_release(original, accumulator, *args, **kwargs):
    accumulator._first_dump = False
    return original(accumulator, *args, **kwargs)


def append_at_a_device_index(original, buffer, value):
    rows = buffer._buffer
    index = torch.full((1,), buffer._curr_index, dtype=torch.int64, device=rows.device)
    rows.index_copy_(0, index, value.unsqueeze(0).to(rows.dtype))
    buffer._curr_index = (buffer._curr_index + 1) % len(rows)


_MODULE = "sglang.srt.eplb.expert_distribution."
_HOOKS = (
    (
        "_ExpertDistributionRecorderReal._hook_enabled",
        hook_enabled_only_while_recording,
    ),
    ("_StatAccumulator.dump", dump_without_device_cache_release),
    ("_CircularBuffer.append", append_at_a_device_index),
)


def hook_specs():
    """Nothing unless the fused EP impl env is set. Never raises (see
    ``sglang_tpu.hooks.moe_fused_ep.hook_specs``)."""
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.moe.fused_ep import is_fused_ep_requested

    if not is_fused_ep_requested():
        return []
    return [(_MODULE + name, hook, HookType.AROUND) for name, hook in _HOOKS]
