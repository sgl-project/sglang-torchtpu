"""TPU profiler on the native torch.profiler API.

TPU device activity reaches torch.profiler through torch_tpu's Kineto plugin,
which registers with PyTorch's PrivateUse1ProfilerRegistry (torch >= 2.12).
One ``torch.profiler.profile`` records both the Kineto CPU trace and the TPU
xplane.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import msgspec

from sglang_tpu.envs import envs


def start_tpu_profile(*, output_dir: Path, with_cpu: bool = True) -> _TpuTrace:
    """Start a torch.profiler capture with TPU device activity.

    Returns a handle. Pass it to :func:`stop_tpu_profile` to end the capture.
    ``with_cpu`` adds ProfilerActivity.CPU and enables the XProf host plane.
    Both the Kineto trace (``*.pt.trace.json.gz``) and the TPU xplane
    (``plugins/profile/<ts>/<hostname>.xplane.pb``) are written under
    ``output_dir``.
    """
    import torch

    if "," in os.fspath(output_dir):
        raise ValueError(
            f"output_dir cannot contain ',' for TpuProfilerConfig: {output_dir!r}"
        )

    activities = [_tpu_profiler_activity()]
    if with_cpu:
        activities.insert(0, torch.profiler.ProfilerActivity.CPU)

    python_tracer = envs.SGLANG_TPU_PROFILE_PYTHON_TRACER.get()
    config = _tpu_profiler_config(
        output_dir=output_dir,
        with_cpu=with_cpu,
        python_tracer=python_tracer,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    profiler = torch.profiler.profile(
        activities=activities,
        # with_stack adds Python stacks to the Kineto CPU trace; python_tracer_level
        # in TpuProfilerConfig controls XProf's Python tracer. Off by default: it
        # dominates host busy time.
        with_stack=python_tracer,
        on_trace_ready=torch.profiler.tensorboard_trace_handler(
            str(output_dir), use_gzip=True
        ),
        experimental_config=config,
    )
    profiler.start()
    return _TpuTrace(output_dir=output_dir, profiler=profiler)


def stop_tpu_profile(trace: _TpuTrace) -> None:
    """Stop a capture started by :func:`start_tpu_profile`."""
    # The plugin synchronizes the TPU devices, then writes the xplane; the
    # Kineto trace is exported by on_trace_ready.
    trace.profiler.stop()


class _TpuTrace(msgspec.Struct, frozen=True):
    """Handle for an in-flight capture."""

    output_dir: Path
    profiler: Any


def _tpu_profiler_activity():
    import torch

    # torch_tpu adds ProfilerActivity.TPU (an alias of PrivateUse1) on import.
    activity = getattr(torch.profiler.ProfilerActivity, "TPU", None)
    if activity is None:
        raise RuntimeError(
            "torch.profiler.ProfilerActivity.TPU is not defined. TPU profiling "
            "needs torch_tpu imported and torch >= 2.12."
        )
    return activity


def _tpu_profiler_config_cls():
    import torch

    tpu_mod = getattr(torch, "tpu", None)
    profiler_mod = getattr(tpu_mod, "profiler", None)
    cls = getattr(profiler_mod, "TpuProfilerConfig", None)
    if cls is not None:
        return cls
    try:
        from torch_tpu._internal.profiler import TpuProfilerConfig
    except ImportError as e:
        raise RuntimeError(
            "TpuProfilerConfig is not available via torch.tpu.profiler or "
            "torch_tpu._internal.profiler. TPU profiling needs torch_tpu >= 0.2.0."
        ) from e
    return TpuProfilerConfig


def _tpu_profiler_config(
    *, output_dir: Path, with_cpu: bool, python_tracer: bool
) -> Any:
    """Build TpuProfilerConfig for run_dir, tracer levels, and chip/SC narrowing."""
    experimental_options: dict[str, int] = {}
    num_chips = envs.SGLANG_TPU_PROFILE_NUM_CHIPS.get()
    if num_chips > 0:
        experimental_options["tpu_num_chips_to_profile_per_task"] = num_chips
    num_sparse_cores = envs.SGLANG_TPU_PROFILE_NUM_SPARSE_CORES.get()
    if num_sparse_cores > 0:
        experimental_options["tpu_num_sparse_cores_to_trace"] = num_sparse_cores
        # When tracing is narrowed to a single SparseCore, also narrow to a
        # single tile within it to reduce trace events so more steps fit before
        # hitting the xprof buffer limit.
        if num_sparse_cores == 1:
            experimental_options["tpu_num_sparse_core_tiles_to_trace"] = 1

    return _tpu_profiler_config_cls()(
        host_tracer_level=2 if with_cpu else 0,
        device_tracer_level=1,
        python_tracer_level=1 if python_tracer else 0,
        run_dir=output_dir,
        experimental_options=experimental_options or None,
    )
