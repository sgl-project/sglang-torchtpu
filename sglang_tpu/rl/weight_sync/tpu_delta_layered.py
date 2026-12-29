# SPDX-License-Identifier: Apache-2.0
"""Layer-by-layer weight reload for tpu-delta, so quantized (FP8) engines can take delta syncs.

layered reload
  Why: An online weight update restores every quantized module to its checkpoint (BF16)
       shape before the first tensor arrives and re-quantizes all of them after the last
       one, so the device holds a full BF16 copy of the model during a reload. tpu-delta
       refuses quantized engines for that reason: an FP8 engine sized for its FP8 weights
       cannot take the reload. The receiver already holds an exact BF16 mirror in host
       DRAM and installs it layer by layer, so restore and re-quantization can run per
       layer too; the device then holds the quantized model plus one layer in BF16.
  How: With SGLANG_TPU_DELTA_LAYERED_RELOAD=1, an AROUND hook on
       DefaultModelLoader.restore_weights_before_loading skips the global restore and
       opens a LayeredReload for the model. TpuDeltaReceiver.install drives it: for
       each layer with a dirty tensor it restores that layer's modules, loads every
       tensor of the layer from the mirror and post-processes (re-quantizes) the layer.
       The AROUND hook on DefaultModelLoader.postprocess_weights finishes the last layer
       and runs the rest of post-processing without the per-module loop. The quantized
       values equal those of a full reload of the same BF16 weights: the same
       process_weights_after_loading runs on the same bytes. Online FP4 routed experts
       (SGLANG_TPU_ONLINE_FP4_EXPERTS=1, rl.online_fp4_moe) reload the same way: the
       wire stays BF16 and each restored layer is re-quantized to FP4.
  Upstream PR or issue: none yet (built on sgl-project/sglang-torchtpu#3067 and #2431).
  Remove when: the core weight-update session can restore and post-process a subset of
       modules, or the FP8 reload no longer needs checkpoint-shaped device buffers.
"""

from __future__ import annotations

import logging
import os
import re
import time
import weakref
from typing import Any

import torch

from sglang.srt.plugins.hook_registry import HookType

logger = logging.getLogger(__name__)

LAYERED_RELOAD_ENV = "SGLANG_TPU_DELTA_LAYERED_RELOAD"
NON_LAYER_UNIT = -1
# A module path or a tensor name belongs to the layer its first "layers.<i>" names.
_UNIT_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")

# model -> the LayeredReload of the weight-update session that is open on it
_OPEN_RELOADS: weakref.WeakKeyDictionary[torch.nn.Module, LayeredReload] = (
    weakref.WeakKeyDictionary()
)


def layered_reload_enabled() -> bool:
    return os.environ.get(LAYERED_RELOAD_ENV, "0") == "1"


def unit_of(name: str) -> int:
    """Layer index a tensor name or module path belongs to; NON_LAYER_UNIT when it names none."""
    match = _UNIT_RE.search(name)
    return int(match.group(1)) if match is not None else NON_LAYER_UNIT


def open_reload(model: torch.nn.Module) -> LayeredReload | None:
    return _OPEN_RELOADS.get(model)


def _drain_device() -> None:
    """Finish the module's queued restore / quantize work so its transients are freed before the next module."""
    if torch.accelerator.is_available():
        torch.accelerator.synchronize()


class LayeredReload:
    """Restore, then post-process, the quantized modules of one layer at a time.

    One instance lives for one weight-update session (begin_weight_update ..
    end_weight_update) of one model. ``begin_unit`` / ``end_unit`` run the same two
    calls the core loader runs for every module at once, on the modules of one layer.
    """

    def __init__(self, model: torch.nn.Module, target_device: torch.device) -> None:
        from sglang.srt.model_loader.loader import _modules_with_quant_method

        self._target_device = target_device
        path_of = {id(module): path for path, module in model.named_modules()}
        self._modules_of_unit: dict[int, list[tuple[Any, Any]]] = {}
        for module, quant_method in _modules_with_quant_method(model):
            unit = unit_of(path_of.get(id(module), ""))
            self._modules_of_unit.setdefault(unit, []).append((module, quant_method))
        self._open_units: list[int] = []
        self.units_done = 0
        self.restore_s = 0.0
        self.process_s = 0.0

    @property
    def open_units(self) -> list[int]:
        return list(self._open_units)

    def begin_unit(self, unit: int) -> None:
        """Give the modules of ``unit`` their checkpoint shapes back, ready to be loaded."""
        from sglang.srt.layers.quantization.base_config import QuantizeMethodBase
        from sglang.srt.model_loader.loader import device_loading_context

        if unit in self._open_units:
            raise RuntimeError(f"layered reload: unit {unit} is already open")
        t0 = time.perf_counter()
        self._open_units.append(unit)
        for module, quant_method in self._modules_of_unit.get(unit, ()):
            # Same filter as DefaultModelLoader.restore_weights_before_loading.
            if isinstance(quant_method, QuantizeMethodBase):
                with device_loading_context(module, self._target_device):
                    quant_method.restore_weights_before_loading(module)
                _drain_device()
        self.restore_s += time.perf_counter() - t0

    def end_unit(self, unit: int) -> None:
        """Post-process (re-quantize) the modules of ``unit`` after all its tensors were loaded."""
        from sglang.srt.model_loader.loader import device_loading_context
        from sglang_tpu.rl.fp8_reload_state import (
            discard_reload_sentinel_checks,
            raise_if_reload_left_sentinels,
        )

        if unit not in self._open_units:
            raise RuntimeError(f"layered reload: unit {unit} is not open")
        t0 = time.perf_counter()
        discard_reload_sentinel_checks()
        for module, quant_method in self._modules_of_unit.get(unit, ()):
            with device_loading_context(module, self._target_device):
                quant_method.process_weights_after_loading(module)
            _drain_device()
        # A restored weight the unit's tensors did not fully write would be quantized
        # from uninitialized memory; fail the reload instead.
        raise_if_reload_left_sentinels()
        self._open_units.remove(unit)
        self.units_done += 1
        self.process_s += time.perf_counter() - t0

    def finish(self) -> None:
        """Post-process whatever is still open (the unit whose last chunk the scheduler loaded)."""
        for unit in list(self._open_units):
            self.end_unit(unit)


def defer_restore_for_layered_reload(original_fn, model, target_device):
    if not layered_reload_enabled():
        return original_fn(model, target_device)
    stale = _OPEN_RELOADS.get(model)
    if stale is not None and stale.open_units:
        # A session that failed between a restore and its post-processing leaves those
        # layers NaN-filled in checkpoint shape. The receiver then asks for a full sync,
        # which restores and rewrites every layer, so only report it here.
        logger.warning(
            "layered reload: the previous session left units %s restored and unprocessed",
            stale.open_units,
        )
    _OPEN_RELOADS[model] = LayeredReload(model, target_device)
    return None


def finish_layered_reload_around_postprocess(original_fn, model, target_device):
    reload = _OPEN_RELOADS.pop(model, None)
    if reload is None:
        return original_fn(model, target_device)
    reload.finish()
    if reload.units_done == 0:
        # Nothing was restored, so nothing may have been loaded: any other transport
        # would have written checkpoint-shaped tensors into quantized parameters.
        logger.warning(
            "layered reload: the weight-update session restored no layer; with %s=1 "
            "only tpu-delta may load weights into this engine",
            LAYERED_RELOAD_ENV,
        )
    import sglang.srt.model_loader.loader as loader_module

    # Every module was post-processed with its layer (or never restored); run the rest
    # of postprocess_weights without its per-module loop.
    original_iter = loader_module._modules_with_quant_method
    loader_module._modules_with_quant_method = lambda _model: iter(())
    try:
        result = original_fn(model, target_device)
    finally:
        loader_module._modules_with_quant_method = original_iter
    from sglang.srt.runtime_context import get_parallel

    if get_parallel().tp_rank == 0:
        logger.info(
            "[tpu-delta] layered reload: %d units restore=%.3fs process=%.3fs",
            reload.units_done,
            reload.restore_s,
            reload.process_s,
        )
    return result


def hook_specs() -> list[tuple]:
    return [
        (
            "sglang.srt.model_loader.loader.DefaultModelLoader.restore_weights_before_loading",
            defer_restore_for_layered_reload,
            HookType.AROUND,
        ),
        (
            "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights",
            finish_layered_reload_around_postprocess,
            HookType.AROUND,
        ),
    ]
