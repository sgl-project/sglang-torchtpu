# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_ENGRAM_GLUE_FUSE: shared switch and engagement logs of the
Engram glue pieces (``column_tables`` / ``row_range`` in engram_hbm), and
``gate_product``, the gate's weight product kept as a load-time buffer.

gate_product: without the flag, ``tpu_dsv41_engram_gate`` computes
``q_weight.float() * k_weight.float()`` in every forward. With the flag on,
each Engram module owns that product as a non-persistent buffer. The gate resolves it through the module whose
``q_weight`` / ``k_weight`` it was called with (the direct tracer swaps a
module's parameters and buffers for fresh placeholders, so a tag on the
parameter object would be lost), and every refresh copies into the existing
buffer, since compiled artifacts keep that tensor. Refreshed after
post_load_weights (startup and online loads), raw direct updates and weight
checker resets; refused (the gate computes the product per forward) when a
custom weight loader is configured, which could write the weights without any refresh.
"""

import logging
import weakref

import torch

logger = logging.getLogger(__name__)

GATE_WEIGHT = "tpu_engram_gate_weight"
_LOGGED: set[tuple[str, bool, str]] = set()
# Engram modules owning a GATE_WEIGHT buffer.
_OWNERS: "weakref.WeakSet[torch.nn.Module]" = weakref.WeakSet()


def enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_ENGRAM_GLUE_FUSE.get())


def log_part(part: str, used: bool, why: str) -> None:
    """One engagement line per (piece, outcome). Callers sit in traced code
    (unpack_rows, the gate, the lookup build): under torch.compile (Dynamo) a
    logger call is a graph break, so skip only there. The direct tracer also
    reports torch.compiler.is_compiling() but runs Python: it still logs."""
    if torch.compiler.is_dynamo_compiling():
        return
    key = (part, bool(used), why)
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(
            "[dsv41] site=engram_glue_fuse part=%s used=%s why=%s", part, used, why
        )


def _custom_loader_configured() -> bool:
    try:
        from sglang.srt.runtime_context import get_model

        return bool(get_model().custom_weight_loader)
    except Exception:  # no runtime context (offline tools, CPU tests)
        return False


def _refresh(module) -> None:
    weight = module.q_weight.detach().float() * module.k_weight.detach().float()
    existing = module._buffers.get(GATE_WEIGHT)
    if existing is None:
        module.register_buffer(GATE_WEIGHT, weight, persistent=False)
    elif existing.shape != weight.shape or existing.device != weight.device:
        raise RuntimeError(
            f"Engram gate weight product changed shape or device: "
            f"{tuple(existing.shape)} on {existing.device} -> "
            f"{tuple(weight.shape)} on {weight.device}"
        )
    else:
        existing.copy_(weight)
    _OWNERS.add(module)


def prepare_gate_weights(model) -> None:
    """AFTER post_load_weights: build (or refresh in place) every Engram module's
    product buffer."""
    if not enabled():
        return
    from sglang.srt.layers.engram import Engram

    modules = [m for m in model.modules() if isinstance(m, Engram)]
    if not modules:
        return
    if _custom_loader_configured():
        # A custom loader may write q / k without any post-load or refresh hook.
        built = [m for m in modules if GATE_WEIGHT in m._buffers]
        # Built before the loader was configured: keep it coherent.
        for m in built:
            _refresh(m)
        if not built:
            log_part("gate_product", False, "custom_weight_loader")
        return
    for m in modules:
        _refresh(m)
    log_part("gate_product", True, "load_buffer")


def refresh_gate_weights(model) -> None:
    """Refresh every product buffer the model owns (direct updates, weight
    checker resets, custom loaders); a no-op without them."""
    for m in model.modules():
        if GATE_WEIGHT in getattr(m, "_buffers", {}):
            _refresh(m)


def gate_weight_for(q_weight: torch.Tensor, k_weight: torch.Tensor):
    """The f32 product buffer of the Engram module called with these weights (the
    tensors its attributes hold right now, placeholders under the direct
    tracer), or None."""
    for module in list(_OWNERS):
        if module.q_weight is q_weight and module.k_weight is k_weight:
            weight = getattr(module, GATE_WEIGHT, None)
            if (
                weight is not None
                and weight.dtype == torch.float32
                and weight.shape == q_weight.shape
            ):
                return weight
    return None
