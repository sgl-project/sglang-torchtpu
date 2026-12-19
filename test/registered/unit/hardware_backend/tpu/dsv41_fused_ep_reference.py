# SPDX-License-Identifier: Apache-2.0
"""Test support for DeepSeek-V4.1 fused EP (``fused_ep`` / ``fused_ep_op`` in
``sglang_tpu/models/deepseek_v41/``), imported by the tests next to it.

Holds:

* the expert location metadata SGLang builds for a physical -> logical layout;
* an FP32 reference for V4.1's routed experts (sqrt(softplus) scores,
  bias-corrected top-k, unbiased weights, renormalize, x1.5, clamped SwiGLU)
  over dequantized kernel-layout weights;
* a loader for the ``fused_moe_v2`` package that does not import torch_tpu.
"""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import os
import sys

import numpy as np

from sglang_tpu.models.deepseek_v41.fused_ep import (
    RENORMALIZE,
    RHS_QB,
    ROUTED_SCALING_FACTOR,
    SWIGLU_LIMIT,
    TOPK,
)

try:
    from sglang.test.ci.ci_register import register_tpu_ci
except ImportError:  # minimal env without SGLang's runtime dependencies

    def register_tpu_ci(*_args, **_kwargs):
        return None


# Every .py under test/registered/ must carry a registration; the tests that
# import this module register the real rows.
register_tpu_ci(
    est_time=0,
    suite="stage-a-test-tpu-unit",
    disabled="helper module, no tests",
)


def expert_location_metadata(
    layout, *, ep_size=2, nnodes=1, rank=0, a2a="none", publish=False
):
    """What ``ExpertLocationMetadata.init_by_mapping`` builds on one EP rank for
    ``layout`` (one physical -> logical row per layer); with ``publish`` it is
    also set as the process-wide metadata."""
    import torch

    from sglang.srt.eplb.expert_location import (
        ExpertLocationMetadata,
        _compute_logical_to_all_physical_map,
        set_global_expert_location_metadata,
    )
    from sglang.srt.runtime_context import get_context

    physical_to_logical_map = torch.tensor(layout)
    with get_context().override_server_args(
        ep_size=ep_size,
        nnodes=nnodes,
        moe_a2a_backend=a2a,
        ep_join_mode=None,
        ep_dispatch_algorithm="static" if a2a != "none" else "dynamic",
    ):
        logical_to_all_physical_map = _compute_logical_to_all_physical_map(
            physical_to_logical_map=physical_to_logical_map,
            num_logical_experts=int(physical_to_logical_map.max()) + 1,
            ep_size=ep_size,
            moe_ep_rank=rank,
        )
        metadata = ExpertLocationMetadata._init_raw(
            ep_size=ep_size,
            physical_to_logical_map=physical_to_logical_map,
            logical_to_all_physical_map=logical_to_all_physical_map,
            moe_ep_rank=rank,
        )
    if publish:
        set_global_expert_location_metadata(metadata, allow_overwrite=True)
    return metadata


def codes_to_float4(codes: np.ndarray) -> np.ndarray:
    """uint8 E2M1 codes -> ``ml_dtypes.float4_e2m1fn`` (same bytes, a view).

    ml_dtypes stores one float4 per byte in the low nibble, with the same code
    table as the gmm layout.
    """
    import ml_dtypes

    codes = np.asarray(codes)
    if codes.dtype != np.uint8:
        raise TypeError(f"codes must be uint8, got {codes.dtype}")
    return codes.view(np.dtype(ml_dtypes.float4_e2m1fn))


# --------------------------------------------------------------------------- #
# FP32 reference.
# --------------------------------------------------------------------------- #
def dequantize_kernel_layout(w, scale, *, rhs_qb: int = RHS_QB):
    """Kernel-layout FP4 ``[E, K, N]`` + scale (grouped, flat, or gmm-layout 4-D) ->
    f32 ``[E, K, N]`` = value * block scale. numpy in -> numpy out (exact, via
    ml_dtypes); otherwise jax.numpy."""
    e, k, n = w.shape
    blocks = k // rhs_qb
    if isinstance(w, np.ndarray) and isinstance(scale, np.ndarray):
        xp = np
        w32 = w.astype(np.float32)
        s = scale.astype(np.float32, copy=False)
    else:
        import jax.numpy as xp

        w32 = xp.asarray(w).astype(xp.float32)
        s = xp.asarray(scale, dtype=xp.float32)
    if s.ndim == 4:  # gmm layout [E, nb, 1, N]
        s = s.reshape(e, blocks, n)
    elif s.ndim == 2:  # row-padded flat [E * rows, N]
        s = s.reshape(e, -1, n)[:, :blocks]
    if tuple(s.shape) != (e, blocks, n):
        raise ValueError(f"scale {tuple(s.shape)} does not match weight {w.shape}")
    out = w32.reshape(e, blocks, rhs_qb, n) * s[:, :, None, :]
    return out.reshape(e, k, n)


def sqrtsoftplus(logits):
    """Scores as the kernel's generic router computes them."""
    import jax
    import jax.numpy as jnp

    return jnp.sqrt(jax.nn.softplus(logits.astype(jnp.float32)))


def clamped_swiglu(gate, up, limit: float = SWIGLU_LIMIT):
    """Same ops as fused_moe_v2/activations.py:silu_and_mul_with_clamp: gate
    clipped from above, up on both sides."""
    import jax
    import jax.numpy as jnp

    gate = jnp.clip(gate, max=limit)
    up = jnp.clip(up, min=-limit, max=limit)
    return jax.nn.silu(gate) * up


def route(
    gating,
    score_bias,
    *,
    topk: int = TOPK,
    renormalize: bool = RENORMALIZE,
    routed_scaling_factor: float = ROUTED_SCALING_FACTOR,
):
    """V4.1 Gate: top-k on score + bias, weights from the unbiased scores,
    renormalized, times route_scale. Rows whose logits are all non-finite
    (padding) get zero weight.

    Returns (weights f32 [T, k], ids i32 [T, k], valid bool [T, 1]).
    """
    import jax.numpy as jnp
    from jax import lax

    g = gating.astype(jnp.float32)
    scores = sqrtsoftplus(g)
    biased = scores if score_bias is None else scores + score_bias.astype(jnp.float32)
    _, ids = lax.top_k(biased, topk)
    weights = jnp.take_along_axis(scores, ids, axis=-1)
    if renormalize:
        weights = weights / (weights.sum(axis=-1, keepdims=True) + 1e-20)
    weights = weights * jnp.float32(routed_scaling_factor)
    valid = jnp.any(jnp.isfinite(g), axis=-1, keepdims=True)
    return jnp.where(valid, weights, 0.0), ids.astype(jnp.int32), valid


def reference_moe(
    x,
    gating,
    deq_w1,
    deq_w2,
    score_bias,
    *,
    topk: int = TOPK,
    renormalize: bool = RENORMALIZE,
    routed_scaling_factor: float = ROUTED_SCALING_FACTOR,
    swiglu_limit: float = SWIGLU_LIMIT,
    logical_intermediate_size: int | None = None,
):
    """FP32 V4.1 routed-expert output on one device.

    x [T, H], gating [T, E] raw logits, deq_w1 [E, H, 2I] (gate | up),
    deq_w2 [E, I, H], score_bias [E] or None. Every expert is applied densely;
    nothing is quantized. Returns f32 [T, H].
    """
    import jax.numpy as jnp
    from jax import lax

    w1 = jnp.asarray(deq_w1, jnp.float32)
    w2 = jnp.asarray(deq_w2, jnp.float32)
    inter = w1.shape[2] // 2
    logical = inter if logical_intermediate_size is None else logical_intermediate_size
    weights, ids, valid = route(
        jnp.asarray(gating),
        None if score_bias is None else jnp.asarray(score_bias),
        topk=topk,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
    )
    x32 = jnp.asarray(x).astype(jnp.float32)

    def body(e, acc):
        w1e = lax.dynamic_index_in_dim(w1, e, 0, keepdims=False)  # [H, 2 * inter]
        w2e = lax.dynamic_index_in_dim(w2, e, 0, keepdims=False)  # [inter, H]
        coef = jnp.sum(jnp.where(ids == e, weights, 0.0), axis=-1, keepdims=True)
        h = jnp.dot(x32, w1e, precision=lax.Precision.HIGHEST)
        act = clamped_swiglu(
            h[:, :logical], h[:, inter : inter + logical], swiglu_limit
        )
        y = jnp.dot(act, w2e[:logical], precision=lax.Precision.HIGHEST)
        return acc + coef * y

    out = lax.fori_loop(0, w1.shape[0], body, jnp.zeros_like(x32))
    return jnp.where(valid, out, 0.0)


def import_fused_moe_v2(*, isolated: bool = False):
    """The ``fused_moe_v2`` package.

    ``sglang_tpu/moe/pallas/__init__.py`` imports ``fused_moe_op`` and through
    it ``torch_tpu``, which registers PJRT and takes the libtpu lock. A
    standalone JAX process must not import it, so ``isolated=True`` registers
    a bare ``sglang_tpu.moe.pallas`` package (no ``__init__`` run) when that
    package is not imported yet. Do not use ``isolated=True`` inside an SGLang
    server process: later ``from sglang_tpu.moe.pallas import fused_moe_call``
    would then fail.
    """
    name = "sglang_tpu.moe.pallas"
    if isolated and name not in sys.modules:
        import sglang_tpu.moe as moe_pkg

        spec = importlib.machinery.ModuleSpec(name, None, is_package=True)
        spec.submodule_search_locations = [
            os.path.join(os.path.dirname(moe_pkg.__file__), "pallas")
        ]
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        moe_pkg.pallas = module
    return importlib.import_module(name + ".fused_moe_v2")
