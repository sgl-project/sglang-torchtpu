# SPDX-License-Identifier: Apache-2.0
"""TorchTPU bridge for the Engram-aware mHC seam (SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM).

The shifted seam declines the boundary into an Engram layer (L1, L14): the next
attention's input depends on the Engram gate of the updated residual. Core's
layer loop runs, at that boundary,

    state = <MoE post of layer i - 1>               # _post_fusion(next=None)
    rows = engram(state.residual, ...)              # lookup, wkv, engram_gate
    state = state.with_residual(rows)
    <layer i>: combine(attn_hc, state); mix_stats(attn_hc, ...)

With the flag, three hooks fold the gate, the collapse + RMSNorm and the next
gates into one seam call (kernels/mhc/shifted_post_pre_rms.py, EngramPhase):

- ``note_post`` (from hooks.tpu_dsv41_shifted_mhc, on a post marked at load as
  feeding an Engram layer) records the post's inputs with its output;
- ``engram_gate`` (hooks.tpu_dsv41_engram_gate) inside an Engram forward
  (``tpu_dsv41_engram_seam_forward``) defers the gate: it keeps (kv, the gate
  weight, the image rows) and returns its input unchanged;
- ``tpu_dsv41_engram_seam_with_residual`` (HcState.with_residual) runs the
  deferred gate as the seam call and returns a state carrying the next input
  and gates. When the incoming residual is the recorded post's output, the
  post runs in the same call ("full"; XLA drops the unread post); otherwise
  (the c256 split tail, whose residual is the head's carry) the same call runs
  the identity post on it ("carried": post 0, comb I, stream 0 as the sublayer
  rows; exact).

The record and the deferred gate live for one layer loop
(``tpu_dsv41_engram_seam_layer_loop`` clears them on any exit); a gate that is
not applied as expected falls back to the stock gate.

Not bitwise (reduction orders of the gate, collapse and mix sums). Nothing
here is registered or marked without the flag.
"""

from __future__ import annotations

import logging
from typing import NamedTuple, Optional
from weakref import ref

import torch

logger = logging.getLogger(__name__)

_seam_op = None
# On an Engram module: weakref to its decoder layer (whose attn_hc it feeds).
SEAM_LAYER = "_tpu_engram_seam_layer"
# On the ffn_hc norm of the layer before an Engram layer: its post feeds one.
FEEDS_ENGRAM = "_tpu_engram_seam_feeds"


class _Post(NamedTuple):
    """The recorded post (strong references, held for one layer loop)."""

    out: torch.Tensor
    y: torch.Tensor
    residual: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor


class _Gate(NamedTuple):
    x: torch.Tensor
    kv: torch.Tensor
    weight: torch.Tensor
    keep: torch.Tensor
    layer: object
    engram: object
    args: tuple


# Trace-time slots, one layer loop at a time (the loop is sequential); cleared
# when the loop exits (tpu_dsv41_engram_seam_layer_loop).
_POST: list = [None]
_PENDING: list = [None]
_CURRENT: list = [None]
_NO_DEFER: list = [False]
# True inside tpu_dsv41_engram_seam_layer_loop: a gate defers only there.
_IN_LOOP: list = [False]


def _fake_outputs(residual, pre):
    tokens, mult = pre.shape
    return (
        torch.empty_like(residual),
        pre.new_empty((tokens, mult, 1)),
        pre.new_empty((tokens, mult, mult)),
        residual.new_empty((tokens, residual.shape[1] // mult)),
        torch.empty_like(pre),
    )


def register_ops():
    global _seam_op
    if _seam_op is not None:
        return
    from sglang_tpu.models.deepseek_v41.kernels.mhc.shifted_post_pre_rms import (
        _engram_seam_jax,
    )
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    _seam_op = cpu_export_jax_op(
        "sglang_tpu_pallas::dsv41_mhc_engram_seam", _engram_seam_jax
    )
    _seam_op.register_fake(
        lambda y, residual, post, comb, packed, scale, base, pre, *a: _fake_outputs(
            residual, pre
        )
    )


def mark_model(model) -> int:
    """Mark each Engram layer that a pre-from-prev decoder layer feeds; returns
    how many."""
    from sglang.srt.models.deepseek_v4_platform_stage import NonCudaDecoderMixin

    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        return 0
    marked = 0
    for index in range(1, len(layers)):
        layer, prev = layers[index], layers[index - 1]
        engram = getattr(layer, "engram", None)
        if (
            engram is None
            or not isinstance(prev, NonCudaDecoderMixin)
            or not getattr(prev, "hc_pre_from_prev_sublayer", False)
            or getattr(prev, "ffn_hc", None) is None
            or getattr(layer, "attn_hc", None) is None
        ):
            continue
        setattr(engram, SEAM_LAYER, ref(layer))
        setattr(prev.ffn_hc.norm, FEEDS_ENGRAM, True)
        marked += 1
    return marked


def prepare_after_load(result, model, is_nextn=False, weight_names=None):
    """AFTER DeepseekV4ForCausalLM.post_load_weights: on a TPU7x target model,
    register the ops and mark the Engram boundaries. NextN (is_nextn: it owns
    ``decoder``, no Engram) is skipped, as the shifted-mHC hook does; the DSpark
    draft is another class and never reaches this hook."""
    if is_nextn:
        return
    param = next(model.parameters(), None)
    if param is None or param.device.type != "tpu":
        return
    from sglang_tpu.pallas_export import get_pallas_tpu_device_kind

    if get_pallas_tpu_device_kind() != "TPU7x":
        return
    register_ops()
    logger.info("DSV4.1 Engram mHC seam on %d boundaries", mark_model(model))


def note_post(hc, y, residual, coefficients, state) -> None:
    """Record a post feeding an Engram layer (its output is ``state.residual``)."""
    _POST[0] = None
    out = state.streams
    if not isinstance(out, torch.Tensor) or state.input is not None:
        return
    _, post, comb = coefficients
    _POST[0] = _Post(out, y, residual, post, comb)


def _clear() -> None:
    _POST[0] = _PENDING[0] = _CURRENT[0] = None
    _NO_DEFER[0] = False


def tpu_dsv41_engram_seam_layer_loop(original, *args, **kwargs):
    """AROUND DeepseekV4Model._forward_layers_hc_pre_from_prev: the record and
    the deferred gate never outlive the layer loop (also on exceptions, e.g. the
    split head's SplitHeadDone). A gate still deferred when the loop returns
    was never applied, and fails the loop."""
    _clear()
    _IN_LOOP[0] = True
    try:
        out = original(*args, **kwargs)
        if _PENDING[0] is not None:
            raise RuntimeError(
                "Engram mHC seam: a deferred Engram gate was never applied"
            )
        return out
    finally:
        _IN_LOOP[0] = False
        _clear()


def tpu_dsv41_engram_seam_forward(original, engram, *args, **kwargs):
    """AROUND Engram.forward: the gate inside it may defer to the seam."""
    if _PENDING[0] is not None:
        # An earlier Engram's deferred gate was never applied (no
        # with_residual followed): its rows went on ungated. The layer-loop
        # hook clears the slots, so only this forward fails.
        raise RuntimeError("Engram mHC seam: a deferred Engram gate was never applied")
    previous, _CURRENT[0] = _CURRENT[0], engram
    try:
        return original(engram, *args, **kwargs)
    finally:
        _CURRENT[0] = previous
        if _PENDING[0] is None:
            _POST[0] = None


def _on_tpu(t: torch.Tensor) -> bool:
    return t.device.type == "tpu"


def _rows_admitted(rows: int) -> bool:
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.kernels.mhc.shifted_post_pre_rms import (
        is_supported_shape,
    )
    from sglang_tpu.models.deepseek_v41.ops import mhc as seam_ops

    return (
        rows <= tpu_envs.SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM_MAX_ROWS.get()
        and seam_ops._use_shifted_mhc_for_rows(rows)
        and is_supported_shape(seam_ops.seam_rows(rows), 4, 5120)
    )


def _next_hc(layer):
    """The Engram layer's attention hc and its boundary, when the seam can fuse
    into it; else None."""
    from sglang.srt.models import deepseek_v4_mhc as mhc
    from sglang_tpu.models.deepseek_v41.ops.mhc import _PACKED

    hc = getattr(layer, "attn_hc", None)
    if hc is None or getattr(hc.norm, _PACKED, None) is None:
        return None
    boundary = mhc.make_boundary(hc.norm, accepts_mxfp8=False, hc=hc)
    if (
        not boundary.norm_fusable
        or hc.scale.dtype != torch.float32
        or hc.base.dtype != torch.float32
        or (hc.cfg.mult, hc.cfg.hidden) != (4, 5120)
    ):
        return None
    return hc, boundary


def defer_gate(x, kv, weight, eps, clamp_value, input_ids, image_token_id) -> bool:
    """From hooks.tpu_dsv41_engram_gate: keep this gate for the seam and return
    True when it can run there; False leaves the stock gate."""
    engram = _CURRENT[0]
    if engram is None or _NO_DEFER[0] or not _IN_LOOP[0]:
        return False
    owner = getattr(engram, SEAM_LAYER, None)
    layer = None if owner is None else owner()
    if layer is None or _seam_op is None:
        return False
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    rows = int(x.shape[0])
    if (
        not _on_tpu(x)
        or x.dim() != 3
        or tuple(x.shape[1:]) != (4, 5120)
        or x.dtype != torch.bfloat16
        or kv.dtype != torch.bfloat16
        or tuple(kv.shape) != (rows, 5 * 5120)
        or tuple(weight.shape) != (4, 5120)
        or not _rows_admitted(rows)
        or is_batch_invariant_mode_enabled()
        or _next_hc(layer) is None
    ):
        return False
    if input_ids is not None and image_token_id is not None:
        keep = (input_ids == image_token_id).to(torch.float32)
    else:
        keep = torch.zeros((rows,), dtype=torch.float32, device=x.device)
    _PENDING[0] = _Gate(
        x,
        kv.contiguous(),
        weight.float().contiguous(),
        keep,
        layer,
        engram,
        (eps, clamp_value, input_ids, image_token_id),
    )
    return True


_LOGGED: set = set()


def _log(rows: int, mode: str) -> None:
    if torch.compiler.is_dynamo_compiling() or (rows, mode) in _LOGGED:
        return
    _LOGGED.add((rows, mode))
    logger.info("[dsv41] site=mhc_engram_seam used=True mode=%s rows=%d", mode, rows)


def _log_zero_y(rows: int, used: bool) -> None:
    """One line per (rows, used) for SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM_ZERO_Y."""
    if torch.compiler.is_dynamo_compiling() or ("zero_y", rows, used) in _LOGGED:
        return
    _LOGGED.add(("zero_y", rows, used))
    logger.info("[dsv41] site=mhc_engram_seam_zero_y used=%s rows=%d", bool(used), rows)


def _stock_gate(gate: _Gate) -> torch.Tensor:
    """The gate the hook deferred, run as without the seam."""
    from sglang.srt.layers import engram as engram_mod

    eps, clamp_value, input_ids, image_token_id = gate.args
    _NO_DEFER[0] = True
    try:
        return engram_mod.engram_gate(
            gate.x,
            gate.kv,
            gate.engram.q_weight,
            gate.engram.k_weight,
            eps,
            clamp_value,
            input_ids,
            image_token_id,
        )
    finally:
        _NO_DEFER[0] = False


def tpu_dsv41_engram_seam_with_residual(original, state, residual):
    """AROUND HcState.with_residual: apply a deferred Engram gate as the seam."""
    gate, _PENDING[0] = _PENDING[0], None
    if gate is None:
        return original(state, residual)
    record, _POST[0] = _POST[0], None
    if residual is not gate.x:
        # Something between the gate and here replaced the rows (a module
        # forward hook, say): gate the rows actually handed over, stock path.
        return original(state, _stock_gate(gate._replace(x=residual)))
    pre = state.pre
    if pre is None or pre.dtype != torch.float32 or state.streams is not gate.x:
        return original(state, _stock_gate(gate))
    from sglang.srt.models.deepseek_v4_mhc import HcNormed, HcState
    from sglang_tpu.models.deepseek_v41.ops.mhc import _PACKED, gate_params

    hc, boundary = _next_hc(gate.layer)
    scale, base = gate_params(boundary, hc)
    consts = (
        hc.cfg.rms_eps,
        hc.cfg.eps,
        hc.cfg.sinkhorn_iters,
        boundary.norm.variance_epsilon,
        float(gate.args[0]),
        float(gate.args[1]),
    )
    packed = getattr(hc.norm, _PACKED)
    tail = (
        packed,
        scale,
        base,
        pre,
        boundary.norm.weight,
        gate.kv,
        gate.weight,
        gate.keep,
    )
    full = (
        record is not None
        and record.out is gate.x
        and record.y.dtype == record.residual.dtype == torch.bfloat16
        and record.post.dtype == record.comb.dtype == torch.float32
    )
    rows = int(gate.x.shape[0])
    _log(rows, "full" if full else "carried")
    zero_y = False
    if full:
        _, y, residual, post, comb = record
    else:
        # The identity post: R'[j] = 0 * y + R[j] exactly. post and comb derive
        # from pre (finite) rather than being constants.
        residual = gate.x
        zero_y = _zero_y()
        _log_zero_y(rows, zero_y)
        if zero_y:
            # SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM_ZERO_Y: post is zero, so y only
            # needs to be finite; zeros avoid materialising the strided stream-0
            # slice (an as_strided copy).
            y = residual.new_zeros(residual.shape[0], residual.shape[-1])
        else:
            y = residual[:, 0].contiguous()
        post = pre * 0.0
        comb = post.unsqueeze(-1) + torch.eye(
            post.shape[-1], dtype=post.dtype, device=post.device
        )
    outs = _seam_op(y, residual.flatten(1), post, comb, *tail, *consts)
    updated, next_post, next_comb, normalized, next_pre = outs
    return HcState(
        updated.view_as(gate.x),
        pre,
        HcNormed(normalized),
        (next_pre, next_post.squeeze(-1), next_comb),
    )


def _zero_y() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM_ZERO_Y.get())


def hook_specs():
    """Only with SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM; otherwise nothing."""
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_MHC_ENGRAM_SEAM.get():
        return []
    return [
        (
            "sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM.post_load_weights",
            prepare_after_load,
            HookType.AFTER,
        ),
        (
            "sglang.srt.models.deepseek_v4.DeepseekV4Model"
            "._forward_layers_hc_pre_from_prev",
            tpu_dsv41_engram_seam_layer_loop,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.engram.Engram.forward",
            tpu_dsv41_engram_seam_forward,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.deepseek_v4_mhc.HcState.with_residual",
            tpu_dsv41_engram_seam_with_residual,
            HookType.AROUND,
        ),
    ]


def seam_enabled() -> Optional[bool]:
    """Whether the ops are registered (the flag is on and the model is TPU7x)."""
    return _seam_op is not None
