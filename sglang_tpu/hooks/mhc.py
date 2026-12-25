# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash fused mHC site kernel (opt-in).

register_mhc_ops, rehome_mhc_fn_weights, wire_hc_ffn_post_pre, hc_pre, hc_ffn_post_pre, hc_post
  Why: hc_pre / hc_post pick their implementation with in-module aiter and
       TileLang gates and have no backend seam, and the TPU Pallas kernel
       (sglang_tpu.mhc) must stay out of core.
  How: AFTER Glm5NextDecoderLayer.__init__ registers the kernel's custom ops
       before torch.compile traces the model. AFTER
       Glm5NextForConditionalGeneration.load_weights casts hc_attn_fn /
       hc_ffn_fn to bf16 and re-homes them through the host so mhc_site runs
       single-pass bf16 projections without torch_tpu strided relayouts. BEFORE
       MHCState.__init__ hands a Glm5NextDecoderLayer's state its
       hc_ffn_post_pre (which the layer otherwise passes only with the GPU
       cross-layer fusion on) and, on pure PP intra-stage boundaries, its
       cross-layer hc_attn_post_pre seam callback. AROUND
       Glm5NextDecoderLayer._hc_pre, hc_ffn_post_pre and hc_post send the sites
       the kernel supports to it and the rest to the torch path. All pass
       through unless SGLANG_TPU_ENABLE_GLM5_NEXT_FUSED_MHC=1 when the model is
       built.
  Upstream PR or issue: sgl-project/sglang-torchtpu#1470.
  Remove when: the mHC functions dispatch through a backend registry that
       sglang_tpu fills from init_backend().
"""

from __future__ import annotations

from functools import partial
from types import ModuleType
from typing import Any, Callable

# sglang_tpu.mhc once a GLM-5.3-Flash mHC layer was built with the flag set,
# else None: a module global, constant under torch.compile.
_kernel: ModuleType | None = None


def _enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return tpu_envs.SGLANG_TPU_ENABLE_GLM5_NEXT_FUSED_MHC.get()


def enable_pp_intra_stage_mhc_fusion(*args, **kwargs):
    """BEFORE Glm5NextDecoderLayer.__init__ / stage_facts: bind the TPU
    fused-mHC flag predicate on Glm5NextDecoderLayer so core does not import
    sglang_tpu."""
    from sglang.srt.models.glm5_next import Glm5NextDecoderLayer

    if getattr(Glm5NextDecoderLayer, "_pp_intra_stage_mhc_fusion_fn", None) is None:
        Glm5NextDecoderLayer._pp_intra_stage_mhc_fusion_fn = _enabled
    return args, kwargs


def register_mhc_ops(result: None, layer: Any, *args, **kwargs) -> None:
    """AFTER Glm5NextDecoderLayer.__init__: building an op inside the dynamo
    trace fails, so register the kernel's ops before it."""
    global _kernel
    if _kernel is not None or not layer.config.mhc or not _enabled():
        return
    import sglang_tpu.mhc as kernel

    kernel.register_ops()
    _kernel = kernel


def rehome_mhc_fn_weights(result: Any, model: Any, *args, **kwargs) -> Any:
    """AFTER Glm5NextForConditionalGeneration.load_weights: cast hc_attn_fn and
    hc_ffn_fn to bfloat16 and re-home through the host when the fused TPU mHC
    kernel is enabled."""
    if not _enabled():
        return result

    import torch
    from sglang.srt.models.glm5_next import Glm5NextDecoderLayer

    for module in model.modules():
        if not isinstance(module, Glm5NextDecoderLayer):
            continue
        if not getattr(module.config, "mhc", False):
            continue
        for name in ("hc_attn_fn", "hc_ffn_fn"):
            param = getattr(module, name, None)
            if param is None:
                continue
            param.data = (
                param.data.cpu().to(torch.bfloat16).contiguous().to(param.device)
            )
    return result


def _can_pp_intra_stage_fuse(layer: Any) -> bool:
    """Whether cross-layer FFN hc_post -> next attn hc_pre fusion is active for
    PP intra-stage boundaries on this layer."""
    from sglang.srt.models.glm5_next import _can_pp_intra_stage_mhc_fuse

    return _can_pp_intra_stage_mhc_fuse(
        layer.config, is_nextn=getattr(layer, "is_nextn", False)
    )


def _hc_attn_post_pre(
    layer: Any,
    hidden_states,
    residual,
    h_res,
    h_post,
    out_norm_weight,
    out_norm_eps,
):
    """Fused cross-layer FFN hc_post + next layer attn hc_pre (+ input norm).
    With the TPU kernel on, a declined site returns None so MHCState runs the
    unfused hc_post then hc_attn_pre chain."""
    if _kernel is not None:
        return _kernel.hc_post_pre(
            x=hidden_states,
            residual=residual,
            h_post=h_post,
            h_res=h_res,
            hc_fn=layer.hc_attn_fn,
            hc_scale=layer.hc_attn_scale,
            hc_base=layer.hc_attn_base,
            out_norm_weight=out_norm_weight,
            out_norm_eps=out_norm_eps,
            **_site(layer),
        )
    return layer.hc_attn_post_pre(
        hidden_states, residual, h_res, h_post, out_norm_weight, out_norm_eps
    )


def _tp8_ar_eligible() -> bool:
    """Whether TP8 spans the single-host world with no PP, attention DP, or
    attention CP, matching the TP8 hierarchical all-reduce mesh."""
    try:
        import torch.distributed as dist

        from sglang.srt.runtime_context import get_parallel, get_server_args

        if not dist.is_initialized():
            return False
        parallel = get_parallel()
        if (
            parallel.tp_size != 8
            or parallel.pp_size != 1
            or parallel.attn_dp_size != 1
            or parallel.attn_cp_size != 1
        ):
            return False
        if dist.get_world_size() != 8:
            return False
        server_args = get_server_args()
        if server_args is not None and getattr(server_args, "nnodes", 1) != 1:
            return False
        return True
    except Exception:
        return False


def _hc_ar_ffn_post_pre_for_layer(
    layer: Any,
    *,
    hidden_states,
    residual,
    h_res,
    h_post,
    out_norm_weight,
    out_norm_eps,
):
    if _kernel is None:
        return None
    return _kernel.hc_ar_post_pre(
        x=hidden_states,
        residual=residual,
        h_post=h_post,
        h_res=h_res,
        hc_fn=layer.hc_ffn_fn,
        hc_scale=layer.hc_ffn_scale,
        hc_base=layer.hc_ffn_base,
        out_norm_weight=out_norm_weight,
        out_norm_eps=out_norm_eps,
        **_site(layer),
    )


def _hc_ar_post_for_layer(layer: Any, hidden_states, residual, h_res, h_post):
    if _kernel is None:
        return None
    return _kernel.hc_ar_post(
        x=hidden_states,
        residual=residual,
        h_post=h_post,
        h_res=h_res,
        hc_mult=layer.config.hc_mult,
    )


def wire_hc_ffn_post_pre(state: Any, *args, **kwargs):
    """BEFORE MHCState.__init__: give a GLM-5.3-Flash layer's state the fused
    post + pre callbacks (intra-layer FFN, plus cross-layer attention on pure
    PP intra-stage boundaries, plus on single-host TP8 without PP/DP/CP the
    fused TP8 all-reduce + post_pre / post callables, which the kernel takes
    only for small decode payloads), which decline what the kernel does not
    take."""
    from sglang.srt.models.glm5_next import Glm5NextDecoderLayer

    layer = getattr(kwargs.get("hc_ffn_pre"), "__self__", None)
    if isinstance(layer, Glm5NextDecoderLayer) and _enabled():
        if kwargs.get("hc_ffn_post_pre") is None:
            kwargs["hc_ffn_post_pre"] = layer.hc_ffn_post_pre
        if kwargs.get("hc_attn_post_pre") is None and _can_pp_intra_stage_fuse(layer):
            kwargs["hc_attn_post_pre"] = partial(_hc_attn_post_pre, layer)
        if _tp8_ar_eligible():
            if kwargs.get("hc_ar_ffn_post_pre") is None:
                kwargs["hc_ar_ffn_post_pre"] = partial(
                    _hc_ar_ffn_post_pre_for_layer, layer
                )
            if kwargs.get("hc_ar_post") is None:
                kwargs["hc_ar_post"] = partial(_hc_ar_post_for_layer, layer)
    return (state, *args), kwargs


def _site(layer: Any) -> dict:
    from sglang.srt.models.glm5_next import _MHC_POST_MULT_VALUE

    config = layer.config
    return dict(
        hc_mult=config.hc_mult,
        rms_eps=config.rms_norm_eps,
        hc_eps=config.hc_eps,
        sinkhorn_iters=config.hc_sinkhorn_iters,
        post_mult_value=_MHC_POST_MULT_VALUE,
    )


def hc_pre(
    original: Callable,
    self,
    hc_fn,
    hc_scale,
    hc_base,
    hidden_states,
    out_norm_weight,
    out_norm_eps,
):
    """AROUND Glm5NextDecoderLayer._hc_pre."""
    if _kernel is not None:
        out = _kernel.hc_pre(
            x=hidden_states,
            hc_fn=hc_fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            hc_norm_weight=None,
            out_norm_weight=out_norm_weight,
            out_norm_eps=out_norm_eps,
            **_site(self),
        )
        if out is not None:
            return out
    return original(
        self, hc_fn, hc_scale, hc_base, hidden_states, out_norm_weight, out_norm_eps
    )


def hc_ffn_post_pre(
    original: Callable,
    self,
    hidden_states,
    residual,
    h_res,
    h_post,
    out_norm_weight,
    out_norm_eps,
):
    """AROUND Glm5NextDecoderLayer.hc_ffn_post_pre. With the kernel on, a site
    it declines returns None and MHCState runs hc_post then hc_ffn_pre, as with
    the fusion off; the original's fused paths are GPU-only."""
    if _kernel is not None:
        return _kernel.hc_post_pre(
            x=hidden_states,
            residual=residual,
            h_post=h_post,
            h_res=h_res,
            hc_fn=self.hc_ffn_fn,
            hc_scale=self.hc_ffn_scale,
            hc_base=self.hc_ffn_base,
            out_norm_weight=out_norm_weight,
            out_norm_eps=out_norm_eps,
            **_site(self),
        )
    return original(
        self, hidden_states, residual, h_res, h_post, out_norm_weight, out_norm_eps
    )


def hc_post(original: Callable, self, hidden_states, residual, h_res, h_post):
    """AROUND Glm5NextDecoderLayer.hc_post."""
    if _kernel is not None:
        out = _kernel.hc_post(
            x=hidden_states,
            residual=residual,
            h_post=h_post,
            h_res=h_res,
            hc_mult=self.config.hc_mult,
        )
        if out is not None:
            return out
    return original(self, hidden_states, residual, h_res, h_post)
