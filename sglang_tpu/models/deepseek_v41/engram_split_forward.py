# SPDX-License-Identifier: Apache-2.0
"""The two traced halves of the DeepSeek-V4.1 split target forward
(SGLANG_TPU_DSV41_ENGRAM_SPLIT, plan in ``engram_split``).

- ``head_forward``: the language-model prologue (embedding, mHC broadcast,
  DP-global ids) and layers ``[0, split)``; returns the mHC carry
  ``(residual, pre)`` only, with no norm, logits or DSpark aux.
- ``tail_forward``: the causal-LM forward unchanged, with ``start_layer`` set to
  ``split`` and the layer loop resumed from the head's carry through the core
  seam ``DeepseekV4Model._forward_layers_hc_pre_from_prev(initial_state=)``
  (a5de695857). Its outputs (logits input, pre-head, DSpark aux) are the whole
  forward's.

Both only run while the direct tracer traces them: every model attribute they
change is set inside the trace and restored in a ``finally``, so the other
stage's trace (and serving, which runs executables, not this Python) never
sees it.

The tail re-runs the prologue (embedding, ``hc_broadcast``, the DP-global id
gather). Its embedding is unread (the loop starts from the carry) and lowering
drops it; the DP-global gather is a collective, which every rank reaches since
every rank (IDLE included) runs both programs.
TODO(engram-split): pass input_ids_global from the head instead of gathering
twice.
"""

from __future__ import annotations

from typing import Any, Optional

import torch

_LOOP = "_forward_layers_hc_pre_from_prev"


def _inner(lm):
    return getattr(lm, "model", lm)


def head_forward(
    lm,
    split_layer: int,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    forward_batch: Any,
    input_embeds: Optional[torch.Tensor] = None,
    pp_proxy_tensors: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Layers ``[0, split_layer)`` of ``lm`` (a DeepseekV4ForCausalLM): the mHC
    carry ``(residual, pre)`` the tail resumes from."""
    from sglang.kernels.ops.layernorm.mhc import hc_broadcast
    from sglang.srt.layers.dp_attention import (
        dp_gather_replicate,
        get_global_dp_buffer_len,
    )
    from sglang.srt.layers.moe import get_moe_a2a_backend
    from sglang.srt.runtime_context import get_parallel

    assert pp_proxy_tensors is None, "the split forward runs without PP"
    model = _inner(lm)
    late = model.late_layer_start
    # engram_split.plan_split refuses a decoder replay tail starting in the head:
    # the head carries every row, so it runs with no late-layer tail at all.
    assert late is None or late >= split_layer, (late, split_layer)
    assert all(i >= split_layer for i in (model.dspark_layers_to_capture or ())), (
        "DSpark capture layers must be in the tail"
    )
    input_ids, input_embeds = lm.prepare_language_model_inputs(
        input_ids, forward_batch, input_embeds
    )
    # As DeepseekV4Model._forward_impl (first PP rank, no PP).
    hidden_states = (
        model.embed_tokens(input_ids) if input_embeds is None else input_embeds
    )
    hidden_states = hc_broadcast(hidden_states, model.hc_mult)
    if get_parallel().attn_dp_size > 1 and get_moe_a2a_backend().is_none():
        # A collective: every rank runs the head (IDLE ranks included).
        input_ids_global = torch.empty(
            (get_global_dp_buffer_len(), 1),
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        dp_gather_replicate(input_ids_global, input_ids[:, None].clone(), forward_batch)
        input_ids_global = input_ids_global.squeeze(-1)
    else:
        input_ids_global = getattr(forward_batch, "input_ids_global", input_ids)
    for attr in ("freqs_cis_c4", "freqs_cis_c128"):
        if hasattr(forward_batch, attr):
            delattr(forward_batch, attr)

    saved = (model.end_layer, model.late_layer_start, model.decoder_replay_tail)
    model.end_layer = split_layer
    model.late_layer_start = None
    model.decoder_replay_tail = None
    try:
        residual, pre, tail = getattr(model, _LOOP)(
            positions,
            hidden_states,
            forward_batch,
            input_ids,
            input_ids_global,
            False,
            None,
        )
    finally:
        model.end_layer, model.late_layer_start, model.decoder_replay_tail = saved
    assert tail is None
    assert pre is not None, "the head ended with no pre-mix (no layer ran)"
    return residual, pre


def tail_forward(
    forward,
    lm,
    split_layer: int,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    forward_batch: Any,
    *args: Any,
    split_carry: tuple[torch.Tensor, torch.Tensor],
    **kwargs: Any,
) -> Any:
    """``forward`` (the causal-LM forward the policy compiles) over layers
    ``[split_layer, n)``, resumed from the head's ``split_carry``."""
    from sglang.srt.models import deepseek_v4_mhc as mhc

    model = _inner(lm)
    residual, pre = split_carry
    bound = getattr(type(model), _LOOP).__get__(model)

    def resumed(*loop_args, **loop_kwargs):
        loop_kwargs["initial_state"] = mhc.HcState(residual, pre)
        return bound(*loop_args, **loop_kwargs)

    start = model.start_layer
    model.start_layer = split_layer
    # An instance attribute shadows the (hooked) class method for this trace only.
    model.__dict__[_LOOP] = resumed
    try:
        return forward(input_ids, positions, forward_batch, *args, **kwargs)
    finally:
        model.__dict__.pop(_LOOP, None)
        model.start_layer = start
