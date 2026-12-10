"""DeepSeek-V4.1 forward run as two programs, a head and a tail, cut before one
decoder layer (SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT), without changing core.

The cut sits before an Engram layer, where the mHC state crossing it is exactly
the residual and ``pre``. ``compile_policy`` sets ``model.layer_split`` (a
``LayerSplit``) around each program's forward; core's layer loop is unchanged
and the plugin hooks around it run part of it:

- head: embed through layer ``cut - 1``. The loop runs with ``end_layer = cut``
  (the decoder-replay tail is not planned), then the carry (residual, pre, the
  DP-gathered ids, the DSpark captures so far) goes to the fixed-size buffers
  and ``SplitHeadDone`` ends the forward; the caller returns its small output.
- tail: layers ``cut`` onward from the carry. Before the loop, core's
  _forward_impl takes this batch's carry rows as ``input_embeds`` (no embedding
  lookup; the broadcast of them is unread) and its DP ids gather is skipped
  (``tail_prelude``, ``skip_ids_gather_in_tail``): the tail reads the carried
  ids, as the head gathered them. The loop runs with ``start_layer = cut - 1``
  and layer ``cut - 1`` replaced by the carry: its forward returns
  ``HcState(residual, pre)`` without running, and it captures nothing (the
  head did).
"""

from __future__ import annotations

import contextvars
import dataclasses
from typing import Optional

import torch


class SplitHeadDone(Exception):
    """Raised by the head's layer loop once the carry is stored: the head
    program's forward ends there, before the final norm and the logits."""

    def __init__(self, output):
        super().__init__("LayerSplit head done")
        self.output = output


@dataclasses.dataclass
class LayerSplit:
    """Run part of the decoder stack, cut before decoder layer ``layer``.

    ``phase="head"``: embed through layer ``layer - 1``; the carry
    ``{"residual", "pre", "input_ids_global", "aux"}`` is the result.
    ``phase="tail"``: layers ``layer`` onward from ``carry``, through the logits."""

    phase: str
    layer: int
    carry: Optional[dict] = None
    # Fixed-size buffers ({"residual", "pre", "input_ids_global", "aux": [...]}, rows
    # >= the batch) the head writes and the tail reads, instead of a returned carry:
    # the backend keeps them in donated state so the two programs need not exchange
    # outputs (each traces on its own). None: the head returns the carry.
    buffers: Optional[dict] = None

    def carry_in(self, num_tokens: int, aux_rows: Optional[int] = None) -> dict:
        """The tail's carry: ``carry``, or this batch's rows of ``buffers``. The
        head's captures have ``aux_rows`` rows (the late-layer tail's rows when one
        narrows them, else ``num_tokens``)."""
        if self.buffers is None:
            return self.carry
        b = self.buffers
        aux_rows = num_tokens if aux_rows is None else aux_rows
        return {
            "residual": b["residual"][:num_tokens],
            "pre": b["pre"][:num_tokens],
            "input_ids_global": b.get("input_ids_global"),
            "aux": [a[:aux_rows] for a in b.get("aux", ())],
        }

    def store(self, carry: dict) -> None:
        """The head's carry into ``buffers`` (same dtypes: no silent cast)."""
        b = self.buffers
        for key in ("residual", "pre"):
            src, dst = carry[key], b[key]
            if src.dtype != dst.dtype or src.shape[1:] != dst.shape[1:]:
                raise ValueError(
                    f"LayerSplit buffer {key!r} is {tuple(dst.shape)} {dst.dtype}, "
                    f"the carry {tuple(src.shape)} {src.dtype}"
                )
            if src.shape[0] > dst.shape[0]:
                raise ValueError(f"LayerSplit buffer {key!r} has {dst.shape[0]} rows")
            dst[: src.shape[0]].copy_(src)
        ids = carry.get("input_ids_global")
        if ids is not None:
            # Token ids are kept as int32 (exact below 2**31); the tail casts back.
            dst = b.get("input_ids_global")
            if (
                dst is None
                or ids.dim() != 1
                or dst.dim() != 1
                or dst.dtype != torch.int32
                or ids.dtype not in (torch.int32, torch.int64)
                or ids.shape[0] > dst.shape[0]
            ):
                raise ValueError(
                    "LayerSplit buffer 'input_ids_global' is "
                    f"{None if dst is None else (tuple(dst.shape), dst.dtype)}, "
                    f"the carry {tuple(ids.shape)} {ids.dtype}"
                )
            dst[: ids.shape[0]].copy_(ids.to(torch.int32))
        # A forward without DSpark capture writes no captures into the buffers.
        if carry["aux"]:
            for src, dst in zip(carry["aux"], b.get("aux", ()), strict=True):
                if src.dtype != dst.dtype or src.shape[1:] != dst.shape[1:]:
                    raise ValueError(
                        f"LayerSplit aux buffer is {tuple(dst.shape)} {dst.dtype}, "
                        f"the capture {tuple(src.shape)} {src.dtype}"
                    )
                if src.shape[0] > dst.shape[0]:
                    raise ValueError(f"LayerSplit aux buffer has {dst.shape[0]} rows")
                dst[: src.shape[0]].copy_(src)


def check(model, split: LayerSplit) -> None:
    """A split forward is wired for the pre-from-prev hc scheme on one PP rank,
    cut before an Engram layer whose predecessor has none, ahead of the
    late-layer tail."""
    if split.phase not in ("head", "tail"):
        raise ValueError(f"LayerSplit phase {split.phase!r}")
    if not getattr(model, "hc_pre_from_prev_sublayer", False):
        raise NotImplementedError("LayerSplit needs the pre-from-prev hc path")
    if model.pp_group.world_size != 1:
        raise NotImplementedError("LayerSplit with pipeline parallelism")
    if not model.start_layer < split.layer < model.end_layer:
        raise ValueError(f"LayerSplit layer {split.layer} outside the stack")
    if model.layers[split.layer].engram is None:
        raise ValueError("LayerSplit must cut before an Engram layer")
    if model.layers[split.layer - 1].engram is not None:
        # The tail stands the carry in for layer ``cut - 1``; its Engram would run.
        raise ValueError("LayerSplit needs a layer without Engram before the cut")
    late = getattr(model, "late_layer_start", None)
    if late is not None and late < split.layer:
        raise ValueError("LayerSplit must cut ahead of the late-layer tail")
    if split.phase == "tail" and split.carry is None and split.buffers is None:
        raise ValueError("LayerSplit tail needs the head's carry")


def captured(packer) -> list[torch.Tensor]:
    """The DSpark captures written so far, each a view of the packed buffer."""
    if packer is None or packer._feature_size is None:
        return []
    fs = packer._feature_size
    return [packer._buffer[..., i * fs : (i + 1) * fs] for i in range(packer._idx)]


# True from the tail's model forward until its layer loop starts (tail_prelude).
_TAIL_PRELUDE: contextvars.ContextVar = contextvars.ContextVar(
    "tpu_dsv41_layer_split_tail_prelude", default=False
)
# (layer module, HcState) the tail's stand-in layer returns; set for one tail loop.
_STAND_IN: contextvars.ContextVar = contextvars.ContextVar(
    "tpu_dsv41_layer_split_stand_in", default=None
)


def run_head(
    original,
    model,
    split: LayerSplit,
    positions,
    hidden_states,
    forward_batch,
    input_ids,
    input_ids_global,
    capture_dspark,
    dspark_aux_hidden_states,
):
    """The head's layer loop: core's loop through layer ``cut - 1``, then the carry.
    Raises SplitHeadDone with the forward's output."""
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend
    from sglang.srt.runtime_context import get_parallel

    check(model, split)
    end, replay = model.end_layer, model.decoder_replay_tail
    # The head stops before the late layers: the decoder-replay tail is not planned.
    model.end_layer, model.decoder_replay_tail = split.layer, None
    try:
        residual, pre, _ = original(
            model,
            positions,
            hidden_states,
            forward_batch,
            input_ids,
            input_ids_global,
            capture_dspark,
            dspark_aux_hidden_states,
        )
    finally:
        model.end_layer, model.decoder_replay_tail = end, replay
    carry = {
        "residual": residual,
        "pre": pre,
        # Carried only when gathered in _forward_impl; otherwise it is an input the
        # tail reads the same way (never return an input as an output).
        "input_ids_global": (
            input_ids_global
            if get_parallel().attn_dp_size > 1 and get_moe_a2a_backend().is_none()
            else None
        ),
        "aux": captured(dspark_aux_hidden_states) if capture_dspark else [],
    }
    if split.buffers is None:
        raise SplitHeadDone(carry)
    split.store(carry)
    # The carry stays in the donated buffers; a small fresh tensor is the plain
    # program output.
    raise SplitHeadDone(input_ids.new_zeros((1,)))


def run_tail(
    run,
    model,
    split: LayerSplit,
    positions,
    hidden_states,
    forward_batch,
    input_ids,
    input_ids_global,
    capture_dspark,
    dspark_aux_hidden_states,
):
    """The tail's layer loop: ``run`` (core's loop behind the bucket-0 skip) from
    layer ``cut - 1``, which stands in the carry."""
    from sglang.srt.layers.dp_attention import get_global_dp_buffer_len
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.models.deepseek_v4_mhc import HcState

    check(model, split)
    _TAIL_PRELUDE.set(False)  # the loop's own gathers (late-layer ids) run
    aux_rows = None
    if (
        split.buffers is not None
        and model.late_layer_start is not None
        and forward_batch.forward_mode.is_extend_without_speculative()
    ):
        # Captures before the late-layer tail are narrowed to its rows.
        view = get_attn_backend().tail_forward_metadata
        late_tail = None if view is None else view.late_layer_tail
        if late_tail is not None:
            aux_rows = late_tail.token_indices.shape[0]
    carry = split.carry_in(input_ids.shape[0], aux_rows)
    if carry.get("input_ids_global") is not None:
        input_ids_global = carry["input_ids_global"]
        if split.buffers is not None:
            # A fixed-size int32 buffer: this step's gathered length and dtype.
            input_ids_global = input_ids_global[: get_global_dp_buffer_len()].to(
                input_ids.dtype
            )
    if capture_dspark:
        dspark_aux_hidden_states.extend(carry["aux"])
    stand_in = split.layer - 1
    state = HcState(carry["residual"], carry["pre"])
    token = _STAND_IN.set((model.layers[stand_in], state))
    start, capture_layers = model.start_layer, model.dspark_layers_to_capture
    try:
        model.start_layer = stand_in
        if capture_layers is not None and stand_in in capture_layers:
            # The head captured layer ``cut - 1`` (it is in the carry).
            model.dspark_layers_to_capture = [
                i for i in capture_layers if i != stand_in
            ]
        out = run(
            model,
            positions,
            carry["residual"],
            forward_batch,
            input_ids,
            input_ids_global,
            capture_dspark,
            dspark_aux_hidden_states,
        )
        if _STAND_IN.get() is not None:
            # Layer cut - 1 ran instead of standing in the carry.
            raise RuntimeError("LayerSplit tail: the stand-in layer did not run")
        return out
    finally:
        _STAND_IN.reset(token)
        model.start_layer, model.dspark_layers_to_capture = start, capture_layers


def stand_in_carry(original, layer, *args, **kwargs):
    """AROUND NonCudaDecoderMixin.forward_hc_pre_from_prev: in a tail loop, layer
    ``cut - 1`` returns the head's carry state instead of running."""
    stand_in = _STAND_IN.get()
    if stand_in is not None and layer is stand_in[0]:
        _STAND_IN.set(None)
        return stand_in[1]
    return original(layer, *args, **kwargs)


def tail_prelude(original, model, input_ids, positions, forward_batch, *args, **kwargs):
    """The tail's DeepseekV4Model.forward (called by decoder_replay's AROUND on it):
    this batch's carry rows as ``input_embeds``, so _forward_impl looks nothing
    up, and the DP ids gather skipped until the layer loop starts."""
    split = model.layer_split
    if args:
        input_embeds, args = args[0], args[1:]
    else:
        input_embeds = kwargs.pop("input_embeds", None)
    if input_embeds is None:
        rows = input_ids.shape[0]
        residual = (
            split.carry["residual"]
            if split.buffers is None
            else split.buffers["residual"][:rows]
        )
        input_embeds = residual[:, 0]
    token = _TAIL_PRELUDE.set(True)
    try:
        return original(
            model, input_ids, positions, forward_batch, input_embeds, *args, **kwargs
        )
    finally:
        _TAIL_PRELUDE.reset(token)


def skip_ids_gather_in_tail(original, *args, **kwargs):
    """AROUND deepseek_v4.dp_gather_replicate: in the tail before its layer loop,
    the DP ids gather of _forward_impl is not issued; run_tail reads the carried
    ids instead (the collective would otherwise stay in the tail program)."""
    if _TAIL_PRELUDE.get():
        return None
    return original(*args, **kwargs)


def hook_specs():
    """Only with SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT=1; otherwise nothing is
    registered (decoder_replay.skip_empty_decoder dispatches on
    ``model.layer_split``, which only compile_policy's split programs set)."""
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT.get():
        return []
    return [
        (
            "sglang.srt.models.deepseek_v4_platform_stage.NonCudaDecoderMixin"
            ".forward_hc_pre_from_prev",
            stand_in_carry,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.deepseek_v4.dp_gather_replicate",
            skip_ids_gather_in_tail,
            HookType.AROUND,
        ),
    ]
