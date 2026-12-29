# SPDX-License-Identifier: Apache-2.0
"""Device ops for the request features of TpuSpecWorker's verify and prefill sampling.

Every op takes rows at the batch bucket ([pbs * width, V] logits, [pbs] request
rows), so the owning worker warms one program per (bucket, width) and serving
never compiles. width is the verify width (draft count plus one), 1 for prefill.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from sglang.srt.compilation.compiled_op import compiled_op
from sglang_tpu.top_k import tpu_top_k

# Top logprobs are taken at this width and cut to each request's count on the host,
# so requests asking up to it (the OpenAI API maximum is 20) share one program.
TOP_LOGPROBS_WIDTH = 20


class VerifyLogitModifiers(NamedTuple):
    """Per-request [pbs, V] logit transforms, in the sampler's order.

    A NamedTuple, because it is an argument of the compiled op.
    """

    additive: torch.Tensor | None = None
    scaling: torch.Tensor | None = None
    logit_bias: torch.Tensor | None = None


@compiled_op()
def apply_logit_modifiers(
    logits: torch.Tensor, modifiers: VerifyLogitModifiers, width: int
) -> torch.Tensor:
    """logits [pbs * width, V] with each request's modifier rows on its width rows.

    Penalties add the additive snapshot, then scale by the repetition snapshot
    (core's apply_scaling_penalties); the bias is added last. Modifiers may cover
    fewer requests than logits rows (a prefill uploads its batch bucket, not the
    extend cap): the rest, like padded requests, are left as they are.
    """
    rows, vocab = logits.shape
    out = logits.reshape(rows // width, width, vocab)
    if modifiers.additive is not None:
        out = out + _cover(modifiers.additive, out, 0.0)
    if modifiers.scaling is not None:
        scale = _cover(modifiers.scaling, out, 1.0)
        out = torch.where(out < 0, out * scale, out / scale)
    if modifiers.logit_bias is not None:
        out = out + _cover(modifiers.logit_bias, out, 0.0)
    return out.reshape(rows, vocab)


def _cover(rows: torch.Tensor, out: torch.Tensor, fill: float) -> torch.Tensor:
    """[requests, 1, V] modifier rows for out's requests, neutral past the given ones."""
    requests, _, vocab = out.shape
    value = rows[:, :vocab].to(out.dtype)
    if value.shape[0] < requests:
        value = torch.nn.functional.pad(
            value, (0, 0, 0, requests - value.shape[0]), value=fill
        )
    return value[:, None, :]


@compiled_op()
def apply_token_bitmask(logits: torch.Tensor, bitmask: torch.Tensor) -> torch.Tensor:
    """logits with -inf where a packed int32 grammar bitmask clears a token's bit.

    xgrammar's apply_token_bitmask_inplace rule: bit j of word w allows token
    32 * w + j, and columns past the bitmask keep their logits. Plain ops, so the
    worker warms it per bucket; the grammar backends' own TPU apply is a
    torch.compile kernel that nothing warms.
    """
    num_words = bitmask.shape[-1]
    width = min(logits.shape[-1], 32 * num_words)
    shifts = torch.arange(32, dtype=torch.int32, device=bitmask.device)
    allowed = ((bitmask[:, :, None] >> shifts) & 1).reshape(-1, 32 * num_words)
    masked = torch.where(allowed[:, :width] != 0, logits[:, :width], float("-inf"))
    if width == logits.shape[-1]:
        return masked
    return torch.cat([masked, logits[:, width:]], dim=-1)


@compiled_op()
def row_logprobs(
    logits: torch.Tensor, temperatures: torch.Tensor, width: int
) -> torch.Tensor:
    """[pbs * width, V] logprobs at each request's temperature (the sampler's rule)."""
    temps = temperatures.view(-1).float().repeat_interleave(width)[:, None]
    logprobs = torch.log_softmax(logits.float() / temps, dim=-1)
    return logprobs.clamp_min(torch.finfo(logprobs.dtype).min)


@compiled_op()
def token_logprobs(logprobs: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """The logprob of each token, shaped like tokens.

    tokens are [pbs, width] committed verify rows (row i * width + j of logprobs
    for tokens[i, j]) or [rows] prefill samples, which index the first rows of a
    prefill's whole-buffer logprobs. A -1 past a request's accept length is
    gathered at token 0, a value the scheduler drops.
    """
    index = tokens.reshape(-1, 1).clamp_min(0).to(torch.int64)
    return logprobs[: index.shape[0]].gather(1, index).view(tokens.shape)


@compiled_op()
def top_logprobs(logprobs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[rows, TOP_LOGPROBS_WIDTH] top logprobs and their token ids, descending."""
    if logprobs.device.type == "tpu":
        # torch_tpu lowers aten::topk to a full sort; tpu_top_k is XLA's TopK.
        values, ids = tpu_top_k(logprobs, TOP_LOGPROBS_WIDTH)
    else:
        values, ids = torch.topk(logprobs, TOP_LOGPROBS_WIDTH, dim=-1)
    return values, ids.to(torch.int64)
