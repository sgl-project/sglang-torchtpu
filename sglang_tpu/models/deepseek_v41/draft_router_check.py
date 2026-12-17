# SPDX-License-Identifier: Apache-2.0
"""Debug check of the matched draft MoE's routing on the served path.

``SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK=<N>`` (dev / parity runs;
0 = off, needs SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED=1). The matched op is a
JAX module exported and run through torch_tpu, whose XLA flags this repo does not
control (e.g. excess precision between BF16 ops). This compares, inside the
served draft forward, the routing the matched op actually ran with the default
path's router run on the same device logits:

- the matched op of each draft layer also returns its top-k ids and combine
  weights (op key field (tile_k1, tile_k2, shards, 1), op name ``_rc``);
- the forward runs ``sglang.srt.layers.moe.topk.biased_topk_impl`` (the module
  attribute, so TPU hooks on it apply, exactly as the DRAFT_FUSED_EP=0 draft
  runs it) on the BF16 logits, rounds its weights to BF16 as
  fp8_moe.apply_tpu_fp8_moe does, and per live row compares the id sets and
  the BF16 weights matched by id; padding rows must route nowhere;
- a row that differs is a true tie when the default router's k-th and
  (k + 1)-th biased scores (its own dtype) are equal, else a mismatch;
- per layer, the first N calls accumulate [calls, rows, exact, ties, mismatch]
  in an int32 device buffer, in the compiled graph. direct_compile copies back
  only KV-pool state, so the buffers are extra state slots of the V4.1 KV pool
  (memory_pool.DSV41TPUTokenToKVPool._state_slots).

Compiles: everything is part of the draft forward's own graph (the op's two
extra outputs, the torch router and the comparison), so the draft warmup that
compiles each draft bucket compiles it; nothing compiles at serving time. The
buffers are attached at preparation, before the KV pool lists its state and
before any compile (attach refuses otherwise).

Host side (AFTER ModelRunner.forward of the draft model's runner only): each
read is one small device-to-host copy of the stacked [layers, 5] buffers, a
sync, at most N reads per rank; after N reads or once every layer has N calls
it logs the summary and never reads again. Lines, one per layer whose count
changed, then one summary:

    [moe] site=dsv41_draft_router_check layer=L rank=R calls=n rows=r exact=e ties=t mismatch=m
    [moe] site=dsv41_draft_router_check_summary rank=R layers=n calls=c rows=r exact=e ties=t mismatch=m

Off (the default), nothing here is imported by the forward, no buffer exists and
the op keys are today's.
"""

from __future__ import annotations

import logging
import re
from types import SimpleNamespace

import torch

from sglang_tpu.envs import envs as tpu_envs

logger = logging.getLogger(__name__)

INDEX_ATTR = "_dsv41_draft_router_check_index"
FIELDS = ("calls", "rows", "exact", "ties", "mismatch")
# One int32 [len(FIELDS)] buffer per checked layer; KV-pool state slots point here.
HOLDER = SimpleNamespace(stats=[])
_LAYERS: list = []  # (layer_id, index into HOLDER.stats)
_STATE = {"rank": 0, "reads": 0, "done": False, "listed": False, "last": {}}
_DRAFT_MODELS: set = set()  # id() of models whose runner the host reads after

LINE_RE = re.compile(
    r"\[moe\] site=dsv41_draft_router_check layer=(?P<layer>\S+) rank=(?P<rank>\d+) "
    r"calls=(?P<calls>\d+) rows=(?P<rows>\d+) exact=(?P<exact>\d+) "
    r"ties=(?P<ties>\d+) mismatch=(?P<mismatch>\d+)$"
)
SUMMARY_RE = re.compile(
    r"\[moe\] site=dsv41_draft_router_check_summary rank=(?P<rank>\d+) "
    r"layers=(?P<layers>\d+) calls=(?P<calls>\d+) rows=(?P<rows>\d+) "
    r"exact=(?P<exact>\d+) ties=(?P<ties>\d+) mismatch=(?P<mismatch>\d+)$"
)


def limit() -> int:
    return max(
        0, int(tpu_envs.SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK.get())
    )


def check_env() -> None:
    """Startup check: the router check exists only on the matched draft MoE."""
    if limit() and not tpu_envs.SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED.get():
        raise ValueError(
            "SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK needs "
            "SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED=1."
        )


def attach(moe: torch.nn.Module, ep_rank: int, device) -> None:
    """Give a prepared matched draft layer its stats buffer (preparation time,
    before the KV pool lists its state and before any compile)."""
    if _STATE["listed"]:
        raise RuntimeError(
            "SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK: a draft layer was "
            "prepared after the KV pool listed its state; the compiled graphs "
            "would not carry its buffer"
        )
    index = len(HOLDER.stats)
    HOLDER.stats.append(torch.zeros(len(FIELDS), dtype=torch.int32).to(device))
    setattr(moe, INDEX_ATTR, index)
    _LAYERS.append((getattr(moe, "layer_id", index), index))
    _STATE["rank"] = int(ep_rank)


def register_model(model: torch.nn.Module) -> None:
    """The draft model whose runner's forwards the host reads after."""
    if any(getattr(m, INDEX_ATTR, None) is not None for m in model.modules()):
        _DRAFT_MODELS.add(id(model))


def state_slots() -> list:
    """Extra (owner, attribute, index) KV-pool state slots: the stats buffers."""
    _STATE["listed"] = True
    return [(HOLDER, "stats", i) for i in range(len(HOLDER.stats))]


def compare(
    gating: torch.Tensor,
    correction_bias: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    *,
    topk: int,
    renormalize: bool,
) -> torch.Tensor:
    """int32 [calls=1, rows, exact, ties, mismatch] of one call. gating f32
    [T, E] (BF16 logits upcast; padding rows all -inf), ids / weights [T, k]
    the matched op's routing (E and 0 where a row routes nowhere)."""
    from sglang.srt.layers.moe import topk as topk_module

    n_experts = gating.shape[-1]
    live = torch.isfinite(gating).any(dim=-1)
    logits = gating.to(torch.bfloat16)
    fb_w, fb_ids = topk_module.biased_topk_impl(
        logits,
        logits,
        correction_bias,
        topk,
        renormalize,
        scoring_func="sqrtsoftplus",
    )
    fb_w = fb_w.to(torch.bfloat16).float()
    fb_sid, fb_order = torch.sort(fb_ids.to(torch.int64), dim=-1)
    m_sid, m_order = torch.sort(ids.to(torch.int64), dim=-1)
    fb_sw = torch.gather(fb_w, 1, fb_order)
    m_sw = torch.gather(weights.float(), 1, m_order)
    same = (fb_sid == m_sid).all(dim=-1) & (fb_sw == m_sw).all(dim=-1)
    exact = live & same
    # The default router's selection scores, in its own dtypes.
    choice = torch.nn.functional.softplus(logits).sqrt() + correction_bias
    top = torch.topk(choice, min(topk + 1, n_experts), dim=-1).values
    if top.shape[-1] > topk:
        tie = top[:, topk - 1] == top[:, topk]
    else:
        tie = torch.zeros_like(live)
    nowhere = ((ids.to(torch.int64) == n_experts) & (weights == 0)).all(dim=-1)
    ties = live & ~exact & tie
    mismatch = (live & ~exact & ~tie) | (~live & ~nowhere)
    one = torch.ones((), dtype=torch.int32, device=gating.device)
    return torch.stack(
        [
            one,
            live.sum().to(torch.int32),
            exact.sum().to(torch.int32),
            ties.sum().to(torch.int32),
            mismatch.sum().to(torch.int32),
        ]
    )


def record(moe, gating, ids, weights) -> None:
    """In the draft forward: accumulate this call's stats while the layer has
    fewer than N calls (the buffer stops at N)."""
    index = getattr(moe, INDEX_ATTR, None)
    if index is None:
        return
    buf = HOLDER.stats[index]
    stats = compare(
        gating,
        moe.gate.e_score_correction_bias,
        ids,
        weights,
        topk=int(moe.config.num_experts_per_tok),
        renormalize=bool(moe.config.norm_topk_prob),
    )
    active = (buf[0] < limit()).to(torch.int32)
    buf.copy_(buf + stats * active)


def _line(layer, rank, values) -> str:
    fields = " ".join(f"{k}={int(v)}" for k, v in zip(FIELDS, values))
    return f"[moe] site=dsv41_draft_router_check layer={layer} rank={rank} {fields}"


def _summary(rank, table) -> str:
    totals = [sum(int(row[i]) for row in table) for i in range(len(FIELDS))]
    fields = " ".join(f"{k}={v}" for k, v in zip(FIELDS, totals))
    return (
        f"[moe] site=dsv41_draft_router_check_summary rank={rank} "
        f"layers={len(table)} {fields}"
    )


def read_and_log() -> None:
    """One small device-to-host read of every layer's stats (a sync); logs the
    layers whose call count moved and, at the end, the summary."""
    if _STATE["done"] or not _LAYERS:
        return
    n = limit()
    _STATE["reads"] += 1
    table = torch.stack([HOLDER.stats[i] for _, i in _LAYERS]).cpu().tolist()
    rank = _STATE["rank"]
    for (layer, _), values in zip(_LAYERS, table):
        if _STATE["last"].get(layer) != values[0]:
            _STATE["last"][layer] = values[0]
            logger.info(_line(layer, rank, values))
    if _STATE["reads"] >= n or all(values[0] >= n for values in table):
        logger.info(_summary(rank, table))
        _STATE["done"] = True


def after_model_forward(result, runner=None, *args, **kwargs):
    """AFTER ModelRunner.forward: read after the draft model's forwards only."""
    if _STATE["done"] or not _LAYERS:
        return result
    if id(getattr(runner, "model", None)) not in _DRAFT_MODELS:
        return result
    read_and_log()
    return result


def hook_specs():
    if not limit():
        return []
    from sglang.srt.plugins.hook_registry import HookType

    return [
        (
            "sglang.srt.model_executor.model_runner.ModelRunner.forward",
            after_model_forward,
            HookType.AFTER,
        )
    ]
