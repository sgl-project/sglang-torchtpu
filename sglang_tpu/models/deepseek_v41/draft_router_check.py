# SPDX-License-Identifier: Apache-2.0
"""Debug check of the matched draft MoE's routing on the served path.

``SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK=<N>`` (dev / parity runs;
0 = off, needs SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED=1). The matched op is a
JAX module exported and run through torch_tpu, whose XLA flags this repo does not
control. This compares, inside the served draft forward, the routing the matched
op actually ran with the default path's router on the same device logits:

- the matched op of each draft layer also returns its top-k ids and combine
  weights for every op row, push padding included (op key field (tile_k1,
  tile_k2, shards, 1), op name ``_rc``, a three-tensor custom-op schema);
- the forward runs ``sglang.srt.layers.moe.topk.biased_topk_impl`` (the module
  attribute, so TPU hooks on it apply, as the DRAFT_FUSED_EP=0 draft runs it) on
  the layer's unmasked BF16 logits; live rows come from the forward's device
  ``num_real`` count, not from the masked logits;
- a live row is EXACT when its id set equals the default router's and its BF16
  weights, matched by id, are the default router's BF16 weights;
- else a TIE only under the strict rule: k unique valid ids, every expert scored
  strictly above the default router's k-th biased score selected, the others
  exactly at that score, and all k BF16 weights equal the default formula
  recomputed for that set (a bias tie between experts of different unbiased
  scores changes the renormalization), normalized or not as the layer's TopK
  is configured; anything else is a MISMATCH;
- a non-live row (padding, push padding) must carry the sentinel id E and +0
  weights (bit pattern 0; -0 is a MISMATCH), else it is a MISMATCH;
- one int32 [layers, 5] tensor accumulates [calls, rows, exact, ties, mismatch]
  per layer for its first N calls, in the compiled graph. direct_compile copies
  back only KV-pool state, so the tensor is a state slot of the DRAFT's V4.1 KV
  pool only (bind_pool; a target + draft program must not donate it twice).

Compiles: all of it is part of the draft forward's own graph, so the draft
warmups compile it. The warmups also run it, so the counters are re-armed
(replaced by a fresh zero tensor, a host-to-device copy) after every
WarmupQueue.wait and after Scheduler.init_all_cuda_graphs, where the
synchronous (SGLANG_DIRECT_COMPILE_ASYNC=0) and asynchronous warmups both end:
only served forwards count. The draft pool is bound when the draft worker
allocates it (TpuDraftWorker.alloc_memory_pool); with the check off nothing is
touched.

Host side (AFTER ModelRunner.forward of the draft model's runner only): each
read is one device-to-host copy of the [layers, 5] tensor (a sync), at most N
reads per rank; after N reads or once every layer has N calls it logs the
summary and stops reading. Lines, one per layer whose count changed, then one
summary:

    [moe] site=dsv41_draft_router_check layer=L rank=R calls=n rows=r exact=e ties=t mismatch=m
    [moe] site=dsv41_draft_router_check_summary rank=R layers=n calls=c rows=r exact=e ties=t mismatch=m

Needs --skip-server-warmup and no --warmups (checked when the draft worker
starts): the HTTP server's startup and custom warmup requests run the served
path and would otherwise count.

Off (the default), no buffer exists, no pool lists it, the op keys and outputs
are today's, and no draft module is scanned.
"""

from __future__ import annotations

import logging
import re
from types import SimpleNamespace

import torch

from sglang_tpu.envs import envs as tpu_envs

logger = logging.getLogger(__name__)

INDEX_ATTR = "_dsv41_draft_router_check_index"
POOL_ATTR = "_dsv41_draft_router_check_pool"
FIELDS = ("calls", "rows", "exact", "ties", "mismatch")
# stats: int32 [layers, len(FIELDS)] on the device; the draft pool's state slot.
HOLDER = SimpleNamespace(stats=None)
_LAYERS: list = []  # layer_id of each row of HOLDER.stats
_STATE = {
    "rank": 0,
    "reads": 0,
    "done": False,
    "listed": False,
    "last": {},
    "device": None,
}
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


def check_server_args(server_args) -> None:
    """Startup check (draft worker, scheduler process): the HTTP server's startup
    warmup sends a generate request through the served speculative path before
    the server is ready, which the scheduler cannot tell from a served request,
    so it would count toward the first N calls. Custom --warmups send generate
    requests before ready too. The check needs --skip-server-warmup and no
    --warmups."""
    if not limit():
        return
    if not getattr(server_args, "skip_server_warmup", False):
        raise ValueError(
            "SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK needs "
            "--skip-server-warmup: the server's startup warmup request would "
            "count toward the checked calls."
        )
    if getattr(server_args, "warmups", None):
        raise ValueError(
            "SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK refuses "
            f"--warmups={server_args.warmups}: the custom warmup requests would "
            "count toward the checked calls."
        )


def _zeros():
    rows = max(1, len(_LAYERS))
    return torch.zeros(rows, len(FIELDS), dtype=torch.int32).to(_STATE["device"])


def attach(moe: torch.nn.Module, ep_rank: int, device) -> None:
    """Give a prepared matched draft layer its stats row (preparation time,
    before the draft pool lists its state and before any compile)."""
    if _STATE["listed"]:
        raise RuntimeError(
            "SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_ROUTER_CHECK: a draft layer was "
            "prepared after the draft KV pool listed its state; the compiled graphs "
            "would not carry its counters"
        )
    setattr(moe, INDEX_ATTR, len(_LAYERS))
    _LAYERS.append(getattr(moe, "layer_id", len(_LAYERS)))
    _STATE["rank"] = int(ep_rank)
    _STATE["device"] = device
    HOLDER.stats = _zeros()


def register_model(model: torch.nn.Module) -> None:
    """The draft model whose runner's forwards the host reads after."""
    if any(getattr(m, INDEX_ATTR, None) is not None for m in model.modules()):
        _DRAFT_MODELS.add(id(model))


def bind_pool(pool) -> None:
    """Make ``pool`` (the draft model runner's KV pool) carry the counters as a
    state slot. Only this pool lists them, so a program joining the target's
    and the draft's pools donates them once."""
    if limit() and _LAYERS:
        setattr(pool, POOL_ATTR, True)


def state_slots(pool) -> list:
    """Extra (owner, attribute, index) KV-pool state slots of ``pool``: the
    counters, for the bound draft pool only."""
    if not getattr(pool, POOL_ATTR, False) or HOLDER.stats is None:
        return []
    _STATE["listed"] = True
    return [(HOLDER, "stats", None)]


def arm(*_args, **_kwargs) -> None:
    """After warmups ran the compiled draft forwards: start counting from zero
    (a fresh tensor; the pool reads the slot on every forward)."""
    if HOLDER.stats is None:
        return
    HOLDER.stats = _zeros()
    _STATE.update(reads=0, done=False, last={})


def compare(
    logits: torch.Tensor,
    correction_bias: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    live: torch.Tensor,
    *,
    topk: int,
    renormalize: bool,
) -> torch.Tensor:
    """int32 [calls=1, rows, exact, ties, mismatch] of one call. logits f32 [T, E]
    (the layer's unmasked BF16 logits upcast; rows past the forward's rows -inf),
    ids / weights [T, k] the matched op's routing for every op row, live [T] bool
    from the device row count."""
    from sglang.srt.layers.moe import topk as topk_module

    n_experts = logits.shape[-1]
    bf16_logits = logits.to(torch.bfloat16)
    fb_w, fb_ids = topk_module.biased_topk_impl(
        bf16_logits,
        bf16_logits,
        correction_bias,
        topk,
        renormalize,
        scoring_func="sqrtsoftplus",
    )
    fb_w = fb_w.to(torch.bfloat16).float()
    ids = ids.to(torch.int64)
    weights = weights.float()
    # The default router's scores and selection scores, in its own dtypes.
    scores = torch.nn.functional.softplus(bf16_logits).sqrt()
    choice = scores + correction_bias
    kth = torch.topk(choice, topk, dim=-1).values[:, topk - 1 : topk]
    # EXACT: the default router's id set and BF16 weights.
    fb_sid, fb_order = torch.sort(fb_ids.to(torch.int64), dim=-1)
    m_sid, m_order = torch.sort(ids, dim=-1)
    same_set = (fb_sid == m_sid).all(dim=-1)
    same_w = (torch.gather(fb_w, 1, fb_order) == torch.gather(weights, 1, m_order)).all(
        dim=-1
    )
    exact = live & same_set & same_w
    # TIE (strict): a valid boundary swap with the recomputed BF16 weights.
    valid = ((ids >= 0) & (ids < n_experts)).all(dim=-1)
    unique = (m_sid[:, 1:] != m_sid[:, :-1]).all(dim=-1)
    safe = ids.clamp(0, n_experts - 1)
    picked = torch.gather(choice, 1, safe)
    at_or_above = (picked >= kth).all(dim=-1)
    keeps_higher = (picked > kth).sum(dim=-1) == (choice > kth).sum(dim=-1)
    # All k weights recomputed for the chosen set, normalized as configured.
    gathered = torch.gather(scores, 1, safe)
    if renormalize:
        total = gathered.sum(dim=-1, keepdim=True, dtype=torch.float32)
        recomputed = (gathered / (total + 1e-20)).to(torch.bfloat16).float()
    else:
        recomputed = gathered.to(torch.bfloat16).float()
    same_recomputed = (recomputed == weights).all(dim=-1)
    ties = (
        live
        & ~exact
        & ~same_set
        & valid
        & unique
        & at_or_above
        & keeps_higher
        & same_recomputed
    )
    # Non-live rows (padding, push padding): the sentinel id and +0 weights
    # (bit pattern 0; -0 compares equal to 0 as a float, so compare the bits).
    zero_bits = weights.contiguous().view(torch.int32) == 0  # weights are f32 here
    nowhere = ((ids == n_experts) & zero_bits).all(dim=-1)
    mismatch = (live & ~exact & ~ties) | (~live & ~nowhere)
    one = torch.ones((), dtype=torch.int32, device=logits.device)
    return torch.stack(
        [
            one,
            live.sum().to(torch.int32),
            exact.sum().to(torch.int32),
            ties.sum().to(torch.int32),
            mismatch.sum().to(torch.int32),
        ]
    )


def _renormalize(moe) -> bool:
    """The normalization the layer's default router runs with: its TopK config
    (DeepseekV2MoE.topk.topk_config.renormalize), else the model config's."""
    config = getattr(getattr(moe, "topk", None), "topk_config", None)
    if config is not None and getattr(config, "renormalize", None) is not None:
        return bool(config.renormalize)
    return bool(moe.config.norm_topk_prob)


def record(moe, logits, ids, weights, num_real) -> None:
    """In the draft forward: accumulate this call's stats into the layer's row
    while it has fewer than N calls. ``logits`` [t, E] are the layer's unmasked
    logits for the forward's rows; ``ids`` / ``weights`` cover every op row (t or
    more with push padding); ``num_real`` the device live-row count."""
    index = getattr(moe, INDEX_ATTR, None)
    if index is None:
        return
    rows = ids.shape[0]
    if logits.shape[0] < rows:
        logits = torch.nn.functional.pad(
            logits, (0, 0, 0, rows - logits.shape[0]), value=float("-inf")
        )
    arange = torch.arange(rows, device=ids.device)
    if num_real is None:
        live = arange < logits.shape[0]
    else:
        live = arange < num_real.reshape(()).to(arange.dtype)
    stats = compare(
        logits,
        moe.gate.e_score_correction_bias,
        ids,
        weights,
        live,
        topk=int(moe.config.num_experts_per_tok),
        renormalize=_renormalize(moe),
    )
    buf = HOLDER.stats
    layer = (torch.arange(buf.shape[0], device=buf.device) == index).to(torch.int32)[
        :, None
    ]
    active = (buf[index, 0] < limit()).to(torch.int32)
    buf.copy_(buf + layer * (stats * active)[None, :])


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
    """One device-to-host copy of the [layers, 5] counters (a sync); logs the
    layers whose call count moved and, at the end, the summary."""
    if _STATE["done"] or not _LAYERS or HOLDER.stats is None:
        return
    n = limit()
    _STATE["reads"] += 1
    table = HOLDER.stats.cpu().tolist()[: len(_LAYERS)]
    rank = _STATE["rank"]
    for layer, values in zip(_LAYERS, table):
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


def after_warmup_wait(result, *args, **kwargs):
    """AFTER WarmupQueue.wait (asynchronous warmups) and AFTER
    Scheduler.init_all_cuda_graphs (where the synchronous and asynchronous
    warmups both end): the warmups ran the compiled draft forwards."""
    arm()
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
        ),
        (
            "sglang_tpu.compilation.warmup_queue.WarmupQueue.wait",
            after_warmup_wait,
            HookType.AFTER,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler.init_all_cuda_graphs",
            after_warmup_wait,
            HookType.AFTER,
        ),
    ]
