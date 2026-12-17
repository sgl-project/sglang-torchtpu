# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 verify-step SparseCore wait fills (SGLANG_TPU_DSV41_SC_WAIT_FILLS).

In Layout-2 verify programs (6 and 12 rows), the TensorCore idles ~11-15 us
inside each dense index layer's SparseCore ``block_topk`` call (L2, L8, L14)
while three target-independent blocks of TensorCore work currently execute
exposed earlier in the verify graph:

  1. **L2 fill (L14 Engram HBM lookup -> L2 ``block_topk``):**
     L14's Engram HBM gather + all-to-all + unpack depends only on step-start
     hash IDs, so XLA hoists it into PRE-L2 (~10-11 us exposed). Fencing L14's
     hash IDs after L2 entry and fencing its unpacked embedding against L2's
     raw ``block_topk`` output (before ``gather_main_group``) places the lookup
     inside L2's ``block_topk`` wait window.
  2. **L8 fill (L14 Engram ``wkv`` -> L8 ``block_topk``):**
     L14's Engram ``wkv`` projection currently lands under L8's
     ``csa2_banked_word_scale_gather``, overflowing past SC0 at 12 rows (~3.0-
     3.5 us exposed today, and more once dual-SC gather halves gather latency).
     Fencing L14's unpacked embedding after L8 entry and fencing ``kv`` against
     L8's raw ``block_topk`` output places ``wkv`` inside L8's ``block_topk``
     wait window.
  3. **L14 fill (``commit_front`` -> L14 ``block_topk``):**
     Under ``COMMIT_IN_VERIFY``, the unwired prefix of commit's draft KV writer
     (simulated accept draw/lengths, ``swa_commit_records``, and
     ``csa2.swa_plan`` sort) has no dependency on verify outputs, so XLA hoists
     it into PRE-L2 (~7-11 us exposed). Fencing the unwired writer inputs after
     L14 entry, computing the target-independent commit prefix, and fencing its
     outputs against L14's raw ``block_topk`` output hides ``commit_front``
     inside L14's ``block_topk`` wait window.

Every value passes through ``jax.lax.optimization_barrier`` unchanged: all
outputs are 100% bit-exact.
"""

# PEP 563 must stay off here: cpu_export_jax_op reads explicit jax.Array
# annotations on dynamically created barrier helpers.

import contextlib
import logging
from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch

logger = logging.getLogger(__name__)

SITE = "sc_wait_fills"
# Verify buckets (6 / 12 / 24 rows); prefill chunks keep the default schedule.
MAX_ROWS = 64

# arity -> cpu_export_jax_op(optimization_barrier)
_BARRIER_OPS: dict[int, Any] = {}
# Test hook: optional callback(tag, tensors) called when barrier runs on CPU.
_CPU_BARRIER_SPY: list[Optional[Callable]] = [None]
_LOGGED: set = set()

# Per-forward stashes (single-threaded tracing; cleared on forward exit).
# id(Engram module) -> ("emb" | "kv", tensor)
_ENGRAM_STASH: dict[int, tuple[str, torch.Tensor]] = {}
# Armed CommitFront while commit_in_verify._fused_forward traces target_fn.
_ARMED_COMMIT_FRONT: list[Optional["_ArmedCommitFront"]] = [None]
# Active CommitFrontResult while commit_in_verify._fused_forward traces writer_fn.
_ACTIVE_COMMIT_FRONT: list[Optional["CommitFrontResult"]] = [None]
# True while l2_verify_mk._try_segment is calling _index_entry on a segment
# whose Engram exit already runs its own wkv inside the segment.
_ENGRAM_EXIT_ACTIVE: list[bool] = [False]


@contextlib.contextmanager
def engram_exit_context(active: bool):
    """Record whether the enclosing MK segment owns the Engram exit."""
    prev = _ENGRAM_EXIT_ACTIVE[0]
    _ENGRAM_EXIT_ACTIVE[0] = bool(active)
    try:
        yield
    finally:
        _ENGRAM_EXIT_ACTIVE[0] = prev


def enabled() -> bool:
    """True when SGLANG_TPU_DSV41_SC_WAIT_FILLS is enabled (default off)."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.envs import mega_v4_bitwise_flag

    return mega_v4_bitwise_flag(tpu_envs.SGLANG_TPU_DSV41_SC_WAIT_FILLS)


def _log_once(key: tuple, msg: str, *args: Any) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(msg, *args)


def _barrier_op(arity: int):
    if arity < 2:
        raise ValueError(f"barrier arity must be >= 2, got {arity}")
    op = _BARRIER_OPS.get(arity)
    if op is None:
        import jax

        from sglang_tpu.pallas_jax_op import cpu_export_jax_op

        arg_names = [f"x{i}" for i in range(arity)]
        sig = ", ".join(f"{n}: jax.Array" for n in arg_names)
        tup = ", ".join(arg_names)
        ret = "tuple[" + ", ".join("jax.Array" for _ in range(arity)) + "]"
        src = (
            f"def _barrier_{arity}({sig}) -> {ret}:\n"
            f"    return jax.lax.optimization_barrier(({tup},))\n"
        )
        ns = {"jax": jax}
        exec(src, ns)
        fn = ns[f"_barrier_{arity}"]
        op = cpu_export_jax_op(f"sglang_tpu_pallas::dsv41_sc_wait_fill_b{arity}", fn)
        op.register_fake(lambda *xs: tuple(torch.empty_like(x) for x in xs))
        _BARRIER_OPS[arity] = op
    return op


def barrier(*tensors: torch.Tensor, tag: str = "") -> tuple[torch.Tensor, ...]:
    """Pass ``tensors`` through one XLA optimization barrier on TPU; identity
    on CPU (recording ``tag`` if a CPU test spy is installed)."""
    if len(tensors) < 2:
        return tensors
    if tensors[0].device.type != "tpu":
        spy = _CPU_BARRIER_SPY[0]
        if spy is not None:
            spy(tag, tensors)
        return tensors
    import jax

    # Unwired writer inputs can include int64 scalars/tensors; JAX's default
    # export narrows int64 to int32 and fails custom-kernel MLIR refinement.
    with jax.enable_x64():
        return tuple(_barrier_op(len(tensors))(*tensors))


def clear_state() -> None:
    """Clear any per-forward stashes (safe to call in finally blocks / tests)."""
    _ENGRAM_STASH.clear()
    _ARMED_COMMIT_FRONT[0] = None
    _ACTIVE_COMMIT_FRONT[0] = None


# --------------------------------------------------------------------------- #
# Fill 1 (L2) & Fill 2 (L8): L14 Engram HBM lookup and wkv.
# --------------------------------------------------------------------------- #


def _find_late_engram(model, after_layer: int = 8):
    """Return ``(layer_id, engram_module)`` for the first Engram after
    ``after_layer`` (layer 14 in DeepSeek-V4.1-Flash), or None."""
    layers = getattr(model, "layers", None)
    if layers is None:
        return None
    for idx in range(after_layer + 1, len(layers)):
        engram = getattr(layers[idx], "engram", None)
        if engram is not None:
            return idx, engram
    return None


@dataclass
class _PendingFill:
    """Active wait fill armed during one leading index layer's ``_index_entry``."""

    kind: str
    layer_id: int
    rows: int
    target_id: int = -1
    engram: Any = None
    tensor: Optional[torch.Tensor] = None
    commit_front: Optional["_ArmedCommitFront"] = None
    commit_result: Optional["CommitFrontResult"] = None
    commit_tensors: tuple[torch.Tensor, ...] = ()

    def finish(self, backend, forward_batch, ratio: int) -> None:
        """Fence this fill's output against the layer's raw ``block_topk``
        selection before ``gather_main_group`` runs."""
        metadata = backend.get_or_create_metadata(forward_batch)
        selected = metadata.selected.get(ratio)
        if selected is None:
            return
        if self.kind in ("l2_engram_lookup", "l8_engram_wkv"):
            assert self.tensor is not None
            selected, fenced = barrier(
                selected, self.tensor, tag=f"{self.kind}:end:L{self.layer_id}"
            )
            metadata.selected[ratio] = selected
            stage = "emb" if self.kind == "l2_engram_lookup" else "kv"
            _ENGRAM_STASH[id(self.engram)] = (stage, fenced)
            _log_once(
                (self.kind, self.layer_id, self.target_id, self.rows),
                "[dsv41] site=%s fill=%s layer=%d target=%d rows=%d used=True",
                SITE,
                self.kind,
                self.layer_id,
                self.target_id,
                self.rows,
            )
            return
        if self.kind == "l14_commit_front":
            assert self.commit_front is not None
            if self.commit_tensors:
                res = barrier(
                    selected,
                    *self.commit_tensors,
                    tag=f"l14_commit_front:end:L{self.layer_id}",
                )
                selected = res[0]
                fenced_vals = res[1:]
                metadata.selected[ratio] = selected
                self.commit_front.finalize(fenced_vals, self.commit_result)
            _log_once(
                (self.kind, self.layer_id, self.rows, self.commit_result is not None),
                "[dsv41] site=%s fill=%s layer=%d rows=%d precomputed=%s used=True",
                SITE,
                self.kind,
                self.layer_id,
                self.rows,
                self.commit_result is not None,
            )


def _resolve_engram_heads(
    model,
    engram,
    embedding,
    local_ids: Optional[torch.Tensor],
    hash_words: torch.Tensor,
    rows: int,
) -> Optional[int]:
    """Return the Engram hash-column count (``heads``) for ``embedding``.

    ``EngramEmbedding`` consumes ``column_bounds`` during ``__init__`` without
    retaining it as an attribute, so derive ``heads`` from ``local_ids``
    (``[T, L, C]``, matching ``staged_lookup``), ``model.engram_layout``,
    ``embedding.column_bounds`` (test doubles), or ``hash_words``'s shape.
    """
    heads: Optional[int] = None
    if isinstance(local_ids, torch.Tensor) and local_ids.ndim == 3:
        heads = int(local_ids.shape[-1])
    if heads is None or heads <= 0:
        layout = getattr(model, "engram_layout", None)
        layer_hash_idx = getattr(engram, "layer_hash_index", None)
        if layout is not None and layer_hash_idx is not None:
            bounds = layout.column_bounds(layer_hash_idx)
            if len(bounds) > 1:
                heads = len(bounds) - 1
    if heads is None or heads <= 0:
        bounds = getattr(embedding, "column_bounds", None)
        if bounds is not None and len(bounds) > 1:
            heads = len(bounds) - 1
    if heads is None or heads <= 0:
        if hash_words.ndim == 2 and int(hash_words.shape[0]) == rows:
            heads = int(hash_words.shape[1])
        elif hash_words.ndim == 1 and rows > 0 and hash_words.numel() % rows == 0:
            heads = int(hash_words.numel() // rows)
    if heads is None or heads <= 0 or hash_words.numel() != rows * heads:
        return None
    return heads


def before_index_prepare(
    model,
    layer,
    x: torch.Tensor,
    forward_batch,
    *,
    engram_exit_active: bool = False,
    engram_exit_fused_active: bool = False,
) -> tuple[torch.Tensor, Optional[_PendingFill]]:
    """Run before ``attn._forward_prepare`` in ``l2_verify_mk._index_entry``.

    Returns ``(fenced_x, pending_fill)``. Call ``pending_fill.finish(...)``
    after ``attn._forward_prepare`` and before ``backend.gather_main_group``.
    """
    if not enabled() or torch.compiler.is_dynamo_compiling():
        return x, None
    rows = int(x.shape[0])
    if not (0 < rows <= MAX_ROWS):
        return x, None
    layer_id = int(layer.layer_id)

    # --- Fill 1: L2 block_topk <- L14 Engram HBM lookup (gather + a2a + unpack)
    if layer_id == 2:
        _ENGRAM_STASH.clear()  # clear any leftover stash from an aborted forward
        if engram_exit_fused_active:
            return x, None
        found = _find_late_engram(model, after_layer=8)
        if found is None:
            return x, None
        target_id, engram = found
        from sglang_tpu.models.deepseek_v41.engram_host import (
            _hbm_packed_rows,
            hbm_serves,
            staged_inputs,
            unpack_rows,
        )

        embedding = engram.embed
        if embedding.tpu_hbm_op is None or not hbm_serves(rows):
            return x, None
        local_ids, staged = staged_inputs(forward_batch)
        hash_idx = getattr(embedding, "tpu_hash_index", None)
        if (
            not isinstance(staged, (tuple, list))
            or hash_idx is None
            or hash_idx < 0
            or hash_idx >= len(staged)
        ):
            return x, None
        hash_words = staged[hash_idx]
        if not isinstance(hash_words, torch.Tensor):
            return x, None
        heads = _resolve_engram_heads(
            model, engram, embedding, local_ids, hash_words, rows
        )
        if heads is None:
            return x, None
        x, hash_words_fenced = barrier(x, hash_words, tag="l2_engram_lookup:start:L2")
        dim = embedding.dim
        mxfp4 = getattr(embedding, "mxfp4", False)
        packed = _hbm_packed_rows(embedding, hash_words_fenced, heads)
        emb = unpack_rows(packed, tokens=rows, heads=heads, dim=dim, mxfp4=mxfp4)
        return x, _PendingFill(
            kind="l2_engram_lookup",
            layer_id=layer_id,
            rows=rows,
            target_id=target_id,
            engram=engram,
            tensor=emb,
        )

    # --- Fill 2: L8 block_topk <- L14 Engram wkv
    if layer_id == 8 and not (
        engram_exit_active or engram_exit_fused_active or _ENGRAM_EXIT_ACTIVE[0]
    ):
        found = _find_late_engram(model, after_layer=8)
        if found is None:
            return x, None
        target_id, engram = found
        stashed = _ENGRAM_STASH.pop(id(engram), None)
        if stashed is None or stashed[0] != "emb":
            if stashed is not None:
                _ENGRAM_STASH[id(engram)] = stashed
            return x, None
        emb = stashed[1]
        x, emb_fenced = barrier(x, emb, tag="l8_engram_wkv:start:L8")
        kv, _ = engram.wkv(emb_fenced.flatten(-2))
        return x, _PendingFill(
            kind="l8_engram_wkv",
            layer_id=layer_id,
            rows=rows,
            target_id=target_id,
            engram=engram,
            tensor=kv,
        )

    # --- Fill 3: L14 block_topk <- commit_front (COMMIT_IN_VERIFY unwired prefix)
    if layer_id == 14:
        cf = _ARMED_COMMIT_FRONT[0]
        if cf is None or cf.taken:
            return x, None
        cf.taken = True
        x, result, tensors_to_fence = cf.prepare_at_l14(x)
        return x, _PendingFill(
            kind="l14_commit_front",
            layer_id=layer_id,
            rows=rows,
            commit_front=cf,
            commit_result=result,
            commit_tensors=tensors_to_fence,
        )

    return x, None


def engram_forward_hook(
    original,
    engram,
    x: torch.Tensor,
    hash_ids: torch.Tensor,
    forward_batch=None,
    *,
    input_ids: torch.Tensor,
    cp_all_tokens: bool = False,
):
    """AROUND ``Engram.forward``: consume precomputed L14 ``emb`` or ``kv``
    stashed during L2/L8 SC wait fills."""
    stashed = _ENGRAM_STASH.pop(id(engram), None)
    if stashed is None:
        return original(
            engram,
            x,
            hash_ids,
            forward_batch,
            input_ids=input_ids,
            cp_all_tokens=cp_all_tokens,
        )
    stage, value = stashed
    if x.shape[0] == 0:
        return x
    if stage == "emb":
        kv, _ = engram.wkv(value.flatten(-2))
    else:
        kv = value
    from sglang.srt.layers.engram import engram_gate

    image_ids = input_ids if engram.image_token_id is not None else None
    return engram_gate(
        x,
        kv,
        engram.q_weight,
        engram.k_weight,
        engram.eps,
        engram.clamp_value,
        image_ids,
        engram.image_token_id,
    )


# --------------------------------------------------------------------------- #
# Fill 3 (L14): commit_front inside COMMIT_IN_VERIFY.
# --------------------------------------------------------------------------- #

_SIM_ACCEPT_VARIANTS = frozenset(
    ("sim_dev_top_k", "sim_dev_logits", "sim_top_k", "sim_logits")
)


@dataclass
class CommitFrontResult:
    """Target-independent prefix of commit's draft KV writer, precomputed and
    fenced inside L14's ``block_topk`` window."""

    variant: str
    num_correct_raw: torch.Tensor
    num_correct: torch.Tensor
    accept_lens: torch.Tensor
    next_seq_lens: torch.Tensor
    window_seq_lens: torch.Tensor
    last_steps: torch.Tensor
    swa_loc: torch.Tensor
    swa_plans: dict[tuple, tuple[torch.Tensor, ...]]
    swa_plan_shapes: tuple[tuple, ...]

    def flat_tensors(self) -> tuple[torch.Tensor, ...]:
        items: list[torch.Tensor] = [
            self.num_correct_raw,
            self.num_correct,
            self.accept_lens,
            self.next_seq_lens,
            self.window_seq_lens,
            self.last_steps,
            self.swa_loc,
        ]
        for shape in self.swa_plan_shapes:
            items.extend(self.swa_plans[shape])
        return tuple(items)

    def with_tensors(self, fenced: tuple[torch.Tensor, ...]) -> "CommitFrontResult":
        head = fenced[:7]
        idx = 7
        plans: dict[tuple, tuple[torch.Tensor, ...]] = {}
        for shape in self.swa_plan_shapes:
            n = len(self.swa_plans[shape])
            plans[shape] = tuple(fenced[idx : idx + n])
            idx += n
        return CommitFrontResult(
            variant=self.variant,
            num_correct_raw=head[0],
            num_correct=head[1],
            accept_lens=head[2],
            next_seq_lens=head[3],
            window_seq_lens=head[4],
            last_steps=head[5],
            swa_loc=head[6],
            swa_plans=plans,
            swa_plan_shapes=self.swa_plan_shapes,
        )


def _compute_sim_commit_front(
    writer_fn: Any,
    writer_kwargs: dict[str, Any],
    *,
    draft_model: Any = None,
    pool: Any = None,
) -> Optional[CommitFrontResult]:
    """Compute the exact target-independent prefix of ``_write_draft_kv_eager``
    for simulated accept variants (``sim_dev_*`` / ``sim_*``)."""
    variant = writer_kwargs.get("accept_variant")
    accept_inputs = writer_kwargs.get("accept_inputs")
    if variant not in _SIM_ACCEPT_VARIANTS or not accept_inputs or len(accept_inputs) < 6:
        return None
    cache_loc = writer_kwargs.get("cache_loc")
    cache_loc_2d = writer_kwargs.get("cache_loc_2d")
    if cache_loc is None:
        return None

    from sglang_tpu.experimental.speculative.block_draft_worker import (
        swa_commit_records,
    )
    from sglang_tpu.experimental.speculative.spec_ops import (
        draw_simulated_correct,
    )
    from sglang_tpu.experimental.speculative.spec_utils import eager_int32

    # accept_inputs: (target, draft_tokens, draw_params|forced, num_verify_drafts, seq_lens, live_mask)
    draft_tokens = accept_inputs[1]
    third = accept_inputs[2]
    num_verify_drafts = accept_inputs[3]
    seq_lens = accept_inputs[4]
    live_mask = accept_inputs[5]

    if variant in ("sim_dev_top_k", "sim_dev_logits"):
        forced = draw_simulated_correct(draft_tokens, seq_lens, third)
    else:
        forced = third

    num_correct_raw = torch.minimum(
        forced, num_verify_drafts.to(forced.dtype)
    )
    last_steps_dtype = torch.int64
    num_correct = num_correct_raw
    if eager_int32():
        num_correct = num_correct_raw.to(seq_lens.dtype)
        last_steps_dtype = seq_lens.dtype
    n = draft_tokens.shape[1]
    accept_lens_raw = torch.where(live_mask, num_correct + 1, 0)
    accept_lens = accept_lens_raw.to(torch.int32)
    next_seq_lens = seq_lens + accept_lens_raw
    window_seq_lens = seq_lens + (n + 1)
    last_steps = accept_lens_raw.to(last_steps_dtype) - 1
    swa_loc = swa_commit_records(cache_loc, cache_loc_2d, accept_lens)

    # Precompute CSA2 SWA publish plan (sort + scatter plan) when enabled.
    swa_plans: dict[tuple, tuple[torch.Tensor, ...]] = {}
    plan_shapes: list[tuple] = []
    if pool is None or draft_model is None:
        raw_fn = writer_fn
        while hasattr(raw_fn, "__wrapped__"):
            raw_fn = raw_fn.__wrapped__
        worker = getattr(raw_fn, "__self__", None)
        runner = getattr(worker, "model_runner", None) if worker is not None else None
        if pool is None and runner is not None:
            pool = getattr(runner, "token_to_kv_pool", None)
        if draft_model is None and runner is not None:
            draft_model = getattr(runner, "model", None)
    if pool is not None and draft_model is not None and hasattr(pool, "get_swa_pages"):
        from sglang_tpu.models.deepseek_v41.dspark import _draft_kv_swa_plan
        from sglang_tpu.models.deepseek_v41.ops import csa2

        records = swa_loc.to(torch.int32)
        if _draft_kv_swa_plan(records):
            for stage in getattr(draft_model, "stages", ()):
                pages = pool.get_swa_pages(stage.self_attn.layer_id)
                shape = tuple(pages.shape)
                if shape not in swa_plans:
                    plan = csa2.swa_plan(pages, records)
                    swa_plans[shape] = tuple(plan) if isinstance(plan, (tuple, list)) else (plan,)
                    plan_shapes.append(shape)

    return CommitFrontResult(
        variant=variant,
        num_correct_raw=num_correct_raw,
        num_correct=num_correct,
        accept_lens=accept_lens,
        next_seq_lens=next_seq_lens,
        window_seq_lens=window_seq_lens,
        last_steps=last_steps,
        swa_loc=swa_loc,
        swa_plans=swa_plans,
        swa_plan_shapes=tuple(plan_shapes),
    )


class _ArmedCommitFront:
    """Holds ``COMMIT_IN_VERIFY``'s unwired writer inputs while ``target_fn``
    traces so L14 can fence and precompute ``commit_front`` inside L14's
    ``block_topk`` wait."""

    def __init__(self, record: Any, unwired: tuple, writer_scope: Callable):
        self.record = record
        self.unwired = unwired
        self.fenced_unwired: tuple = unwired
        self.writer_scope = writer_scope
        self.taken: bool = False
        self.result: Optional[CommitFrontResult] = None
        self._unwired_count: int = 0

    def prepare_at_l14(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, Optional[CommitFrontResult], tuple[torch.Tensor, ...]]:
        from sglang.srt.model_executor.forward_context import set_forward_context
        from sglang_tpu.models.deepseek_v41.commit_in_verify import _with_leaves

        if not self.unwired:
            return x, None, ()

        # Start fence: prevent any commit_front op from hoisting into PRE-L2.
        res = barrier(x, *self.unwired, tag="l14_commit_front:start:L14")
        x = res[0]
        fenced_unwired = res[1:]
        self.fenced_unwired = fenced_unwired

        # Reconstruct unwired writer kwargs without touching wired verify outputs.
        replacements = dict(zip(self.record.paths, fenced_unwired, strict=True))
        writer_call = _with_leaves(self.record.template, replacements)
        writer_kwargs = writer_call[1] if isinstance(writer_call[1], dict) else {}

        result = None
        previous = set_forward_context(self.record.writer_ctx)
        try:
            with self.writer_scope():
                result = _compute_sim_commit_front(
                    self.record.writer_fn,
                    writer_kwargs,
                    draft_model=getattr(self.record, "writer_model", None),
                    pool=getattr(self.record, "writer_kv_pool", None),
                )
        finally:
            set_forward_context(previous)

        if result is not None:
            self._unwired_count = len(fenced_unwired)
            return x, result, (*fenced_unwired, *result.flat_tensors())
        self._unwired_count = len(fenced_unwired)
        return x, None, fenced_unwired

    def finalize(
        self,
        fenced_vals: tuple[torch.Tensor, ...],
        result: Optional[CommitFrontResult],
    ) -> None:
        self.fenced_unwired = fenced_vals[: self._unwired_count]
        if result is not None:
            self.result = result.with_tensors(fenced_vals[self._unwired_count :])


@contextlib.contextmanager
def armed_commit_front(record: Any, unwired: tuple, writer_scope: Callable):
    """Arm ``commit_front`` deferral while ``commit_in_verify._fused_forward``
    traces ``target_fn``."""
    if not enabled() or torch.compiler.is_dynamo_compiling() or not unwired:
        cf = _ArmedCommitFront(record, unwired, writer_scope)
        yield cf
        return
    cf = _ArmedCommitFront(record, unwired, writer_scope)
    prev = _ARMED_COMMIT_FRONT[0]
    _ARMED_COMMIT_FRONT[0] = cf
    try:
        yield cf
    finally:
        _ARMED_COMMIT_FRONT[0] = prev


@contextlib.contextmanager
def use_commit_front(result: Optional[CommitFrontResult]):
    """Expose a precomputed ``CommitFrontResult`` to ``writer_fn``."""
    if result is None:
        yield
        return
    prev = _ACTIVE_COMMIT_FRONT[0]
    _ACTIVE_COMMIT_FRONT[0] = result
    try:
        yield
    finally:
        _ACTIVE_COMMIT_FRONT[0] = prev


def active_commit_front() -> Optional[CommitFrontResult]:
    """The active precomputed ``CommitFrontResult`` inside ``writer_fn``, or None."""
    return _ACTIVE_COMMIT_FRONT[0]


def finish_sim_accept(
    front: CommitFrontResult,
    target: torch.Tensor,
    draft_tokens: torch.Tensor,
    live_mask: torch.Tensor,
):
    """Finish simulated accept from ``front`` and verify's ``target``
    (``top_ids`` or ``target_logits``), bit-identical to ``FUSED_ACCEPT``."""
    from sglang_tpu.experimental.speculative.spec_types import AcceptResult
    from sglang_tpu.experimental.speculative.spec_utils import eager_int32

    bs, n = draft_tokens.shape
    if front.variant.endswith("_top_k"):
        target_argmax = target[:, 0].reshape(bs, n + 1)
    else:
        target_argmax = torch.argmax(target, dim=-1).reshape(bs, n + 1)

    bonus = torch.gather(
        target_argmax.to(draft_tokens.dtype),
        1,
        front.num_correct_raw.reshape(bs, 1).to(torch.int64),
    ).reshape(bs)
    if eager_int32():
        bonus = bonus.to(draft_tokens.dtype)

    rows_idx = torch.arange(n + 1, device=draft_tokens.device)[None, :]
    num_correct_col = front.num_correct[:, None]
    padded_drafts = torch.nn.functional.pad(draft_tokens, (0, 1), value=-1)
    accept_tokens = torch.where(
        rows_idx < num_correct_col,
        padded_drafts,
        torch.where(rows_idx == num_correct_col, bonus[:, None], -1),
    )
    return AcceptResult(
        num_correct_drafts=front.num_correct,
        bonus_tokens=bonus,
        accept_tokens=accept_tokens,
        accept_lens=front.accept_lens,
        next_seq_lens=front.next_seq_lens,
        window_tokens=accept_tokens.clamp_min(0).reshape(-1),
        window_seq_lens=front.window_seq_lens,
        live_mask=live_mask,
        last_steps=front.last_steps,
    )
