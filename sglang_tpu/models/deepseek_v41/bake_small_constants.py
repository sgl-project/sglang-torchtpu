"""SGLANG_TPU_DSV41_BAKE_SMALL_CONSTANTS: bake small static DSV4.1 tensors.

The verify executable binds about 1309 PJRT arguments per launch, the draft
about 165, and each costs host time on every launch. About 620 of the verify's
model inputs are small static vectors (from a census of the executables' inputs): mHC base and
scale, norm weights, attention sinks, per-channel weight scales, the router
bias. With the flag on, the direct tracer builds those into every graph as
constants (``direct_compile(bake_constants=...)``,
``compilation/baked_constants.py``). Target program only: the DSpark draft
model, or a policy not positively the target, opts out (``enable``; engagement
line ``used=False why=draft_program|not_target``).

Allow-list (``select``): a tensor is baked when one of its names matches an
include rule, none matches an exclude rule, and it is a non-empty, contiguous,
floating-point, device-resident tensor under 64 KB. Rank- or layout-dependent
tensors (the fused-EP rank and expert-slot tables, a TP rank's attention-sink
slice), expert weights, Engram tables and the KV pool (never a model input)
stay inputs.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

import torch

from sglang_tpu.compilation.baked_constants import BakeConstants

logger = logging.getLogger(__name__)

FLAG = "SGLANG_TPU_DSV41_BAKE_SMALL_CONSTANTS"
MAX_BYTES = 64 * 1024
# The device a bakeable tensor lives on (host-resident tensors stay inputs).
DEVICE_TYPE = "tpu"

# (rule, pattern on a full dotted name). The first matching rule names the bake.
INCLUDE: tuple[tuple[str, re.Pattern], ...] = tuple(
    (rule, re.compile(pattern))
    for rule, pattern in (
        # mHC mixing base / scale of every sublayer and of the head.
        ("mhc_base_scale", r"(^|\.)hc_(attn|ffn|head)_(base|scale)$"),
        # The bf16 copies of the input / post-attention norm weights.
        ("layernorm_bf16", r"(^|\.)_[a-z_]*layernorm_weight_bf16$"),
        # RMSNorm weights: q_norm, kv_norm, the indexer's k_norm, the layer and
        # final norms.
        ("norm_weight", r"norm\.weight$"),
        ("attn_sink", r"(^|\.)attn_sink$"),
        # Per-channel scales of the attention projections (wqkv_a row scale;
        # the fused output projection's wo_a / wo_b scales).
        (
            "attn_scale",
            r"(^|\.)(wqkv_a|wq_a|wkv|wq_b|wo_a|wo_b)\.weight_scale(_inv)?$"
            r"|(^|\.)dsv41_oproj_s[ab]$",
        ),
        ("router_bias", r"(^|\.)(e_score_correction_bias|correction_bias)$"),
        ("shared_expert_scale", r"\.shared_experts\.[^.]+\.weight_scale(_inv)?$"),
        ("indexer_scale", r"\.indexer\.(.+\.)?[^.]*scale(_inv)?$"),
    )
)

# Never baked, whatever else matches: per-rank or layout-dependent tensors,
# expert weights, Engram tables, rope caches.
EXCLUDE = re.compile(
    r"_fused_ep_|(^|\.)experts\.|rank|slot|layout|table|engram|kv_cache|kv_pool"
    r"|_attn_sink_local|attn_sink_row|freqs|cos_sin|cos_cache|sin_cache",
    re.IGNORECASE,
)


def explain(names: Sequence[str], tensor: torch.Tensor) -> tuple[str | None, str]:
    """(rule, reason): the include rule that bakes ``tensor`` under ``names``
    (None when it stays an input), and why."""
    for name in names:
        if EXCLUDE.search(name):
            return None, f"excluded name {name}"
    rule = next(
        (rule for name in names for rule, pattern in INCLUDE if pattern.search(name)),
        None,
    )
    if rule is None:
        return None, "not allow-listed"
    if rule == "shared_expert_scale" and _draft_shared_experts_sharded():
        # The DSpark draft's shared experts are TP-sharded (each rank holds other
        # scales) and a target program can run them (the tail writer runs the draft
        # stages), so a baked value would differ across the ranks sharing a
        # compile. The target's replicated ones stay inputs too: same numbers.
        return None, "shared-expert scale (draft shared experts TP-sharded)"
    if tensor.device.type != DEVICE_TYPE:
        return None, f"on {tensor.device.type}"
    if tensor.numel() == 0:
        return None, "empty"
    if not tensor.dtype.is_floating_point:
        return None, f"dtype {tensor.dtype}"
    nbytes = tensor.numel() * tensor.element_size()
    if nbytes >= MAX_BYTES:
        return None, f"{nbytes} bytes"
    if not tensor.is_contiguous() or tensor.storage_offset() != 0:
        return None, "view"
    try:
        storage = tensor.untyped_storage().nbytes()
    except (RuntimeError, NotImplementedError):
        storage = nbytes
    if storage != nbytes:
        # A prefix view of a larger buffer (base[:k]) or a padded storage.
        return None, f"view of {storage} storage bytes"
    return rule, "baked"


def _draft_shared_experts_sharded() -> bool:
    from sglang_tpu.models.deepseek_v41.draft_default_paths import (
        shared_expert_tp_enabled,
    )

    return shared_expert_tp_enabled()


def select(names: Sequence[str], tensor: torch.Tensor) -> str | None:
    return explain(names, tensor)[0]


def enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return tpu_envs.SGLANG_TPU_DSV41_BAKE_SMALL_CONSTANTS.get()


# Set on the model by mark_weights_loaded (AFTER ModelRunner.load_model): the
# loader returned, so the registered tensors hold the real weights.
LOADED_ATTR = "_tpu_dsv41_bake_weights_loaded"
# Set on the model by enable: its compiled graphs may hold baked tensors.
BAKED_ATTR = "_tpu_dsv41_bake_small_constants"
REFUSAL = (
    f"Online weight updates are not supported with {FLAG}=1: the compiled graphs "
    "hold small model tensors (norm weights, scales, mHC base/scale, sinks) as "
    f"constants with their load-time values. Restart without {FLAG} to update "
    "weights."
)


def _weights_ready(model) -> str | None:
    if getattr(model, LOADED_ATTR, False):
        return None
    return (
        "the weights are not marked loaded (ModelRunner.load_model has not "
        "returned); baking now could capture placeholder values"
    )


def tp_sizes() -> tuple[int, int] | None:
    """(attention TP, MoE TP) of this rank, or None when unknown."""
    try:
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        return int(parallel.attn_tp_size), int(parallel.moe_tp_size)
    except Exception:  # noqa: BLE001 (no parallel context: do not bake)
        return None


def enable(policy) -> None:
    """Bake on ``policy``'s direct compiles (prepare_direct_compile), and refuse
    online weight updates of its model from now on.

    Not under attention or MoE TP > 1: TP-sharded scales (wq_b, wkv, wo_a,
    wo_b, the fused o-proj and shared-expert scales) differ across ranks, which
    shared compilation would reject at bind. Baking is then skipped, said once.
    Except per rank (``_bakes_per_rank``): the DSV4.1 TP8 layout compiles each
    rank's graphs on that rank (the policy is not spmd_safe, so no graph is
    shared), so each rank bakes its own shard's values (the lowered-graph store
    keys them by value too).

    Only on the target program, fail closed: the policy's ``model_runner``
    must say ``is_draft_worker is False``. A draft runner (``True``) or an
    unknown one (no runner, attribute missing or not a bool) does not bake,
    said once per graph label (``why=draft_program`` / ``why=not_target``,
    ``_log_not_target``); this is decided before the TP check, so a draft
    under TP reports ``draft_program``.
    """
    why = _not_target(policy)
    if why is not None:
        _log_not_target(policy, why)
        return
    sizes = tp_sizes()
    if sizes != (1, 1) and sizes is not None and _bakes_per_rank(policy):
        key = str(getattr(policy, "name", "?"))
        if key not in _per_rank_logged:
            _per_rank_logged.add(key)
            logger.info(
                "[dsv41] site=bake_small_constants per_rank=True why=tp8_layout "
                "attn_tp=%s moe_tp=%s graph=%s",
                sizes[0],
                sizes[1],
                key,
            )
    elif sizes != (1, 1):
        why = "tp" if sizes is not None else "tp_unknown"
        attn_tp, moe_tp = sizes if sizes is not None else ("?", "?")
        logger.info(
            "[dsv41] site=bake_small_constants used=False why=%s attn_tp=%s "
            "moe_tp=%s graph=%s",
            why,
            attn_tp,
            moe_tp,
            getattr(policy, "name", "?"),
        )
        return
    model = policy.model_runner.model
    refuse_online_updates(model)
    policy.direct_compile_bake_constants = BakeConstants(
        select=select, flag=FLAG, ready=lambda: _weights_ready(model)
    )


def _bakes_per_rank(policy) -> bool:
    """Under TP, whether ``policy``'s graphs are compiled on each rank from that
    rank's own tensors, so per-rank constants are safe to bake: the DSV4.1 TP8
    layout (dsv41_tp8_layout_enabled), whose policy declares spmd_safe False
    (compile_policy._tp8_layout_compiles_per_rank), so direct_compile never
    joins the shared SPMD compile (one owner's executable on every rank). Fail
    closed: a policy without an explicit spmd_safe False does not qualify."""
    if getattr(policy, "spmd_safe", True) is not False:
        return False
    from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled

    return dsv41_tp8_layout_enabled()


def _not_target(policy) -> str | None:
    """None when ``policy`` is positively the target program, else why not.

    History: with fewer collectives the DSpark draft's Markov op took a w1
    slice operand that lowering discards, so every draft compile took
    ``direct_compile``'s retain-on-missing-input fallback. With baked constants
    that fallback dropped the baked placeholders, and with
    SGLANG_TPU_DSV41_DRAFT_EMITS_VERIFY_TOKENS libtpu aborted the draft block
    compile ("has deferred argument cat.out[bs, 6]").
    The Markov op no longer takes that operand; this opt-out stays as a guard. The draft would bake 53 of its 135
    model inputs; the target keeps baking its 738."""
    runner = getattr(policy, "model_runner", None)
    is_draft = getattr(runner, "is_draft_worker", None)
    if is_draft is True:
        return "draft_program"
    if runner is None or is_draft is not False:
        return "not_target"
    return None


_not_target_logged: set[tuple[str, str]] = set()
# Graph labels whose per-rank bake (TP8 layout) was said.
_per_rank_logged: set[str] = set()


def _log_not_target(policy, why: str) -> None:
    """The engagement line of a program that does not bake, once per graph."""
    key = (str(getattr(policy, "name", "?")), why)
    if key in _not_target_logged:
        return
    _not_target_logged.add(key)
    logger.info(
        "[dsv41] site=bake_small_constants used=False why=%s graph=%s", why, key[0]
    )


def reset_logged() -> None:
    """Forget which engagement lines were said (tests)."""
    _not_target_logged.clear()
    _per_rank_logged.clear()


def refuse_online_updates(model) -> None:
    """Every online update path checks ``_derived_weight_cache_error`` on the
    model's modules, root first (weight_updater
    ._unsupported_derived_weight_cache_error): update_weights_from_disk /
    _from_tensor / _from_ipc, load_weights_from_distributed, begin_weight_update
    and plugin_weight_update. The direct loader and the weight checker's reset
    write parameters without it; refuse_direct_load / refuse_weight_reset."""
    setattr(model, BAKED_ATTR, True)
    previous = getattr(model, "_derived_weight_cache_error", None)
    if previous is None or not previous.startswith(REFUSAL):
        model._derived_weight_cache_error = (
            REFUSAL if previous is None else f"{REFUSAL} Also: {previous}"
        )


def mark_weights_loaded(result, runner, *args, **kwargs):
    """AFTER ModelRunner.load_model: mark the model's weights loaded.

    Why: baking copies tensor values at trace time; a compile before the
         loader returned could capture placeholder values.
    How: AFTER ModelRunner.load_model sets LOADED_ATTR on ``runner.model``
         (target and draft runners both load through it); the bake policy's
         ``ready`` refuses to bake an unmarked model.
    Upstream PR or issue: not filed (DSV4.1 TPU launch-arity work, L2).
    Remove when: ModelRunner exposes a weights-loaded state the compile
         policies can query."""
    model = getattr(runner, "model", None)
    if model is not None:
        setattr(model, LOADED_ATTR, True)
    return result


def refuse_direct_load(model, *args, **kwargs):
    """BEFORE weight_updater._model_load_weights_direct: refuse the write.

    Why: the direct loader writes parameters in place without the
         _derived_weight_cache_error check, so baked executables would keep
         serving the old values.
    How: BEFORE the loader raises REFUSAL for a model enable() marked.
    Upstream PR or issue: not filed (DSV4.1 TPU launch-arity work, L2).
    Remove when: _model_load_weights_direct checks
         _unsupported_derived_weight_cache_error itself."""
    if getattr(model, BAKED_ATTR, False):
        raise RuntimeError(REFUSAL)


def refuse_weight_reset(checker, *args, **kwargs):
    """BEFORE WeightChecker._reset_tensors: refuse the write.

    Why: the reset writes random values into every parameter in place without
         the _derived_weight_cache_error check; baked executables would not
         follow.
    How: BEFORE the reset raises REFUSAL for a model enable() marked.
    Upstream PR or issue: not filed (DSV4.1 TPU launch-arity work, L2).
    Remove when: WeightChecker checks _unsupported_derived_weight_cache_error
         before writing."""
    if getattr(checker._get_model(), BAKED_ATTR, False):
        raise RuntimeError(REFUSAL)


def hook_specs():
    """Registered only with the flag on."""
    from sglang.srt.plugins.hook_registry import HookType

    if not enabled():
        return []
    return [
        (
            "sglang.srt.model_executor.model_runner.ModelRunner.load_model",
            mark_weights_loaded,
            HookType.AFTER,
        ),
        (
            "sglang.srt.model_executor.model_runner_components.weight_updater."
            "_model_load_weights_direct",
            refuse_direct_load,
            HookType.BEFORE,
        ),
        (
            "sglang.srt.model_executor.weight_checker.WeightChecker._reset_tensors",
            refuse_weight_reset,
            HookType.BEFORE,
        ),
    ]
