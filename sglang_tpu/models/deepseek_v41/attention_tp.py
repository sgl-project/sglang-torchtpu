# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 attention TP (the TP8 layout): per-rank state that must be
data, not code.

Core's ``MqaAttentionBase._local_attn_sink`` builds the rank's attention-sink
slice lazily on its first call, with the TP rank as a Python int. That first
call is inside the traced forward, so the slice would be baked into a graph
that shared compilation ships to every rank: rank 1 would silently run rank 0's
sinks. ``bind_local_attn_sinks`` builds the
slice eagerly, outside any trace, as a registered non-persistent buffer, so the
forward reads it as a model input; core's lazy path then finds it already built
and its ``refresh_attn_sink_cache`` updates it in place. A direct weight update
(which skips post-load hooks) refreshes it too.

Only under the TP8 layout (``attn_tp_runtime.dsv41_tp8_layout_enabled``) and for
attention modules with attn_tp_size > 1; everything else is untouched.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

_LOGGED = set()
# SGLANG_TPU_DSV41_ATTN_SINK_ROW: the local sink as an f32 (1, heads) buffer on the
# layer's RadixAttention (the backend's ``layer``).
SINK_ROW = "dsv41_attn_sink_row"


def _mqa_modules(model):
    from sglang.srt.models.deepseek_v4 import MqaAttentionBase

    for name, module in model.named_modules():
        if isinstance(module, MqaAttentionBase) and module.attn_tp_size > 1:
            yield name, module


def bind_local_attn_sinks(model) -> int:
    """Build each TP-split attention module's local sink slice as a buffer (eager,
    outside any trace). Returns how many were bound; 0 off the TP8 layout."""
    from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled

    if model is None or not dsv41_tp8_layout_enabled():
        return 0
    bound = 0
    for _, module in _mqa_modules(model):
        rank, num_heads = module.attn_tp_rank, module.n_local_heads
        heads = 64 if num_heads <= 64 else module.n_heads
        sink = getattr(module, "_attn_sink_local", None)
        if sink is None or "_attn_sink_local" not in module._buffers:
            local = slice(rank * num_heads, (rank + 1) * num_heads)
            values = module.attn_sink.detach().new_zeros(heads)
            values[:num_heads] = module.attn_sink.detach()[local]
            if "_attn_sink_local" in module.__dict__:
                del module.__dict__["_attn_sink_local"]
            module.register_buffer("_attn_sink_local", values, persistent=False)
            module._attn_sink_local_slice = local
        _bind_sink_row(module)
        bound += 1
    key = (id(model), bound)
    if bound and key not in _LOGGED:
        _LOGGED.add(key)
        logger.info("DSV4.1 attention TP: bound %d local attention-sink buffers", bound)
    return bound


def _radix(module):
    """The RadixAttention the backend receives as ``layer``: attn_mqa on target
    layers, attn on the DSpark draft's (as core's MqaAttentionBase picks it)."""
    attn = getattr(module, "attn_mqa", None)
    return attn if attn is not None else module.attn


def _sink_row_enabled() -> bool:
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_DSV41_ATTN_SINK_ROW.get())


def _bind_sink_row(module) -> None:
    """SGLANG_TPU_DSV41_ATTN_SINK_ROW: register (or refresh) the layer's local sink
    as an f32 (1, n_local_heads) buffer on its RadixAttention."""
    if not _sink_row_enabled():
        return
    import torch

    heads = module.n_local_heads
    values = module._attn_sink_local.detach()[:heads].float().reshape(1, heads)
    attn = _radix(module)
    buffer = attn._buffers.get(SINK_ROW)
    if buffer is not None and buffer.shape == values.shape:
        with torch.no_grad():
            buffer.copy_(values)
        return
    attn.register_buffer(SINK_ROW, values.clone(), persistent=False)


def refresh_sink_row(result, module, *args, **kwargs):
    """AFTER MqaAttentionBase.refresh_attn_sink_cache (every sink refresh: post-load
    and direct weight updates): re-copy the row from the refreshed slice."""
    if SINK_ROW in _radix(module)._buffers:
        _bind_sink_row(module)
    return result


def refresh_local_attn_sinks_after_direct_update(result, model, named_tensors):
    """AFTER weight_updater._model_load_weights_direct: that raw update API skips
    post-load hooks, so re-copy the bound sink slices whose attn_sink it wrote."""
    written = {name for name, _ in named_tensors}
    for name, module in _mqa_modules(model):
        prefix = f"{name}." if name else ""
        if f"{prefix}attn_sink" in written and "_attn_sink_local" in module._buffers:
            module.refresh_attn_sink_cache()
    return result


def hook_specs():
    """Registered only under SGLANG_TPU_DSV41_TP8_LAYOUT (the policy is checked
    again inside, once the model is known)."""
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_TP8_LAYOUT.get():
        return []
    # The layout binds sink buffers, so it refreshes them after a direct update.
    specs = [
        (
            "sglang.srt.model_executor.model_runner_components.weight_updater."
            "_model_load_weights_direct",
            refresh_local_attn_sinks_after_direct_update,
            HookType.AFTER,
        )
    ]
    if tpu_envs.SGLANG_TPU_DSV41_ATTN_SINK_ROW.get():
        specs.append(
            (
                "sglang.srt.models.deepseek_v4.MqaAttentionBase.refresh_attn_sink_cache",
                refresh_sink_row,
                HookType.AFTER,
            )
        )
    return specs


def check_local_heads(heads: int, expected: int, where: str) -> None:
    """Raise if attention under attention TP got a query head count other than
    its local heads: a lost or reordered ``_kernel_num_heads`` hook would pad q
    back to 64 heads and run every rank at TP1 cost with correct outputs (a
    silent loss). Callers check only under a head-splitting policy."""
    if heads != expected:
        raise RuntimeError(
            f"DSV4.1 attention TP: {where} got {heads} query heads, expected the "
            f"{expected} local heads (is the TPU _kernel_num_heads hook installed?)"
        )


def check_attention_tp(config, parallel, *, dspark: bool = False) -> None:
    """The attention-TP part of the DSV4.1 attention backend's support check.

    attn_tp 1 passes untouched. attn_tp > 1 needs the TP8 layout
    (SGLANG_TPU_DSV41_TP8_LAYOUT, tp 8 without DP attention), whole local heads
    / o-groups CSA2 can run, the vocab-parallel head and, with DSpark, the
    group's sampling sync without the pair-only draft options.
    """
    attn_tp = int(parallel.attn_tp_size)
    if attn_tp == 1:
        return
    from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled

    if not dsv41_tp8_layout_enabled():
        raise NotImplementedError(
            f"DeepSeek-V4.1 TPU attention runs attn_tp_size {attn_tp} only as "
            "the TP8 layout (SGLANG_TPU_DSV41_TP8_LAYOUT=1, tp 8, no DP attention)"
        )
    heads = int(config.num_attention_heads)
    groups = int(getattr(config, "o_groups", 8))
    local = heads // attn_tp
    if heads % attn_tp or groups % attn_tp or local % 8 or not 8 <= local <= 128:
        raise ValueError(
            f"attention TP{attn_tp} needs whole heads ({heads}) and o-groups "
            f"({groups}) per rank, with 8..128 local heads a multiple of 8"
        )
    if int(getattr(config, "num_key_value_heads", 1)) != 1:
        raise ValueError(
            f"attention TP{attn_tp} replicates the single MQA KV head; got "
            f"{getattr(config, 'num_key_value_heads', None)} KV heads"
        )
    _refuse_two_batch_overlap()
    _refuse_rank_indexed_moe_paths()
    _check_tp8_layout(parallel, dspark=dspark)


def _check_tp8_layout(parallel, *, dspark: bool) -> None:
    """The TP8 layout's requirements: the vocab-parallel head, which scores rank
    0's rows for every rank (rank 0 decides, in the head's compiled op), rows
    replicated on every rank, and with DSpark the group's sampling sync and no
    draft path that assumes a pair (_check_tp8_dspark)."""
    from sglang_tpu.envs import envs as tpu_envs

    if dspark:
        _check_tp8_dspark()
    if not tpu_envs.SGLANG_TPU_ENABLE_DSV41_VOCAB_PARALLEL_HEAD.get():
        raise ValueError(
            "DSV4.1 TP8 layout needs the vocab-parallel LM head (rank 0 decides "
            "the logits): set SGLANG_TPU_ENABLE_DSV41_VOCAB_PARALLEL_HEAD=1"
        )
    from sglang.srt.layers.dp_attention import require_gathered_buffer

    if getattr(parallel, "enable_attn_tp_input_scattered", False):
        raise ValueError(
            "DSV4.1 TP8 layout replicates the rows on every rank; "
            "--enable-attn-tp-input-scattered is not supported"
        )
    if require_gathered_buffer():
        # Every rank must hold every row (MQA KV, indexer and the vocab head's
        # rank-0 rows are replicated); a gathered buffer scatters attention rows
        # per rank (e.g. --moe-dense-tp-size set).
        raise ValueError(
            "DSV4.1 TP8 layout replicates the rows on every rank, but this "
            "configuration scatters attention inputs across attention TP "
            "(require_gathered_buffer); unset --moe-dense-tp-size"
        )


def _check_tp8_dspark() -> None:
    """DSpark under the TP8 layout. The drafter's stages split their heads over
    attention TP like the target's (wo_b's RowParallelLinear reduce reaches the
    TP all-reduce hook, as the target's does), its drafts are greedy in-graph
    over the vocab head's replicated logits and accept draws hash uniforms, so
    the group needs only the prompt's first token and the DSpark memory sizing
    to agree (the sampling sync). Two draft options assume an attention-TP pair
    and are refused: the fused draft o-proj (project_draft has no TP all-reduce)
    and MARKOV_LIVE_ROWS (compact() can diverge dead-row drafts across ranks)."""
    from sglang_tpu.envs import envs as tpu_envs

    _require_pair_sampling_sync()
    for env in (
        "SGLANG_TPU_DSV41_DRAFT_FUSED_OPROJ",
        "SGLANG_TPU_DSV41_MARKOV_LIVE_ROWS",
    ):
        if getattr(tpu_envs, env).get():
            raise NotImplementedError(
                f"DSV4.1 TP8 layout with DSpark does not serve {env}=1 (it assumes "
                "an attention-TP pair); unset it"
            )


def _refuse_two_batch_overlap() -> None:
    """Core DeepseekV4Model._forward_layers_tbo (two-batch-overlap prefill)
    reads attn_dp_rank / attn_tp_rank as Python ints in traced code, which would
    bake each rank into its own graph; nothing lifts them under attention TP."""
    from sglang.srt.layers.moe.utils import is_tbo_enabled

    if is_tbo_enabled():
        raise NotImplementedError(
            "DSV4.1 attention TP does not serve --enable-two-batch-overlap "
            "(the TBO prefill path reads the attention ranks as Python ints)"
        )


def _refuse_rank_indexed_moe_paths() -> None:
    """Two MoE paths index by an attention/TP rank held as a Python int in traced
    code (rank-int ratchet): a MoE all-to-all backend
    (MoeRowTransport takes chunks[attn_tp_rank]) and elastic EP (dp_gather_slot
    maps tp_rank + offset after scale-up). The recipes run neither (fused EP
    requires no a2a backend)."""
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend
    from sglang.srt.runtime_context import get_server_args

    backend = get_moe_a2a_backend()
    if not backend.is_none():
        raise NotImplementedError(
            f"DSV4.1 attention TP does not serve --moe-a2a-backend {backend.value!r} "
            "(its row transport indexes by the attention-TP rank in traced code)"
        )
    try:
        elastic = getattr(get_server_args(), "elastic_ep_backend", None)
    except Exception:  # no published server args (unit tests): nothing to read
        elastic = None
    if elastic is not None:
        raise NotImplementedError(
            "DSV4.1 attention TP does not serve elastic EP (the post-scale-up DP "
            "gather maps the TP rank in traced code)"
        )


def _require_pair_sampling_sync(layout: str = "TP8 layout") -> None:
    """Under the TP8 layout all eight ranks of the group must commit the same
    tokens. With DSpark the drafts are greedy in-graph and accept draws
    hash-based uniforms, but the prompt's first token is sampled per rank and the
    DSpark memory sizing differs per rank; SGLANG_SPEC_TP_SYNC must broadcast
    both from TP rank 0 (``rng``), or the first token is drawn
    group-deterministically (SGLANG_TPU_SPEC_TARGET_TP_DETERMINISTIC)."""
    from sglang.srt.environ import envs as srt_envs
    from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite, parse_spec_tp_sync
    from sglang_tpu.envs import envs as tpu_envs

    sites = parse_spec_tp_sync(srt_envs.SGLANG_SPEC_TP_SYNC.get() or "")
    needed = {SpecTpSyncSite.SPEC_TARGET, SpecTpSyncSite.DSPARK_MEM}
    if tpu_envs.SGLANG_TPU_SPEC_TARGET_TP_DETERMINISTIC.get():
        # Every rank of the TP group draws the prompt's first token from hash uniforms (target_draws).
        needed.discard(SpecTpSyncSite.SPEC_TARGET)
    missing = sorted(site.slug for site in needed - sites)
    if missing:
        raise ValueError(
            f"DSV4.1 {layout} with DSpark needs SGLANG_SPEC_TP_SYNC to cover "
            f"{missing} (set SGLANG_SPEC_TP_SYNC=rng)"
        )
