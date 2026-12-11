# SPDX-License-Identifier: Apache-2.0
"""Fused expert-parallel MoE: which kernel implementation runs, and where.

``SGLANG_TPU_MOE_FUSED_EP_KERNEL_IMPL`` picks the implementation for every MoE
layer a model provider admits: ``v2`` runs ``fused_ep_moe_v2`` with all-gather
dispatch, ``push`` runs the same kernel with ``dispatch="push"``, and ``auto``
picks ``push`` up to ``DEFAULT_PUSH_MAX_ROWS`` (1024) rows per EP rank and
``all_gather`` above (per compiled bucket shape). Push knobs come from the
``SGLANG_TPU_MOE_FUSED_EP_PUSH_*`` envs. Unset, nothing here runs and every
layer keeps its ``--moe-runner-backend``. The envs are read here only, never
inside the kernel package.

``push`` and ``auto`` also require two XLA flags in ``LIBTPU_INIT_ARGS`` at
libtpu start:
``--xla_tpu_sparse_core_all_gather_offload_min_size_in_bytes=0`` and
``--xla_mosaic_unsafe_allow_multicore_remote_dma=true`` (see push_fused_moe).

A provider is a module in ``_PROVIDERS`` with
``prepare_model_for_fused_ep(model, *, impl) -> int``: it finds its own MoE
layers, converts their experts, sets ``DP_LOCAL_FORWARD_ATTR`` on each, and
returns how many it prepared. Process-wide admission is shared
(``unmet_global_requirements``); per-layer admission is the provider's.
``run_moe_ffn_dp_sync_around`` (an AROUND hook, so core stays untouched)
routes a prepared layer's MoE step to it.

Importable without torch_tpu or JAX.
"""

from __future__ import annotations

import functools
import importlib
import logging
from typing import Any, Optional

import msgspec

logger = logging.getLogger(__name__)

IMPL_ENV = "SGLANG_TPU_MOE_FUSED_EP_KERNEL_IMPL"
_PUSH_ENV_PREFIX = "SGLANG_TPU_MOE_FUSED_EP_PUSH_"

# Implementation name -> dispatch mode ("all_gather", "push", or "auto").
_DISPATCH = {"v2": "all_gather", "push": "push", "auto": "auto"}

# Row-per-rank upper bound for push under dispatch="auto" (matches the
# layer-3 EP8 v7x K512 crossover where push beats all-gather up to 1024 rows).
DEFAULT_PUSH_MAX_ROWS = 1024

# The push knobs exposed as env overrides.
PUSH_OPTIONS = ("sc_prepush", "tc_exchange")

# Optimized push defaults (mirroring vllm-torchtpu's tuned DSV4.1 push bundle;
# tc_exchange defaults True so exchange_row_gather and exchange_tables are
# active out of the box). Any knob in PUSH_OPTIONS overrides its entry when its
# env var is set; overriding tc_exchange=False also turns off the options that
# require it (exchange_row_gather, exchange_tables).
PUSH_DEFAULTS: dict[str, Any] = {
    "sc_prepush": 2,
    "tc_exchange": True,
    "tail_barrier": False,
    "onehot_slots": True,
    "hbm_staging": True,
    "dispatch_ahead": 25,
    "matmul_scale_repeat": True,
    "exchange_row_gather": True,
    "bf16_sort_counts": True,
    "slim_prepush_barrier": True,
    "fused_dispatch_meta": True,
    "table_kernel": True,
    "exchange_tables": True,
    "kernel_plan_tables": True,
    "light_prepush": 2,
    "single_barrier": True,
    "early_scale_scatter": 2,
}

# Modules that admit MoE layers to the fused path.
_PROVIDERS = ("sglang_tpu.models.deepseek_v41.fused_ep_op",)

# Set by a provider on each prepared MoE block (``layer.mlp``): a callable
# ``(hidden_states, forward_batch, *, input_ids) -> Optional[Tensor]``
# returning this rank's complete MoE output, or None for the ordinary path.
DP_LOCAL_FORWARD_ATTR = "_tpu_fused_ep_dp_local_forward"


class FusedEpImpl(msgspec.Struct, frozen=True):
    """One resolved implementation; hashable, so it can key a cached op."""

    name: str
    dispatch: str
    # Sorted (option, value) pairs of the push options; () keeps every kernel
    # default and is the only value under all-gather dispatch.
    push_options: tuple[tuple[str, Any], ...] = ()
    # Row-per-rank upper bound for push under dispatch="auto" (0 otherwise).
    push_max_rows: int = 0

    def resolve_dispatch(self, rows_per_rank: int) -> str:
        """Dispatch used for a compiled bucket with ``rows_per_rank`` local rows."""
        if self.dispatch != "auto":
            return self.dispatch
        return "push" if rows_per_rank <= self.push_max_rows else "all_gather"


def push_option_env(option: str) -> str:
    return _PUSH_ENV_PREFIX + option.upper()


def _push_env_field(option: str):
    from sglang_tpu.envs import envs as tpu_envs

    return getattr(tpu_envs, push_option_env(option))


def _set_push_options() -> tuple[tuple[str, Any], ...]:
    options = dict(PUSH_DEFAULTS)
    for option in PUSH_OPTIONS:
        field = _push_env_field(option)
        if field.is_set():
            options[option] = field.get()
    if not options["tc_exchange"]:
        options["exchange_row_gather"] = False
        options["exchange_tables"] = False
    return tuple(sorted(options.items()))


def is_fused_ep_requested() -> bool:
    """Whether the impl env is set at all; never raises (hook specs read it)."""
    from sglang_tpu.envs import envs as tpu_envs

    return bool(tpu_envs.SGLANG_TPU_MOE_FUSED_EP_KERNEL_IMPL.get())


def resolve_fused_ep_impl() -> Optional[FusedEpImpl]:
    """The selected implementation, or None when the impl env is unset."""
    from sglang_tpu.envs import envs as tpu_envs

    name = tpu_envs.SGLANG_TPU_MOE_FUSED_EP_KERNEL_IMPL.get()
    if not name:
        return None
    if name not in _DISPATCH:
        raise ValueError(
            f"{IMPL_ENV}={name!r}: expected one of {sorted(_DISPATCH)}, or unset"
        )
    dispatch = _DISPATCH[name]
    uses_push = dispatch in ("push", "auto")
    push_options = _set_push_options() if uses_push else ()
    push_max_rows = DEFAULT_PUSH_MAX_ROWS if dispatch == "auto" else 0
    return FusedEpImpl(
        name=name,
        dispatch=dispatch,
        push_options=push_options,
        push_max_rows=push_max_rows,
    )


def check_fused_ep_env() -> None:
    """Refuse a bad selection at startup, before the weights load."""
    from sglang.srt.environ import envs

    impl = resolve_fused_ep_impl()
    if impl is None:
        return
    if not envs.SGLANG_SHARED_EXPERT_TP1.get():
        raise ValueError(
            f"{IMPL_ENV}={impl.name} needs SGLANG_SHARED_EXPERT_TP1=1 (the fused "
            "EP layers add a replicated shared expert on each rank's own rows)."
        )
    if impl.dispatch not in ("push", "auto"):
        ignored = [
            push_option_env(o) for o in PUSH_OPTIONS if _push_env_field(o).is_set()
        ]
        if ignored:
            logger.warning(
                "%s=%s ignores the push-only %s.", IMPL_ENV, impl.name, ignored
            )


def unmet_global_requirements(
    parallel,
    exec_ctx,
    a2a_backend,
    *,
    require_trivial_expert_location: bool = True,
    records_expert_load: bool = False,
) -> list[str]:
    """Process-wide conditions every fused EP layer relies on (empty when all
    hold): each rank brings its own rows and the kernel does the exchange.

    Runtime EPLB and ``--ep-dispatch-algorithm fake`` are always refused. A
    provider that passes the kernel a per-layer ``expert_slot`` table built by
    :func:`expert_slot_table` passes ``require_trivial_expert_location=False``:
    replica slots and a static ``--init-expert-location`` are then allowed. A
    provider that hands the kernel's per-slot row counts to
    :func:`record_expert_load` passes ``records_expert_load=True``: recorder
    mode ``stat`` (the dump ``--init-expert-location`` reads) is then allowed,
    with a bounded buffer. Other modes have no count buffer to add to.
    """
    world = int(parallel.world_group.world_size)
    ep = int(parallel.moe_ep_size)
    moe_args = exec_ctx.moe
    features = exec_ctx.features
    requirements = [
        ("attention TP size 1", int(parallel.attn_tp_size) == 1),
        (f"MoE EP size == world size ({ep} vs {world})", ep == world),
        (
            f"attention DP size == EP size ({parallel.attn_dp_size} vs {ep})",
            int(parallel.attn_dp_size) == ep,
        ),
        ("pipeline parallel size 1", int(parallel.pp_size) == 1),
        ("attention context parallel size 1", int(parallel.attn_cp_size) == 1),
        ("no MoE all-to-all backend", a2a_backend.is_none()),
        ("EPLB off", not moe_args.enable_eplb),
        # A fused layer never runs the layer's TopK, so its routing reaches
        # neither the routed-experts capture nor (unless the kernel's counts
        # are recorded) the expert distribution recorder: refuse, do not
        # return data without these layers.
        (
            "--enable-return-routed-experts off (fused layers capture no routing)",
            not features.enable_return_routed_experts,
        ),
        # ``fake`` asks that TopK for random router logits and a zeroed
        # correction bias; the kernel gates on the model's own.
        (
            "--ep-dispatch-algorithm other than fake (fused layers keep the "
            "model's router logits and correction bias)",
            moe_args.ep_dispatch_algorithm != "fake",
        ),
    ]
    if records_expert_load:
        requirements += [
            (
                "--expert-distribution-recorder-mode stat or unset (fused layers "
                "record the kernel's rows per expert slot)",
                moe_args.expert_distribution_recorder_mode in (None, "stat"),
            ),
            (
                "--expert-distribution-recorder-buffer-size not negative (the "
                "unbounded buffer compiles one program per recorded pass)",
                moe_args.expert_distribution_recorder_mode is None
                or moe_args.expert_distribution_recorder_buffer_size >= 0,
            ),
        ]
    else:
        requirements.append(
            (
                "--expert-distribution-recorder-mode unset (fused layers record no "
                "routing)",
                moe_args.expert_distribution_recorder_mode is None,
            )
        )
    if require_trivial_expert_location:
        # Without an explicit expert_slot map, the relayout and the in-kernel
        # gating take physical expert e as logical expert e.
        requirements += [
            ("no redundant experts", not moe_args.ep_num_redundant_experts),
            (
                "--init-expert-location trivial (experts in logical order)",
                moe_args.init_expert_location == "trivial",
            ),
        ]
    requirements.append(
        (
            "decoder SWA bounded replay off (it drops rows per layer)",
            not features.enable_decoder_swa_bounded_replay,
        )
    )
    return [name for name, met in requirements if not met]


def expert_slot_replicas(metadata) -> int:
    """The most physical slots any logical expert has in any layer of
    ``metadata`` (an ``ExpertLocationMetadata``). One value for every layer, so
    all placed layers share one op."""
    return int((metadata.logical_to_all_physical_map_cpu >= 0).sum(dim=-1).max())


def expert_slot_table(metadata, layer_id: int, replicas: int):
    """The kernel's ``expert_slot`` for one layer: int32 CPU ``[E_logical,
    replicas]``, each row the physical slots of that logical expert in ascending
    order, then -1. It is the table SGLang's top-k remap reads; every slot it
    lists is checked against ``physical_to_logical_map``, which the weight
    loader fills the slots by.

    Raises ``ValueError`` unless the table is a complete placement that is the
    same on every EP rank.
    """
    import torch

    table = metadata.logical_to_all_physical_map_cpu[layer_id]
    held = metadata.physical_to_logical_map_cpu[layer_id]
    valid = table >= 0
    counts = valid.sum(dim=-1)
    problems = []
    if (counts == 0).any():
        unplaced = torch.nonzero(counts == 0).flatten().tolist()
        problems.append(
            f"{len(unplaced)} logical experts have no slot (e.g. {unplaced[:5]})"
        )
    if (valid[:, 1:] & ~valid[:, :-1]).any():
        problems.append("a slot follows the -1 padding of its row")
    slots = table.clamp(0, held.numel() - 1).long()
    experts = torch.arange(table.shape[0])[:, None]
    if (valid & ((slots != table) | (held[slots] != experts))).any():
        problems.append("a listed slot is out of range or holds another expert")
    if int(counts.sum()) != metadata.num_physical_experts:
        problems.append(
            f"the rows list {int(counts.sum())} slots, expected "
            f"{metadata.num_physical_experts} (a table narrowed per EP rank, or "
            "an expert id outside the logical range)"
        )
    if int(counts.max()) > replicas:
        problems.append(
            f"a logical expert has {int(counts.max())} slots, more than {replicas}"
        )
    if problems:
        raise ValueError(
            f"expert location, layer {layer_id}: not a complete placement: "
            + "; ".join(problems)
        )
    return table[:, :replicas].to(torch.int32).contiguous()


def expert_load_recorder(layer_id: int, model=None):
    """``insert_callback`` factory for one MoE layer. The callback takes the rows
    a step sent to each physical slot (int32 ``[physical slots]``, the same on
    every rank) and adds this rank's slots to SGLang's expert distribution
    recorder, which sums the ranks at the dump (as MegaMoE does). It adds
    nothing unless the recorder is recording and its region is enabled.

    Called in each rank's own process (``model`` is unused), so the EP rank is
    read here, not captured by the factory."""
    from sglang.srt.eplb.expert_distribution import (
        get_global_expert_distribution_recorder,
    )
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    ep_rank, ep_size = int(parallel.moe_ep_rank), int(parallel.moe_ep_size)

    def record(load) -> None:
        recorder = get_global_expert_distribution_recorder()
        if not recorder.recording:
            return
        with recorder.with_current_layer(layer_id):
            counts = recorder.get_current_pass_local_count_buffer(
                num_experts=load.numel(), ep_rank=ep_rank, ep_size=ep_size
            )
            if counts is not None:
                counts.add_(load.reshape(ep_size, -1)[ep_rank])

    return record


def record_expert_load(load, layer_id: int) -> None:
    """Hand a fused layer's per-slot row counts (a tensor of the graph being
    traced) to the recorder after every execute (``insert_callback``)."""
    from sglang_tpu.compilation.direct_compile import insert_callback

    factory = functools.partial(expert_load_recorder, int(layer_id))
    if not insert_callback(load, factory(None), callback_factory=factory):
        raise RuntimeError(
            "--expert-distribution-recorder-mode with fused EP reads the kernel's "
            "row counts through a direct-compile callback, and no direct-compile "
            "trace is active"
        )


def prepare_model_for_fused_ep(model) -> int:
    """Hand ``model`` to every provider; returns the number of fused layers."""
    impl = resolve_fused_ep_impl()
    if impl is None:
        return 0
    return sum(
        importlib.import_module(path).prepare_model_for_fused_ep(model, impl=impl)
        for path in _PROVIDERS
    )


def run_moe_ffn_dp_sync_around(
    original,
    layer,
    hidden_states,
    forward_batch,
    *,
    input_ids,
    input_ids_global,
    return_moe_output: bool = False,
):
    """AROUND NonCudaDecoderMixin._run_moe_ffn_dp_sync (same signature after
    ``original``): a prepared layer runs on this rank's own rows, with no DP
    gather, scatter or post-experts all-reduce; any other layer, or a None
    from the provider, takes the original path."""
    # Plugin-owned and set only on prepared layers, so core never declares it.
    dp_local_forward = getattr(layer.mlp, DP_LOCAL_FORWARD_ATTR, None)
    if dp_local_forward is not None:
        out = dp_local_forward(hidden_states, forward_batch, input_ids=input_ids)
        if out is not None:
            if return_moe_output:
                # The output is already reduced; a deferred-finalize caller
                # would reduce it again.
                raise RuntimeError(
                    "the fused EP output is complete, but the caller asked for a "
                    "deferred MoEOutput (return_moe_output)"
                )
            return out
    return original(
        layer,
        hidden_states,
        forward_batch,
        input_ids=input_ids,
        input_ids_global=input_ids_global,
        return_moe_output=return_moe_output,
    )
