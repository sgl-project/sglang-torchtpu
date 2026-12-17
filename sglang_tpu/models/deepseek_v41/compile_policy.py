# SPDX-License-Identifier: Apache-2.0
"""TPU compile policy of ``DeepseekV4ForCausalLM`` and its bundled DSpark draft
``DeepseekV4ForCausalLMDSpark`` (attached in
``sglang_tpu.compilation.core_compile_annotations``).

After the batch is padded to its bucket and before attention planning, it
prepares eager DP token embeddings, and right before the compiled forward its
``CompiledForwardShim`` subclass stages host Engram rows:

- Token embedding, under attention DP: looked up eagerly (with MM/negative
  sentinel clamping) and passed in as ``input_embeds``. Attention DP builds the
  embedding unsharded (``enable_tp=not is_dp_attention_enabled()``), and inside
  the TP1/DP8 compiled graph that BF16 gather returns wrong rows, with int64
  ids too, while the same lookup outside the graph is exact (as vllm-torchtpu
  #1848 does). Running it in ``prepare_forward_batch`` also overlaps the TPU
  gather with attention metadata setup and host Engram overlap resolution.
  Remove once torch_tpu compiles that gather correctly.
- Engram, when the model has Engram layers: ``_EngramCompiledForwardShim``
  resolves any deferred overlap tokens, packs rows with single-threaded NumPy
  and uploads via double-buffered async raw DMA (``engram_host``), records a
  TPU stream ``Event`` (or output tensors on non-event devices) to gate DMA
  slot reuse without retaining forward output buffers in HBM (safe on IDLE DP
  ranks and async warmup ``PendingCall``), and triggers next-chunk prefill
  prefetch after dispatching the compiled forward.

Warmup pads through the same ``prepare_forward_batch`` and shim, so precompiled
and serving graphs share one signature.

Under ``--tpu-compile-tracer direct`` (V4.1): the policy first registers the
model's plain tensor attributes and prunes unused inputs
(``direct_tracer.prepare_direct_compile``), and the staged Engram rows ride
on the attention metadata, because the tracer rebuilds ``ForwardBatch`` from
its dataclass fields only. V4.1's graphs are ``spmd_safe``.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import time
from collections.abc import Callable
from typing import Any

import torch
from torch.utils._pytree import tree_leaves

from sglang.srt.layers.cp.base import get_cp_strategy
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark
from sglang.srt.runtime_context import get_parallel
from sglang_tpu.compilation.compiled_forward_shim import (
    _BS_FIELDS,
    _DP_COUNT_FIELDS,
    _TOKEN_FIELDS,
    CompiledForwardShim,
)
from sglang_tpu.compilation.decoder_compile_policy import (
    DecoderTpuCompilePolicy,
    derive_local_num_token_non_padded,
    dummy_mrope_positions,
)
from sglang_tpu.compilation.pending_call import PendingCall
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.sampling.sampling_batch_info import is_host_padded
from sglang_tpu.fused_eager import (
    _defers_now,
    fused_eager_ops,
    pending,
    submit,
    submit_pending,
)
from sglang_tpu.models.deepseek_v41 import (
    draft_fb_memo,
    embed_rows_in_graph,
    engram_host,
)

logger = logging.getLogger(__name__)


def _stage_host_engram(coordinator, hasher, input_ids, forward_batch):
    """Pack and stage this rank's Engram rows on the host via ``coordinator``."""
    padded_tokens = input_ids.shape[0]
    device = input_ids.device
    engram_host.move_hasher_to_host(hasher)
    # DSpark verify commits wait here, after the next draft is dispatched; both
    # paths below read or write hasher.history. A verify flushes in stage_verify,
    # where its draft tokens come back in the same read, or not at all when
    # every Engram layer is hashed on the device (the commits stay queued).
    verify = forward_batch.forward_mode.is_target_verify() and not coordinator.started
    if not verify:
        engram_host.flush_engram_commits(hasher)
    staged_result = None
    if coordinator.started:
        staged_result = coordinator.stage_all(
            padded_tokens, forward_batch=forward_batch
        )
    elif forward_batch.forward_mode.is_target_verify():
        staged_result = coordinator.stage_verify(input_ids, forward_batch)
    if staged_result is None:
        with torch.no_grad():
            hash_ids = engram_host.host_hash_ids(hasher, input_ids, forward_batch)
        staged_result = coordinator.stage_from_hashes(hash_ids, padded_tokens)
    staged, uploads, num_cols = staged_result
    forward_batch.tpu_engram_staged = staged
    forward_batch.tpu_engram_local_ids = engram_host.local_row_ids(
        padded_tokens, len(staged), num_cols, device
    )
    return uploads


class _EngramCompiledForwardShim(CompiledForwardShim):
    """CompiledForwardShim that stages double-buffered host Engram uploads."""

    def _forward(
        self,
        fn: Callable[..., Any],
        input_ids: torch.Tensor | None,
        positions: torch.Tensor | None,
        forward_batch: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        hasher = self.policy._engram_hasher
        if hasher is None or torch.compiler.is_compiling():
            return super()._forward(
                fn, input_ids, positions, forward_batch, *args, **kwargs
            )
        model = self.policy.model_runner.model
        device = (
            input_ids.device
            if isinstance(input_ids, torch.Tensor)
            else self.policy.model_runner.device
        )
        coordinator = engram_host.get_or_create_coordinator(model, hasher, device)
        if coordinator is None:
            return super()._forward(
                fn, input_ids, positions, forward_batch, *args, **kwargs
            )
        owner = engram_host.device_history(hasher)
        if owner is not None:
            return self._forward_device_history(
                owner, fn, input_ids, positions, forward_batch, *args, **kwargs
            )
        saved_ids = forward_batch.tpu_engram_local_ids
        saved_staged = forward_batch.tpu_engram_staged
        active_uploads = None
        padded_tokens = input_ids.shape[0] if isinstance(input_ids, torch.Tensor) else 0
        try:
            active_uploads = _stage_host_engram(
                coordinator, hasher, input_ids, forward_batch
            )
            if not active_uploads:
                return super()._forward(
                    fn, input_ids, positions, forward_batch, *args, **kwargs
                )
            raw_consumers: list[torch.Tensor] = []
            recorded_events: list[Any] = []

            def wrapped_fn(*f_args, **f_kwargs):
                raw_out = fn(*f_args, **f_kwargs)
                if not isinstance(raw_out, PendingCall):
                    event = coordinator.make_consumer_event()
                    if event is not None:
                        recorded_events.append(event)
                    else:
                        raw_consumers.extend(
                            engram_host.collect_output_tensors(raw_out, device=device)
                        )
                    return raw_out

                def _capture_pending(res):
                    if res is None:
                        return res
                    event = coordinator.make_consumer_event()
                    if event is not None:
                        recorded_events.append(event)
                    else:
                        raw_consumers.extend(
                            engram_host.collect_output_tensors(res, device=device)
                        )
                    return res

                return raw_out.then(_capture_pending)

            out = super()._forward(
                wrapped_fn, input_ids, positions, forward_batch, *args, **kwargs
            )
            if isinstance(out, PendingCall):
                # Deferred warmup/precompile call: clear needs_consumer now so
                # multiple queued warmup variants on the same token bucket can
                # stage without clashing, and re-pin staged fields at wait().
                coordinator.record_consumers(active_uploads, [])
                staged_ids = forward_batch.tpu_engram_local_ids
                staged_rows = forward_batch.tpu_engram_staged
                uploads_for_call = active_uploads
                active_uploads = None

                def _run_pending():
                    prev_ids = forward_batch.tpu_engram_local_ids
                    prev_staged = forward_batch.tpu_engram_staged
                    forward_batch.tpu_engram_local_ids = staged_ids
                    forward_batch.tpu_engram_staged = staged_rows
                    try:
                        res = out.wait()
                    finally:
                        forward_batch.tpu_engram_local_ids = prev_ids
                        forward_batch.tpu_engram_staged = prev_staged
                    if recorded_events:
                        coordinator.bind_consumer_event(
                            uploads_for_call, recorded_events[-1]
                        )
                    else:
                        consumers = raw_consumers or engram_host.collect_output_tensors(
                            res, device=device
                        )
                        if consumers:
                            for upload in uploads_for_call:
                                upload.consumers = consumers
                                upload.needs_consumer = False
                    return res

                return PendingCall(_run_pending)
            if recorded_events:
                coordinator.record_consumer_event(active_uploads, recorded_events[-1])
                active_uploads = None
                if coordinator.has_next_prompt_prefetch():
                    # event.record() already flushed the compiled forward to PJRT.
                    coordinator.finish_forward(padded_tokens)
            else:
                consumers = raw_consumers or engram_host.collect_output_tensors(
                    out, device=device
                )
                coordinator.record_consumers(active_uploads, consumers)
                active_uploads = None
                if coordinator.has_next_prompt_prefetch():
                    coordinator.flush_consumers(consumers)
                    coordinator.finish_forward(padded_tokens)
            return out
        finally:
            if active_uploads:
                coordinator.record_consumers(active_uploads, [])
            forward_batch.tpu_engram_local_ids = saved_ids
            forward_batch.tpu_engram_staged = saved_staged

    def _forward_device_history(
        self,
        owner,
        fn: Callable[..., Any],
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """A forward whose Engram ids are hashed (and committed) on the device
        from the device-owned history (engram_device_history), in one op queued
        ahead of it: no host staging, upload slot or consumer event. Under
        SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY a verify stages its hash inputs
        instead, and the verify forward hashes them in its own program."""
        saved_ids = forward_batch.tpu_engram_local_ids
        saved_staged = forward_batch.tpu_engram_staged
        with torch.no_grad():
            staged = owner.stage_in_verify(input_ids, forward_batch)
            num_staged = owner.num_layers
            if staged is None:
                staged = owner.stage(input_ids, forward_batch)
                num_staged = len(staged)
        local_ids = engram_host.local_row_ids(
            int(input_ids.shape[0]), num_staged, owner.num_cols, input_ids.device
        )
        if (
            self.policy._extend_stage_cut
            and forward_batch.forward_mode == ForwardMode.EXTEND
        ):
            # SGLANG_TPU_DSV41_EXTEND_STAGE_CUT: an extend's hash and its history
            # commit as one program here, in warmup and serving alike, not joined
            # to whatever the forward's execute (serving) or warmup's input sync
            # finds pending. The verify stage is left to its compiled stage.
            submit_pending(tree_leaves((staged, local_ids, owner.history)))
        forward_batch.tpu_engram_staged = staged
        forward_batch.tpu_engram_local_ids = local_ids
        try:
            out = super()._forward(
                fn, input_ids, positions, forward_batch, *args, **kwargs
            )
        finally:
            forward_batch.tpu_engram_local_ids = saved_ids
            forward_batch.tpu_engram_staged = saved_staged
        if not isinstance(out, PendingCall):
            return out

        def _run_pending():
            # A deferred warmup call reads the staged fields at wait().
            prev_ids = forward_batch.tpu_engram_local_ids
            prev_staged = forward_batch.tpu_engram_staged
            forward_batch.tpu_engram_local_ids = local_ids
            forward_batch.tpu_engram_staged = staged
            try:
                return out.wait()
            finally:
                forward_batch.tpu_engram_local_ids = prev_ids
                forward_batch.tpu_engram_staged = prev_staged

        return PendingCall(_run_pending)


def _local_decoder_rows(forward_batch: ForwardBatch) -> int:
    """Decoder rows of this rank's (folded) extend, as the backend will plan
    them (without DP there is no MLP-sync count)."""
    from sglang_tpu.models.deepseek_v41.decoder_replay import (
        fill_lens_or_ends,
        plan_decoder_rows,
    )

    starts = list(forward_batch.extend_prefix_lens_cpu)
    ext = list(forward_batch.extend_seq_lens_cpu)
    row_floor = forward_batch.encoder_swa_row_floor
    floors = [0] * len(starts)
    if row_floor is not None:
        first = 0
        for b, n in enumerate(ext):
            if n:
                floors[b] = int(row_floor[first])
            first += n
    return plan_decoder_rows(
        starts=starts,
        extend_lens=ext,
        fill_lens=fill_lens_or_ends(
            getattr(forward_batch, "decoder_fill_lens", None), starts, ext
        ),
        floors=floors,
    ).num_rows


def is_deepseek_v41(model_runner) -> bool:
    config = getattr(model_runner.model_config, "hf_config", None)
    return getattr(config, "model_type", None) == "deepseek_v41"


_ID_CLAMP_LOGGED: set = set()
# Once per process: the SGLANG_TPU_DSV41_DECODER_TAIL_CAP engagement line.
_LOGGED_DECODER_TAIL_CAP = False


def _log_id_clamp(rows: int, used: bool) -> None:
    """Once per (rows, used): the region yields no program where the eager mode
    already defers (a recipe's global DEFER_AND_FUSE) or while a graph traces."""
    key = (rows, used)
    if key not in _ID_CLAMP_LOGGED:
        _ID_CLAMP_LOGGED.add(key)
        logger.info(
            "[dsv41] site=fused_id_clamp rows=%d used=%s%s",
            rows,
            used,
            "" if used else " why=no_defer",
        )


# What a forward's prep produces that the compiled forward takes: the padded
# token and batch fields, the DP counts, the local non-padded count and the
# embedding. Not orig_seq_lens (direct compile ignores it) nor the host mirror.
_PREP_OUTPUT_FIELDS = (
    *_TOKEN_FIELDS,
    *(f for f in _BS_FIELDS if f not in ("orig_seq_lens", "req_pool_indices_cpu")),
    *_DP_COUNT_FIELDS,
    "num_token_non_padded",
)


def _launch_prep_tensors(forward_batch: Any) -> list:
    """The prep outputs of ``forward_batch`` (_PREP_OUTPUT_FIELDS), with the
    spec_info hidden states the token padding pads."""
    out = [getattr(forward_batch, name, None) for name in _PREP_OUTPUT_FIELDS]
    out.append(getattr(forward_batch.spec_info, "hidden_states", None))
    return out


def _tensor_attrs(obj: Any) -> dict[str, torch.Tensor]:
    """The tensor attributes of a batch or spec_info (a slotted dataclass too)."""
    if obj is None:
        return {}
    if dataclasses.is_dataclass(obj) and not hasattr(obj, "__dict__"):
        items = ((f.name, getattr(obj, f.name)) for f in dataclasses.fields(obj))
    else:
        items = vars(obj).items()
    return {name: v for name, v in items if isinstance(v, torch.Tensor)}


# The fields a HOST_PADDED extend hands the prep on the host (the prompt tokens
# with SGLANG_TPU_DSV41_HOST_PAD_PREP; the rest by the spec worker's placement).
_HOST_PADDED_EXTEND_FIELDS = (
    "input_ids",
    "positions",
    "out_cache_loc",
    "extend_seq_lens",
    "extend_prefix_lens",
    "extend_start_loc",
)


def _to_host(t: torch.Tensor) -> torch.Tensor:
    """A dummy field's host copy (startup only: it waits for the device)."""
    return t.to("cpu")


def _on_device(t: Any) -> bool:
    return isinstance(t, torch.Tensor) and t.device.type != "cpu"


def _host_mirror_of(mirror: Any, t: torch.Tensor) -> bool:
    return (
        isinstance(mirror, torch.Tensor)
        and mirror.device.type == "cpu"
        and mirror.shape == t.shape
    )


# Attention DP sizes of the DSpark deployments (warmup's prep replay matches
# serving's there only). DP 8: the 4-chip deployments. DP 16 (8 chips, 2 hosts)
# admits only the launch-prep flags, whose prep replay holds at 16 ranks; the other
# DSV4.1 host cuts serve DP 8 only.
_SERVED_DP = 8
_PREP_FLAG_DPS = (8, 16)
# tp of the DSV4.1 TP8 layout (attention TP 8 = tp, attention DP 1, MoE
# EP 4 with the local-MoE seam): it serves the launch-prep flags, and the relay pad
# with the Engram device history.
_TP8_LAYOUT_TP = 8


def _tp8_engram_device_history() -> bool:
    """The Engram device history serves this server (SGLANG_TPU_DSV41_ENGRAM_HBM
    on and SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY): the TP8 layout's relay pad
    needs its verify commit (EngramDeviceHistory.commit_op, the relay's decode
    launch) and its pending_write hook (RELAY_AT_STEP_START's held relay). Env
    flags only: read at policy / worker init, before the history exists."""
    return (
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM.get() != "off"
        and tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.get()
    )


def _attn_tp_host_cut_layout(
    dp: int, tp: int, *, prep_flags: bool, relay: bool = False
) -> str | None:
    """The one place an attention-TP layout (not attention TP 1) is admitted for
    the DSV4.1 host cuts, at attention DP ``dp`` and tp ``tp``: "tp8", the TP8
    layout (dsv41_tp8_layout_enabled: attention TP 8 = tp, attention DP 1, no DP
    attention), for the launch-prep flags (``prep_flags``: LAUNCH_PREP_CUT /
    HOST_PAD_PREP) and, with the Engram device history
    (_tp8_engram_device_history), for RELAY_PAD (``relay``; with
    RELAY_AT_STEP_START / EAGER_INT32_INPUTS on top of it). Its rows replicate on
    all 8 ranks, every rank builds the same host state and its eager prep and
    relay programs are per rank (its graphs compile per rank); the relay's extend
    sync draws TP-deterministically at attention DP 1 (no broadcast,
    _sync_target_tokens_at_cap). Its MoE runs EP 4 with the local-MoE seam, so the
    MoE EP = tp rule does not apply to it. With host Engram the relay pad stays
    refused: its decode launch takes the device history's verify commit.

    None otherwise."""
    if (
        (prep_flags or (relay and _tp8_engram_device_history()))
        and dp == 1
        and tp == _TP8_LAYOUT_TP
    ):
        from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled

        if dsv41_tp8_layout_enabled():
            return "tp8"
    return None


# Host tensors a HOST_PAD_PREP extend keeps on the batch, consumed before the
# compiled forward (not graph inputs).
_HOST_PAD_PREP_HOST_FIELDS = (
    "forward_batch.engram_history",
    "forward_batch.encoder_swa_row_floor",
    "forward_batch.encoder_swa_compress_rows",
)


def _deployment_refusals(
    *,
    is_v41: bool,
    spec_algorithm: Any,
    is_draft_worker: bool,
    served_dps: tuple[int, ...] = (_SERVED_DP,),
    prep_flags: bool = False,
    relay: bool = False,
) -> list[str]:
    """Why this server is not a DSpark deployment the DSV4.1 flags serve:
    DeepSeek-V4.1 with DSpark on the TPU spec worker, attention DP in ``served_dps``
    with attention TP 1 (MoE EP = DP on the target), or an attention-TP layout
    _attn_tp_host_cut_layout admits (with ``prep_flags``, or ``relay`` and the
    Engram device history, the TP8 layout at its own MoE EP), no PP, no CP, no
    mixed chunk
    (no MIXED forward), no disaggregation. Empty when it is."""
    from sglang.srt.layers.dp_attention import deployment_attn_dp_size
    from sglang.srt.runtime_context import get_disagg, get_schedule
    from sglang_tpu.experimental import is_experimental_spec

    parallel = get_parallel()
    dp = deployment_attn_dp_size()
    # Attention TP 1 at a served DP size never consults the attention-TP layouts.
    attn_tp1 = dp in served_dps and parallel.tp_size == dp
    layout = (
        None
        if attn_tp1
        else _attn_tp_host_cut_layout(
            dp, parallel.tp_size, prep_flags=prep_flags, relay=relay
        )
    )
    reasons = [
        (not is_v41, "the model is not DeepSeek-V4.1"),
        (
            get_disagg().disaggregation_mode != "null",
            "disaggregated serving is on",
        ),
        (
            spec_algorithm is None
            or not spec_algorithm.is_dspark()
            or not is_experimental_spec(spec_algorithm),
            "speculative decoding is not DSpark on the TPU spec worker "
            "(SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER)",
        ),
        (
            not attn_tp1 and layout is None,
            f"attention is not DP {' or '.join(map(str, served_dps))} with attention TP 1 "
            f"(tp {parallel.tp_size}, attention DP {dp})",
        ),
        (
            # The TP8 layout runs its own MoE EP (4, the local-MoE seam).
            not is_draft_worker
            and layout != "tp8"
            and parallel.moe_ep_size != parallel.tp_size,
            f"MoE is not EP {parallel.tp_size} (EP {parallel.moe_ep_size})",
        ),
        (parallel.pp_size != 1, "pipeline parallelism is on"),
        (parallel.attn_cp_size != 1, "context parallelism is on"),
        (
            # SGLANG_TPU_DSV41_RELAY_PAD_MIXED: the relay pad (not the launch-prep
            # flags) serves MIXED forwards (relay_pad module doc).
            get_schedule().enable_mixed_chunk
            and not (relay and tpu_envs.SGLANG_TPU_DSV41_RELAY_PAD_MIXED.get()),
            "mixed chunk (MIXED forwards) is on",
        ),
    ]
    return [reason for failed, reason in reasons if failed]


def _serves_tp8_layout() -> bool:
    """This server is the TP8 layout the launch-prep flags admit
    (_attn_tp_host_cut_layout's "tp8": attention DP 1, tp 8, the TP8 layout)."""
    from sglang.srt.layers.dp_attention import deployment_attn_dp_size

    return (
        deployment_attn_dp_size() == 1
        and get_parallel().tp_size == _TP8_LAYOUT_TP
        and _attn_tp_host_cut_layout(1, _TP8_LAYOUT_TP, prep_flags=True) == "tp8"
    )


def _tp8_layout_host_engram() -> bool:
    """The TP8 layout serving every Engram layer from the shared host tables (the
    host coordinator; SGLANG_TPU_DSV41_ENGRAM_HBM=off, so no device history). The
    launch-prep flags need no device history there: they only check its flag. The
    prep is submitted in prepare_forward_batch, before the Engram shim stages the
    host rows (_stage_host_engram: numpy hash / pack and H2D uploads, no deferred
    device compute), and HOST_PAD_PREP's host engram_history rows are what the
    host hasher reads (host_hash_ids). Elsewhere (DP8 / DP16) the device history
    stays required."""
    if tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM.get() != "off":
        return False
    return _serves_tp8_layout()


def _check_prep_flags_config(
    *,
    is_v41: bool,
    tracer: str,
    spec_algorithm: Any,
    is_draft_worker: bool,
    launch_prep_cut: bool,
    host_pad_prep: bool,
) -> None:
    """Refuse SGLANG_TPU_DSV41_LAUNCH_PREP_CUT / _HOST_PAD_PREP outside the served
    configuration: DeepSeek-V4.1 with DSpark on the TPU spec worker, attention DP 8
    or 16 with attention TP 1 (MoE EP = DP on the target) or the TP8 layout
    (_attn_tp_host_cut_layout), the Engram device history (or,
    on the TP8 layout, host Engram: _tp8_layout_host_engram), no PP, no CP, no mixed chunk (no MIXED forward), the direct tracer, no disaggregation, and the cut only together
    with host padding. Elsewhere warmup
    and serving reach the cut with different programs (device padding at live
    shapes, host-built mixed steps), so the flags would only add launches."""
    refused = _deployment_refusals(
        is_v41=is_v41,
        spec_algorithm=spec_algorithm,
        is_draft_worker=is_draft_worker,
        served_dps=_PREP_FLAG_DPS,
        prep_flags=True,
    )
    reasons = [
        (tracer != "direct", f"the compile tracer is {tracer!r}, not 'direct'"),
        (
            launch_prep_cut and not host_pad_prep,
            "SGLANG_TPU_DSV41_LAUNCH_PREP_CUT needs SGLANG_TPU_DSV41_HOST_PAD_PREP",
        ),
        (
            not tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.get()
            and not _tp8_layout_host_engram(),
            "the Engram device history is off (SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY)",
        ),
    ]
    refused += [reason for failed, reason in reasons if failed]
    if refused:
        raise ValueError(
            "SGLANG_TPU_DSV41_LAUNCH_PREP_CUT / SGLANG_TPU_DSV41_HOST_PAD_PREP serve "
            "only the DSpark DP8 / DP16 / TP8-layout deployments; "
            "refused because " + "; ".join(refused) + ". Unset them."
        )


def check_relay_pad_config(*, model_runner: Any, carries_draft_state: bool) -> None:
    """Refuse SGLANG_TPU_DSV41_RELAY_PAD outside the DSpark DP8 deployment and the
    TP8 layout with the Engram device history (_attn_tp_host_cut_layout; the
    direct tracer, the Engram device history, no Engram verify split), with overlap scheduling and no static-verify relay
    (SGLANG_OPT_DSV41_DSPARK_POST_FOLD) or per-request draft carry: the padded relay
    replaces only the FutureMap rows that worker's decode reads, and its decode
    launch takes the device history's commit."""
    from sglang.srt.environ import envs as core_envs
    from sglang.srt.runtime_context import get_exec, get_schedule

    refused = _deployment_refusals(
        is_v41=is_deepseek_v41(model_runner),
        spec_algorithm=model_runner.spec_algorithm,
        is_draft_worker=model_runner.is_draft_worker,
        relay=True,
    )
    tracer = get_exec().graph.tpu_compile_tracer
    reasons = [
        (
            # The shared whitelist admits the TP8 layout for the relay pad only
            # with the Engram device history (_attn_tp_host_cut_layout).
            _serves_tp8_layout() and not _tp8_engram_device_history(),
            "the TP8 layout serves the relay pad only with the Engram device "
            "history (SGLANG_TPU_DSV41_ENGRAM_HBM on and "
            "SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY): its decode launch takes "
            "the history's verify commit (EngramDeviceHistory.commit_op), which "
            "host Engram has not "
            "(RELAY_AT_STEP_START and EAGER_INT32_INPUTS need the relay pad)",
        ),
        (
            # Its relay extend serves TP-deterministic draws only: without them
            # the sync broadcasts the sampled rows unpadded (no cap rows to relay).
            _serves_tp8_layout()
            and not tpu_envs.SGLANG_TPU_SPEC_TARGET_TP_DETERMINISTIC.get(),
            "the TP8 layout's relay pad needs TP-deterministic extend draws "
            "(SGLANG_TPU_SPEC_TARGET_TP_DETERMINISTIC): its extend relays the "
            "TP-deterministic draw's cap rows (_sync_target_tokens_at_cap), warmed only so",
        ),
        (tracer != "direct", f"the compile tracer is {tracer!r}, not 'direct'"),
        (
            not tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.get(),
            "the Engram device history is off (SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY)",
        ),
        (
            not core_envs.SGLANG_ENABLE_TORCH_COMPILE.get(),
            "torch compile is off (the relay runs as compiled ops)",
        ),
        (get_schedule().disable_overlap_schedule, "overlap scheduling is off"),
        (
            core_envs.SGLANG_OPT_DSV41_DSPARK_POST_FOLD.get(),
            "SGLANG_OPT_DSV41_DSPARK_POST_FOLD is on",
        ),
        (carries_draft_state, "the draft relays a per-request carry"),
    ]
    refused += [reason for failed, reason in reasons if failed]
    if refused:
        raise ValueError(
            "SGLANG_TPU_DSV41_RELAY_PAD serves only the DSpark DP8 deployment and "
            "the TP8 layout with the Engram device history; "
            "refused because " + "; ".join(refused) + ". Unset it."
        )


def _refuse_extend_sample_cut_on_tp8() -> None:
    """SGLANG_TPU_DSV41_EXTEND_SAMPLE_CUT is refused on the TP8 layout, always,
    whatever SGLANG_TPU_SPEC_TARGET_TP_DETERMINISTIC says: the
    layout's prompt-first-token draw is TP-deterministic, and the
    spec worker's extend-sampling warmup does not warm the cut softmax + hashed
    draw, so serving would compile them. One exact rule, no worker state read at
    policy init."""
    if _serves_tp8_layout():
        raise ValueError(
            "SGLANG_TPU_DSV41_EXTEND_SAMPLE_CUT is refused on the TP8 layout: "
            "its extend draws are TP-deterministic, and warmup does not "
            "precompile the cut softmax + hashed draw. Unset it."
        )


def _tp_draw_extends() -> bool:
    """SGLANG_TPU_SPEC_TARGET_TP_DETERMINISTIC on a layout whose spec worker draws
    the prompt's first token TP-deterministically
    (TpuSpecWorker._tp_deterministic_target: the TP8 layout):
    its sample hook launches a folded-replay extend's hidden gather on its own
    before the draw (experimental_spec.sample_host_padded_grammar), so the policy
    warms that gather per extend token bucket (_warm_folded_row_gather)."""
    if not tpu_envs.SGLANG_TPU_SPEC_TARGET_TP_DETERMINISTIC.get():
        return False
    from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled

    return dsv41_tp8_layout_enabled()


def _refuse_relay_pad_off_spec_worker(spec_algorithm: Any) -> None:
    """SGLANG_TPU_DSV41_RELAY_PAD engages only through the TPU spec worker
    (check_relay_pad_config); any other V4.1 server would ignore it silently."""
    from sglang_tpu.experimental import is_experimental_spec

    if tpu_envs.SGLANG_TPU_DSV41_RELAY_PAD.get() and (
        spec_algorithm is None or not is_experimental_spec(spec_algorithm)
    ):
        raise ValueError(
            "SGLANG_TPU_DSV41_RELAY_PAD needs the TPU spec worker "
            "(SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER); unset it."
        )


def _warmup_derived_fields(forward_batch: Any) -> tuple[str, ...]:
    """The dummy batch fields serving derives right before the prep instead of
    receiving them: the local non-padded count (from the global one, when the
    batch has it) and the MROPE positions (from the positions)."""
    derived = ["mrope_positions"]
    if forward_batch.global_num_token_non_padded is not None:
        derived.append("num_token_non_padded")
    return tuple(derived)


def _warmup_source_tensors(forward_batch: Any) -> list:
    """The dummy batch's source fields: every tensor attribute of the batch and of
    its spec_info that serving receives as a buffer (everything but the derived
    fields)."""
    derived = _warmup_derived_fields(forward_batch)
    out = [v for name, v in _tensor_attrs(forward_batch).items() if name not in derived]
    out += _tensor_attrs(forward_batch.spec_info).values()
    return out


def _fuses_id_clamp(forward_batch: ForwardBatch) -> bool:
    """SGLANG_TPU_DSV41_FUSED_ID_CLAMP, for a mode with a fixed token count per
    request: a fused program is keyed by its live shapes (compiled_forward_shim's
    padding rule), and prompt lengths would make one per extend length."""
    from sglang_tpu.envs import envs as tpu_envs

    mode = forward_batch.forward_mode
    return tpu_envs.SGLANG_TPU_DSV41_FUSED_ID_CLAMP.get() and (
        mode.is_decode()
        or mode.is_idle()
        or mode.is_target_verify()
        or mode.is_draft_extend_v2()
    )


def _extend_clamp_key(ids: torch.Tensor) -> tuple:
    """FUSED_ID_CLAMP_EXTEND's warm key: the fused program's input form."""
    return int(ids.shape[0]), ids.dtype


_EXTEND_CLAMP_PENDING_WARNED: list = []


def _warn_extend_clamp_pending(rows: int) -> None:
    if not _EXTEND_CLAMP_PENDING_WARNED:
        _EXTEND_CLAMP_PENDING_WARNED.append(True)
        logger.warning(
            "[dsv41] site=fused_id_clamp_extend rows=%d used=False why=pending_ids "
            "after warmup: this rank's extend ids were still deferred, so its "
            "clamp ran per op (same ids; rank-local, no collective)",
            rows,
        )


def _compilation_frozen() -> bool:
    """Whether warmup froze compilation (set_stance("fail_on_recompile")), as
    engram_device_history._serving_frozen reads it."""
    from torch._dynamo import eval_frame

    return eval_frame._stance.stance == "fail_on_recompile"


def _tp8_layout_compiles_per_rank() -> bool:
    """Under the DSV4.1 TP8 layout (SGLANG_TPU_DSV41_TP8_LAYOUT) the graphs are
    not declared spmd_safe: the rank-int audit (test_dsv41_rank_contract) does
    not cover the attention-TP forward, and at attention DP 1 more core TP paths run
    in the graph (the embedding, whose bounds core already traces, and the MoE at
    moe_tp > 1). Until they are audited, each rank compiles its own graphs
    (conservative: correct either way); logs once."""
    from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled

    if not dsv41_tp8_layout_enabled():
        return False
    if not _TP8_PER_RANK_LOGGED:
        _TP8_PER_RANK_LOGGED.append(True)
        logger.info(
            "[dsv41] site=tp8_layout_spmd_safe used=False why=tp8_rank_ints_unaudited "
            "(each rank compiles its own graphs)"
        )
    return True


_TP8_PER_RANK_LOGGED: list = []


class DeepseekV4DecoderTpuCompilePolicy(DecoderTpuCompilePolicy):
    """Decoder policy that stages host Engram rows and DP token embeddings.

    For V4.1, ``spmd_safe`` declares the traced graphs identical across ranks,
    so ``--use-spmd-compile`` compiles each warmup once and broadcasts it.
    Rank-dependent values must reach the graph as rank inputs: attention DP and
    MoE EP offsets go through the lifted rank tensors, and every per-rank
    batch quantity (tokens, staged Engram rows, attention metadata) is a graph
    input. Verify with ``VERIFY_SPMD_SAFE=1`` before a recipe enables the
    flag: a rank-dependent constant would ship the owner rank's executable to
    every rank with no error. V4 was not verified and keeps the defaults.
    """

    # SGLANG_TPU_DSV41_LAUNCH_PREP_CUT / _HOST_PAD_PREP, read once in __init__.
    _launch_prep_cut = False
    _extend_sample_cut = False
    _extend_stage_cut = False
    _host_pad_prep = False
    # SGLANG_TPU_DSV41_FUSED_ID_CLAMP_EXTEND, read once in __init__.
    _fused_id_clamp_extend = False
    # The direct tracer's CompiledFunction of the forward (_direct_compile).
    direct_program: Any = None

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.is_v41 = is_deepseek_v41(self.model_runner)
        self.spmd_safe = self.is_v41 and not _tp8_layout_compiles_per_rank()
        model = self.model_runner.model
        # No Engram layers (DeepSeek-V4) or a NextN draft, which has no hasher.
        self._engram_hasher = (
            model.model.engram_hasher
            if self.model_runner.model_config.use_engram
            and not self.model_runner.is_draft_worker
            else None
        )
        self._embeds_outside_graph = get_parallel().attn_dp_size > 1
        # SGLANG_TPU_DSV41_EMBED_ROWS: decode / verify-sized graphs (at most
        # SGLANG_TPU_DSV41_EMBED_ROWS_MAX_TOKENS padded tokens) embed with the
        # exact row-DMA gather instead (embed_rows_in_graph); extends keep the
        # eager lookup, where the per-row kernel is slower than XLA's gather.
        self._embed_rows_max_tokens = 0
        self._embed_rows_pending = (
            self._embeds_outside_graph and tpu_envs.SGLANG_TPU_DSV41_EMBED_ROWS.get()
        )
        self._install_embed_rows()
        _refuse_relay_pad_off_spec_worker(self.model_runner.spec_algorithm)
        self._launch_prep_cut = tpu_envs.SGLANG_TPU_DSV41_LAUNCH_PREP_CUT.get()
        self._host_pad_prep = tpu_envs.SGLANG_TPU_DSV41_HOST_PAD_PREP.get()
        self._extend_sample_cut = tpu_envs.SGLANG_TPU_DSV41_EXTEND_SAMPLE_CUT.get()
        self._extend_stage_cut = tpu_envs.SGLANG_TPU_DSV41_EXTEND_STAGE_CUT.get()
        self._fused_id_clamp_extend = (
            tpu_envs.SGLANG_TPU_DSV41_FUSED_ID_CLAMP.get()
            and tpu_envs.SGLANG_TPU_DSV41_FUSED_ID_CLAMP_EXTEND.get()
        )
        if (self._extend_sample_cut or self._extend_stage_cut) and not (
            self._launch_prep_cut and self._host_pad_prep
        ):
            raise ValueError(
                "SGLANG_TPU_DSV41_EXTEND_SAMPLE_CUT / SGLANG_TPU_DSV41_EXTEND_STAGE_CUT "
                "need SGLANG_TPU_DSV41_LAUNCH_PREP_CUT and "
                "SGLANG_TPU_DSV41_HOST_PAD_PREP. Unset them."
            )
        if self._launch_prep_cut or self._host_pad_prep:
            _check_prep_flags_config(
                is_v41=self.is_v41,
                tracer=self.tracer,
                spec_algorithm=self.model_runner.spec_algorithm,
                is_draft_worker=self.model_runner.is_draft_worker,
                launch_prep_cut=self._launch_prep_cut,
                host_pad_prep=self._host_pad_prep,
            )
            if self._extend_sample_cut:
                _refuse_extend_sample_cut_on_tp8()
            # Engagement lines (one per policy: target and draft on each rank).
            logger.info(
                "[tpu] site=launch_prep cut=%s host_pad=%s draft=%s used=True",
                self._launch_prep_cut,
                self._host_pad_prep,
                self.model_runner.is_draft_worker,
            )
            if self._extend_sample_cut and not self.model_runner.is_draft_worker:
                # After the refusal check; the base policy started it off.
                from sglang_tpu.sampler import set_extend_sample_cut

                set_extend_sample_cut(True)
                logger.info("[tpu] site=extend_sample_cut used=True")
            if self._extend_stage_cut and self._engram_hasher is not None:
                if (
                    tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.get()
                    and tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM.get() != "off"
                ):
                    logger.info("[tpu] site=extend_stage_cut used=True")
                else:
                    # Its only cut is in _forward_device_history. The history is
                    # attached at the first forward only with the flag and HBM
                    # Engram layers (ENGRAM_HBM != off: the history needs them);
                    # host Engram staging has nothing to cut (the TP8 layout
                    # without HBM Engram).
                    logger.info(
                        "[tpu] site=extend_stage_cut used=False why=no_device_history"
                    )

    def install(self) -> bool:
        if self.is_v41:
            self._check_attention_tp()
        return super().install()

    def _check_attention_tp(self) -> None:
        """Under the TP8 layout: lift the rank tensors eagerly (a lazy first
        allocation inside a trace would bake a per-rank constant) and refuse
        attention-TP input scattering (it slices rows at a per-rank offset; the
        layout replicates rows). Nothing off the layout."""
        from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled

        if not dsv41_tp8_layout_enabled():
            return
        device = getattr(self.model_runner, "device", None)
        if device is not None:
            from sglang.srt.layers import dp_attention

            device = torch.device(device)
            if ("attn_tp", device) not in dp_attention._RANK_TENSORS:
                dp_attention._init_rank_tensors(device)
        # Rows are replicated on all 8 ranks; the token embedding is TP-sharded
        # in the graph (per-rank compile, spmd_safe off).
        self._refuse_attn_tp_input_scattering("the TP8 layout replicates rows")

    def _refuse_attn_tp_input_scattering(self, why: str) -> None:
        """--enable-attn-tp-input-scattered slices rows at a per-rank offset."""
        if getattr(get_parallel(), "enable_attn_tp_input_scattered", False) or getattr(
            getattr(self.model_runner, "server_args", None),
            "enable_attn_tp_input_scattered",
            False,
        ):
            raise RuntimeError(
                f"DSV4.1 {why}; --enable-attn-tp-input-scattered is not supported"
            )

    def _install_forward_shim(
        self,
        fn: Callable[..., Any],
        compiled: Callable[..., Any],
        warmup_async: Callable[..., PendingCall] | None = None,
    ) -> None:
        # Before any warmup: the bucket grid is known (install set it).
        self._check_decoder_tail_cap()
        super()._install_forward_shim(
            fn=fn, compiled=compiled, warmup_async=warmup_async
        )
        if self._engram_hasher is None:
            return
        self._check_engram_device_history()
        base = self.compiled_forward_shim
        assert base is not None
        self.compiled_forward_shim = _EngramCompiledForwardShim(
            base.fn, policy=self, warmup_async_fn=base.warmup_async_fn
        )
        setattr(self.owner, self.method_name, self.compiled_forward_shim)

    def _check_engram_device_history(self) -> None:
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41.engram_hbm import check_device_history

        if not tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.get():
            return
        check_device_history(
            max_tokens=tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_MAX_TOKENS.get(),
            largest_bucket=self._largest_forward_tokens(),
        )

    def _largest_forward_tokens(self) -> int:
        """The most token rows any forward family is padded to: extend and mixed
        (the token buckets), decode (the batch buckets) and, with speculative
        decoding, TARGET_VERIFY (the largest batch bucket times the verify width,
        forward_pad_shape / _dp_attn_prepare_padding)."""
        from sglang_tpu.compilation.spec_decode_compile_policy import (
            BaseSpecDecodeCompilePolicyMixin,
        )

        largest = self.max_padded_tokens()
        if isinstance(self, BaseSpecDecodeCompilePolicyMixin):
            assert self.b_bucketer is not None
            largest = max(largest, self.b_bucketer.max_val * self.draft_token_num)
        return largest

    def _embed_outside_graph(self, forward_batch: ForwardBatch) -> None:
        self._install_embed_rows()
        ids = forward_batch.input_ids
        if (
            forward_batch.input_embeds is None
            and isinstance(ids, torch.Tensor)
            and 0 < ids.shape[0] <= self._embed_rows_max_tokens
        ):
            embed_rows_in_graph.log_in_graph(int(ids.shape[0]))
        model = self.model_runner.model
        has_mm_inputs = (
            not self.model_runner.is_draft_worker
            and model.vision is not None
            and not forward_batch.forward_mode.is_decode()
            and not forward_batch.forward_mode.is_target_verify()
            and forward_batch.mm_inputs is not None
            and any(x is not None for x in forward_batch.mm_inputs)
        )
        if (
            not self._embeds_outside_graph
            or forward_batch.input_embeds is not None
            or (
                isinstance(forward_batch.input_ids, torch.Tensor)
                and 0 < forward_batch.input_ids.shape[0] <= self._embed_rows_max_tokens
            )
            or has_mm_inputs
            or not isinstance(forward_batch.input_ids, torch.Tensor)
            or forward_batch.input_ids.is_cuda
        ):
            return
        fallback_id, _ = self._embed_clamp()
        ids = forward_batch.input_ids
        with torch.no_grad():
            # The gather stays a program of its own: only the integer clamp fuses.
            fuse_extend = self._fuses_extend_id_clamp(forward_batch, ids)
            fuse = _fuses_id_clamp(forward_batch) or fuse_extend
            with fused_eager_ops(fuse) as fused:
                safe_ids = torch.where(
                    (ids < 0) | (ids >= engram_host._MM_PAD_SHIFT_VALUE),
                    fallback_id,
                    ids,
                )
            if fused:
                submit((safe_ids,))
                if fuse_extend and not _compilation_frozen():
                    # Warmup: this bucket's fused clamp program now exists.
                    self.__dict__.setdefault("_extend_clamp_warmed", set()).add(
                        _extend_clamp_key(ids)
                    )
            elif self._launch_prep_cut:
                self._cut_id_clamp(safe_ids)
            if fuse:
                _log_id_clamp(int(ids.shape[0]), fused)
            forward_batch.input_embeds = self._embed(safe_ids)

    def _fuses_extend_id_clamp(
        self, forward_batch: ForwardBatch, ids: torch.Tensor
    ) -> bool:
        """SGLANG_TPU_DSV41_FUSED_ID_CLAMP_EXTEND (with FUSED_ID_CLAMP): an
        extend's (or MIXED step's) id clamp as one program when its ids are a
        launched buffer (the padding already ran: per-op mode, or host padding):
        the program is then keyed by the padded token bucket, never by a prompt
        length. The EXTEND warmup runs this prep at every extend bucket and
        records each (bucket, dtype) whose region actually fused and submitted
        (_embed_outside_graph); once serving froze compilation only those fuse,
        so serving compiles no clamp program. Same ids and values: one integer
        ``where``.

        Process-static: the flags (read at init), the mode, the bucket and the
        eager mode: under a deferring eager mode (a recipe's global
        DEFER_AND_FUSE, c128 / c256) the region cannot defer, so this declines
        before looking at the ids and the extend clamp stays as before. Per
        call: whether the ids are still pending. That decline is rank-local,
        which is safe: the region holds one elementwise op and no collective,
        so ranks never wait on each other here, and either program form gives
        the same ids. It is not expected in serving: in per-op mode (c64) an
        extend's padding runs as its own program and host padding uploads a
        buffer, so the ids arrive launched. Should it fire after warmup, a
        one-time warning names it."""
        mode = forward_batch.forward_mode
        if not (
            self._fused_id_clamp_extend
            and mode.is_extend()
            and not mode.is_target_verify()
        ):
            return False
        if not _defers_now():
            return False
        frozen = _compilation_frozen()
        if pending((ids,)):
            if frozen:
                _warn_extend_clamp_pending(int(ids.shape[0]))
            return False
        if frozen:
            return _extend_clamp_key(ids) in self.__dict__.get(
                "_extend_clamp_warmed", ()
            )
        return True

    def _cut_id_clamp(self, safe_ids: torch.Tensor) -> None:
        """SGLANG_TPU_DSV41_LAUNCH_PREP_CUT: launch the id clamp (with the prep
        still pending before it) now, so the embedding gather (and a DSpark draft's
        hc_mult repeat) is always its own program over a launched ids buffer.

        Under a deferring eager mode (a recipe's global DEFER_AND_FUSE, where the
        FUSED_ID_CLAMP region does not defer and never submits) the clamp and the
        gather otherwise joined one prep program, and a queue launch landing
        between them in serving (another thread's or a host read's) split it into
        a clamp program and a gather program that warmup never built (``where`` +
        ``copy__as_strided``: the draft's embed + repeat). Warmup runs this prep, so it builds both halves at
        every bucket in serving's forms. Values are unchanged; no call when the
        clamp already ran (per-op mode)."""
        submit_pending((safe_ids,))

    # ------------------------------------------------------------------ #
    # Decoder SWA bounded replay: one shared decoder row bucket per forward
    # ------------------------------------------------------------------ #

    def _decoder_replay_on(self) -> bool:
        backend = self.model_runner.attn_backend
        return bool(getattr(backend, "decoder_replay", False))

    def _pick_decoder_rows_bucket(self, forward_batch: ForwardBatch) -> None:
        """Every DP rank runs the decoder layers on the same row bucket: the
        smallest holding the busiest rank's decoder rows (MLP-sync counts)."""
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang_tpu.models.deepseek_v41.decoder_replay import (
            decoder_rows_bucket,
            no_counts_decoder_rows_bucket,
        )

        if (
            forward_batch.forward_mode != ForwardMode.EXTEND
            or getattr(forward_batch, "decoder_rows_bucket", None) is not None
            or not self._decoder_replay_on()
        ):
            return
        token_bucket = int(forward_batch.input_ids.shape[0])
        rows = getattr(forward_batch, "global_decoder_rows", None)
        if not rows:
            if get_parallel().attn_dp_size > 1:
                # No MLP-sync counts (a dummy or warmup extend): the token bucket
                # holds any rank's rows and is the same on every rank (under
                # SGLANG_TPU_DSV41_DECODER_TAIL_CAP, 512 above 512 tokens).
                forward_batch.decoder_rows_bucket = no_counts_decoder_rows_bucket(
                    token_bucket
                )
                return
            rows = [_local_decoder_rows(forward_batch)]
        forward_batch.decoder_rows_bucket = decoder_rows_bucket(max(rows), token_bucket)

    def _extend_serving_variants(self) -> tuple[str, ...]:
        variants = super()._extend_serving_variants()
        if not self._decoder_replay_on():
            return variants
        from sglang_tpu.models.deepseek_v41.decoder_replay import (
            DECODER_ROW_BUCKETS,
        )

        # Every pure extend runs one decoder bucket; "plain" has no replay.
        decoder = ("dec0", *(f"dec{b}" for b in DECODER_ROW_BUCKETS), "decT")
        return tuple(
            v
            for variant in variants
            for v in (decoder if variant == "plain" else (variant,))
        )

    def _extend_serving_variants_at(self, num_tokens: int) -> tuple[str, ...]:
        variants = super()._extend_serving_variants_at(num_tokens)
        if not self._decoder_replay_on():
            return variants
        from sglang_tpu.models.deepseek_v41.decoder_replay import (
            decoder_tail_capped,
        )

        if not decoder_tail_capped(num_tokens):
            return variants
        # SGLANG_TPU_DSV41_DECODER_TAIL_CAP: no full-width decoder bucket here.
        return tuple(v for v in variants if v != "decT")

    def _check_decoder_tail_cap(self) -> None:
        """Refuse to boot a SGLANG_TPU_DSV41_DECODER_TAIL_CAP server whose
        capped token buckets could see more than 512 decoder rows; log the
        engagement line once per process."""
        global _LOGGED_DECODER_TAIL_CAP
        if self.model_runner.is_draft_worker or not self._decoder_replay_on():
            return
        from sglang.srt.runtime_context import get_schedule
        from sglang.srt.speculative.mixed_verify import mixed_verify_enabled
        from sglang_tpu.models.deepseek_v41.decoder_replay import (
            DECODER_ROW_BUCKETS,
            check_decoder_tail_cap,
            decoder_tail_cap_on,
        )

        if not decoder_tail_cap_on():
            return
        assert self.t_bucketer is not None and self.b_bucketer is not None
        mixed_verify = mixed_verify_enabled()
        capped = check_decoder_tail_cap(
            self.t_bucketer.buckets,
            prefill_max_requests=get_schedule().prefill_max_requests,
            # With mixed verify steps every running rank verifies (a step is an
            # extend only when no rank verifies); otherwise a peer's extend can
            # turn a decode batch into an extend.
            max_decode_rows=(
                None
                if mixed_verify or get_parallel().attn_dp_size <= 1
                else self.b_bucketer.max_val
            ),
        )
        if _LOGGED_DECODER_TAIL_CAP:
            return
        _LOGGED_DECODER_TAIL_CAP = True
        cap = max(DECODER_ROW_BUCKETS)
        logger.info(
            "SGLANG_TPU_DSV41_DECODER_TAIL_CAP engagement: token buckets %s skip "
            "decT (decoder buckets 0/%s only, > %d rows raise); buckets <= %d "
            "keep decT; prefill_max_requests=%s",
            capped,
            "/".join(map(str, DECODER_ROW_BUCKETS)),
            cap,
            cap,
            get_schedule().prefill_max_requests,
        )

    def _make_warmup_inputs(self, *, num_tokens: int, variant: str = "plain", **kwargs):
        if not variant.startswith("dec"):
            return super()._make_warmup_inputs(
                num_tokens=num_tokens, variant=variant, **kwargs
            )
        args, kw = super()._make_warmup_inputs(
            num_tokens=num_tokens, variant="plain", **kwargs
        )
        forward_batch = kw["forward_batch"] if "forward_batch" in kw else args[2]
        bucket = variant[len("dec") :]
        forward_batch.decoder_rows_bucket = (
            num_tokens if bucket == "T" else min(int(bucket), num_tokens)
        )
        # The dummy's rows fill the bucket at most (compile shape only).
        forward_batch.decoder_replay_warmup = True
        return args, kw

    def _direct_compile_specialization_key(
        self, attention_metadata: Any, *args: Any, **kwargs: Any
    ) -> tuple[Any, ...]:
        key = super()._direct_compile_specialization_key(
            attention_metadata, *args, **kwargs
        )
        from sglang_tpu.models.deepseek_v41 import attention_backend as _ab

        if _ab.TAIL_WRITER_FIELDS_ON:
            # SGLANG_TPU_DSV41_WRITER_IN_TAIL: the carried writer's form (variant,
            # argument structure); None on every program without a carry.
            carry = getattr(attention_metadata, "tail_writer", None)
            key = (*key, None if carry is None else carry.key())
        if self._step_start_in_draft():
            # SGLANG_TPU_DSV41_STEP_START_IN_DRAFT: every value the carried
            # step-start bakes into the trace, and each carried tensor's form.
            from sglang_tpu.models.deepseek_v41 import draft_step_start

            key = (
                *key,
                draft_step_start.key(getattr(attention_metadata, "step_start", None)),
            )
        if self._rows_in_trace_on():
            # SGLANG_TPU_DSV41_STEP_START_IN_DRAFT, verify side: its row op inputs'
            # layout and forms, baked into its trace.
            from sglang_tpu.models.deepseek_v41 import draft_step_start

            key = (
                *key,
                draft_step_start.rows_key(
                    getattr(attention_metadata, "rows_in_trace", None)
                ),
            )
        if not self._decoder_replay_on():
            return key
        # The decoder row bucket (None: no decoder replay in this forward).
        return (*key, getattr(attention_metadata, "tail_rows", None))

    def prepare_forward_batch(self, forward_batch: ForwardBatch) -> None:
        fb_memo = forward_batch.__dict__.get(draft_fb_memo.MARK)
        if fb_memo is not None and draft_fb_memo.prepared(self, forward_batch):
            return
        if self._host_pad_prep:
            self._host_extend_rows(forward_batch)
        super().prepare_forward_batch(forward_batch)
        self._pick_decoder_rows_bucket(forward_batch)
        # Enqueue outside-graph embedding on TPU before attention planning and
        # host Engram staging so the TPU gather overlaps with overlap-token
        # resolution and NumPy row packing.
        self._embed_outside_graph(forward_batch)
        if self._launch_prep_cut:
            self.cut_launch_prep(forward_batch)
        if fb_memo is not None:
            draft_fb_memo.after_prepare(forward_batch)

    def cut_launch_prep(self, forward_batch: Any) -> None:
        """SGLANG_TPU_DSV41_LAUNCH_PREP_CUT: launch the forward's prep (the local
        non-padded count, the padding, DP counts and embedding) as one program now.
        Under a deferring eager mode it otherwise joins whatever else is pending at
        the forward's execute (a host read in between splits it differently each
        time), so serving compiled one program per arrangement and bucket after
        warmup. Only the outputs still deferred are submitted: none, no call."""
        submit_pending(_launch_prep_tensors(forward_batch))

    def _materialize_warmup_inputs(self, forward_batch: ForwardBatch) -> None:
        """Place precompile's dummy fields as serving's arrive.

        - SGLANG_TPU_DSV41_HOST_PAD_PREP: an extend serving pads on the host has
          its host fields moved there (_warms_host_padded).
        - SGLANG_TPU_DSV41_LAUNCH_PREP_CUT: the dummy fields are device ops (zeros
          / full / ones); under a deferring eager mode they would fold into the prep
          program as constants, where serving's are buffers. Launch the source
          fields only: the derived ones are rebuilt from them after the DP metadata
          (_replay_warmup_derivations), as serving derives them."""
        if self._host_pad_prep and self._warms_host_padded(forward_batch):
            for name in _HOST_PADDED_EXTEND_FIELDS:
                value = getattr(forward_batch, name)
                if isinstance(value, torch.Tensor):
                    setattr(forward_batch, name, _to_host(value))
            if self._engram_hasher is not None:
                # Serving's predecessor rows reach the device history on the host
                # (hooks: the host-rows hasher, the fold): the same branch.
                n1 = self._engram_hasher.max_ngram_size - 1
                forward_batch.engram_history = torch.zeros(
                    (int(forward_batch.seq_lens.shape[0]), n1), dtype=torch.int32
                )
        if self._launch_prep_cut:
            submit_pending(_warmup_source_tensors(forward_batch))

    def _warms_host_padded(self, forward_batch: ForwardBatch) -> bool:
        """Whether serving keeps this dummy's prompt on the host: a target extend,
        when a spec worker serves (every batch it serves is HOST_PADDED) and no
        context parallelism is configured (tpu_platform._dsv41_host_pads_prompt)."""
        from sglang_tpu.experimental import is_experimental_spec

        return (
            forward_batch.forward_mode == ForwardMode.EXTEND
            and not self.model_runner.is_draft_worker
            and is_experimental_spec(self.model_runner.spec_algorithm)
            and get_cp_strategy() is None
        )

    def _is_host_padded_batch(self, forward_batch: ForwardBatch) -> bool:
        return super()._is_host_padded_batch(forward_batch) or self._host_pads_prompt(
            forward_batch
        )

    def _host_pads_prompt(self, forward_batch: ForwardBatch) -> bool:
        """SGLANG_TPU_DSV41_HOST_PAD_PREP: the extend's prompt is on the host, put
        there by the scheduler (tpu_platform._dsv41_host_pads_prompt) or by
        precompile (_materialize_warmup_inputs). The runner keys on that placement,
        not on the sampling info: whatever batch the scheduler left on the host (a
        prefill-only one without HOST_PADDED sampling too) has its host fields and
        DP counts uploaded at the bucket. __init__ refused every other deployment;
        a host prompt from any other path fails here."""
        if not (
            self._host_pad_prep
            and forward_batch.forward_mode == ForwardMode.EXTEND
            and isinstance(forward_batch.input_ids, torch.Tensor)
            and forward_batch.input_ids.device.type == "cpu"
        ):
            return False
        if self.model_runner.is_draft_worker or get_cp_strategy() is not None:
            raise RuntimeError(
                "SGLANG_TPU_DSV41_HOST_PAD_PREP: a host prompt reached a draft or "
                "context-parallel extend, which the scheduler never leaves there"
            )
        return True

    def _host_extend_rows(self, forward_batch: ForwardBatch) -> None:
        """SGLANG_TPU_DSV41_HOST_PAD_PREP: a HOST_PADDED extend's per-request rows
        that arrive on the device at the live request count (the scheduler uploads
        seq_lens and req_pool_indices) are taken from their host mirrors, which hold
        the same values, so the shim pads them on the host and uploads the bucket.
        orig_seq_lens has no mirror and no reader past this point (direct compile
        ignores it): dropped instead of padded."""
        if forward_batch.forward_mode != ForwardMode.EXTEND or not (
            self._is_host_padded_batch(forward_batch)
        ):
            return
        seq_lens, mirror = forward_batch.seq_lens, forward_batch.seq_lens_cpu
        if (
            _on_device(seq_lens)
            and _host_mirror_of(mirror, seq_lens)
            and int(mirror.sum()) == forward_batch.seq_lens_sum
        ):
            forward_batch.seq_lens = mirror.to(seq_lens.dtype)
        rows, mirror = (
            forward_batch.req_pool_indices,
            forward_batch.req_pool_indices_cpu,
        )
        if _on_device(rows) and _host_mirror_of(mirror, rows):
            forward_batch.req_pool_indices = mirror.to(rows.dtype)
        if self.tracer == "direct" and _on_device(forward_batch.orig_seq_lens):
            forward_batch.orig_seq_lens = None

    def _replay_warmup_derivations(self, forward_batch: ForwardBatch) -> None:
        """SGLANG_TPU_DSV41_LAUNCH_PREP_CUT: derive the fields serving derives
        between its DP metadata and the prep, in serving's order, so they join the
        prep program as serving's do:
        - the MROPE positions (ForwardBatch.init_new / compute_spec_mrope_positions);
        - a verify's live rows (the spec worker's _build_verify_batch:
          set_live_verify_rows, every dummy row live), then the local non-padded
          count from the global one (ModelRunner._prepare_eager_forward_batch),
          which init_new leaves unset."""
        if not self._launch_prep_cut:
            return
        if forward_batch.mrope_positions is not None:
            forward_batch.mrope_positions = dummy_mrope_positions(
                forward_batch.positions, forward_batch.forward_mode
            )
        if forward_batch.global_num_token_non_padded is None:
            return
        forward_batch.num_token_non_padded = None
        if forward_batch.forward_mode.is_target_verify():
            from sglang_tpu.models.deepseek_v41.fused_ep_op import (
                set_live_verify_rows,
            )

            set_live_verify_rows(forward_batch, int(forward_batch.input_ids.shape[0]))
        derive_local_num_token_non_padded(forward_batch)

    def _ignored_argnames(self) -> tuple[str, ...]:
        # SGLANG_TPU_DSV41_HOST_PAD_PREP: an extend's Engram predecessor rows stay on
        # the host; the device history's stage consumes them before the compiled
        # forward (which reads the staged ids, never the rows), so they are not a
        # graph input. direct_compile rejects a host tensor among its inputs.
        # Overrides _ignored_argnames, not _extra_ignored_argnames: the speculative
        # mixins composed in front of this policy (tpu_graph_runner's
        # _augment_spec_policy) define _extra_ignored_argnames without super().
        # A folded extend's encoder-SWA row floor and kept rows are host tensors too
        # under the flag (the fold builds them beside the host prompt); the
        # attention metadata and the decoder-row plan read them on the host only.
        names = super()._ignored_argnames()
        if self._host_pad_prep:
            names = (*names, *_HOST_PAD_PREP_HOST_FIELDS)
        return names

    def materialize_dp_idle_extend(
        self, forward_batch: ForwardBatch, num_tokens: int
    ) -> bool:
        if not super().materialize_dp_idle_extend(forward_batch, num_tokens):
            return False
        if self._host_pad_prep and self._engram_hasher is not None:
            # SGLANG_TPU_DSV41_HOST_PAD_PREP: host predecessor rows, as the busy
            # ranks' and warmup's, so the device history takes their branch (host
            # pad, bucket upload) instead of an unwarmed history gather. The dummy
            # request sits in pool row 0 (padding) and its outputs are discarded.
            forward_batch.engram_history = torch.zeros(
                (1, self._engram_hasher.max_ngram_size - 1), dtype=torch.int32
            )
        return True

    def _dp_idle_extend_device(self, forward_batch: ForwardBatch) -> torch.device:
        # An idle DP rank's dummy request spans the busiest rank's live tokens;
        # built on the device, it compiles per extend length on every idle rank.
        # A HOST_PADDED batch pads it on the host and uploads it at the bucket
        # (_upload_host_padded_inputs), as the busy ranks' inputs.
        sampling_info = forward_batch.sampling_info
        if sampling_info is not None and is_host_padded(sampling_info):
            return torch.device("cpu")
        return super()._dp_idle_extend_device(forward_batch)

    def _install_embed_rows(self) -> None:
        """SGLANG_TPU_DSV41_EMBED_ROWS, once the embedding module exists (a DSpark
        draft shares the target's, bound after construction): retried before
        each forward until installed."""
        if not self._embed_rows_pending:
            return
        model = self.model_runner.model
        embedding = (
            model.embed_tokens
            if isinstance(model, DeepseekV4ForCausalLMDSpark)
            else model.get_input_embeddings()
        )
        if embedding is None:
            return
        self._embed_rows_pending = False
        fallback_id, sentinel_from = self._embed_clamp()
        if embed_rows_in_graph.install(embedding, fallback_id, sentinel_from):
            self._embed_rows_max_tokens = (
                tpu_envs.SGLANG_TPU_DSV41_EMBED_ROWS_MAX_TOKENS.get()
            )

    def _embed_clamp(self) -> tuple[int, int]:
        """(fallback id, first sentinel id) of the token-id clamp before embedding."""
        config = self.model_runner.model_config.hf_config
        image_token_id = (
            config.image_token_id
            if config.model_type == "deepseek_v41" and config.vision_n_layers > 0
            else None
        )
        fallback_id = (
            image_token_id
            if image_token_id is not None and 0 <= image_token_id < config.vocab_size
            else config.engram_pad_token_id
        )
        return fallback_id, engram_host._MM_PAD_SHIFT_VALUE

    def _embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        model = self.model_runner.model
        if isinstance(model, DeepseekV4ForCausalLMDSpark):
            # As forward_embed: the draft's stages read hc_mult copies per token.
            return (
                model.embed_tokens(input_ids).unsqueeze(1).repeat(1, model.hc_mult, 1)
            )
        return model.get_input_embeddings()(input_ids)

    def precompile(self) -> list[PendingCall]:
        pending = super().precompile()
        if (
            self._extend_sample_cut or _tp_draw_extends()
        ) and not self.model_runner.is_draft_worker:
            pending.append(PendingCall(self._warm_folded_row_gather))
        return pending

    def _warm_folded_row_gather(self) -> None:
        """SGLANG_TPU_DSV41_LAUNCH_PREP_CUT (EXTEND_SAMPLE_CUT) or TP-deterministic
        extend draws (_tp_draw_extends): the folded-row hidden gather of an
        extend (hooks.drop_tpu_dsv41_folded_rows) at every extend token bucket, cut
        as the extend's sample cuts it (experimental_spec._sample_extend_with_cuts,
        or the TP-deterministic draw branch of sample_host_padded_grammar):
        op-level, through the same hook, on a buffer of the DSpark target hidden's
        shape (one hidden_size slot per captured layer)."""
        from types import SimpleNamespace

        from sglang_tpu.models.deepseek_v41 import hooks

        layers = self.model_runner.model.model.dspark_layers_to_capture
        if not layers:
            return
        width = len(layers) * self.model_runner.model_config.hf_config.hidden_size
        device = self.model_runner.device
        with torch.no_grad():
            for tokens in sorted({t for t, _ in self._extend_compile_shapes()}):
                output = SimpleNamespace(
                    hidden_states=torch.zeros(
                        (tokens, width), dtype=self.model_runner.dtype
                    ).to(device),
                    hidden_states_token_indices=None,
                    last_hidden_states=None,
                )
                folded = SimpleNamespace(
                    keep_rows=torch.arange(tokens, dtype=torch.int64),
                    num_rows=tokens,
                )
                hooks.drop_tpu_dsv41_folded_rows(
                    None, logits_output=output, folded=folded
                )
                submit_pending((output.hidden_states,))

    def _supports_async_warmup(self) -> bool:
        # The DSpark draft forward is one compiled program (no eager logits
        # coordinator), so its block warmups can join the shared SPMD compile.
        return super()._supports_async_warmup() or (
            self.is_v41 and self.model_runner.is_draft_worker
        )

    def _step_start_in_draft(self) -> bool:
        """The draft runner's program carries the busy step-start op
        (SGLANG_TPU_DSV41_STEP_START_IN_DRAFT): the flag (rank-identical) on a
        DeepSeek-V4.1 draft runner."""
        cached = self.__dict__.get("_step_start_in_draft_on")
        if cached is None:
            cached = self.__dict__["_step_start_in_draft_on"] = bool(
                self.is_v41
                and self.model_runner.is_draft_worker
                and tpu_envs.SGLANG_TPU_DSV41_STEP_START_IN_DRAFT.get()
            )
        return cached

    def _rows_in_trace_on(self) -> bool:
        """The target (verify) runner builds its rows in its own program
        (SGLANG_TPU_DSV41_STEP_START_IN_DRAFT): the flag on a DeepSeek-V4.1 target."""
        cached = self.__dict__.get("_rows_in_trace_flag")
        if cached is None:
            cached = self.__dict__["_rows_in_trace_flag"] = bool(
                self.is_v41
                and not self.model_runner.is_draft_worker
                and tpu_envs.SGLANG_TPU_DSV41_STEP_START_IN_DRAFT.get()
            )
        return cached

    def _direct_compile(self, fn):
        if self._step_start_in_draft():
            fn = _with_step_start(fn)
        if self.is_v41:
            from sglang_tpu.models.deepseek_v41.direct_tracer import (
                prepare_direct_compile,
            )

            prepare_direct_compile(self)
        cut = _split_cut_layer(self)
        if cut is not None:
            call, warmup_async = self._direct_compile_split(fn, cut)
            # Two programs per forward: nothing to run commit_in_verify in.
            self.direct_program = None
        else:
            call, warmup_async = super()._direct_compile(fn)
            # The forward's one CompiledFunction (models/deepseek_v41/commit_in_verify.py).
            self.direct_program = call.direct_compiled
            if (
                self.is_v41
                and self.model_runner.is_draft_worker
                and tpu_envs.SGLANG_TPU_DSV41_LEAN_DRAFT.get()
            ):
                from sglang_tpu.models.deepseek_v41 import lean_draft

                lean_draft.register_program(call.direct_compiled)
        if self._engram_hasher is None or not engram_host.shared_host_tables(
            self.model_runner.model
        ):
            return call, warmup_async
        return _carrying_engram(call), _carrying_engram(warmup_async)

    def _direct_compile_split(self, fn, cut: int):
        """SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT: the target forward as two compiled
        programs cut before decoder layer ``cut`` (layer_split.LayerSplit). The head
        writes the carry into fixed-size buffers kept in the donated KV state
        (_SplitCarryKVPool) and the tail reads them, so neither program takes the
        other's outputs: each traces, submits and verifies on its own (shared SPMD
        warmup executes only after the join). Every launch runs both, in order, on
        every rank."""
        from sglang_tpu.models.deepseek_v41 import layer_split as split_mod
        from sglang_tpu.models.deepseek_v41.layer_split import LayerSplit, SplitHeadDone

        core = self.model_runner.model.model
        # Built on first use (trace, launch or pool state), not here: install()
        # compiles before the token buckets that size the carry are set.
        self._split_carry_factory = lambda: self._split_carry_buffers(core, cut)

        def carry_dict():
            return self._split_carry_buffers(core, cut).as_dict()

        def fn_head(input_ids, positions, forward_batch, *args, **kwargs):
            core.layer_split = LayerSplit("head", cut, buffers=carry_dict())
            try:
                # Also here: a forward off the pre-from-prev path never reaches the
                # layer-loop hook that checks it.
                split_mod.check(core, core.layer_split)
                fn(input_ids, positions, forward_batch, *args, **kwargs)
            except SplitHeadDone as done:
                # The head's layer loop stored the carry and ended the forward.
                return done.output
            finally:
                core.layer_split = None
            raise RuntimeError("The LayerSplit head forward did not reach the cut")

        def fn_tail(input_ids, positions, forward_batch, *args, **kwargs):
            core.layer_split = LayerSplit("tail", cut, buffers=carry_dict())
            try:
                split_mod.check(core, core.layer_split)
                return fn(input_ids, positions, forward_batch, *args, **kwargs)
            finally:
                core.layer_split = None

        call_head, warm_head = super()._direct_compile(
            fn_head, name=f"{self.name}/head"
        )
        call_tail, warm_tail = super()._direct_compile(
            fn_tail, name=f"{self.name}/tail"
        )
        # SGLANG_TPU_DSV41_WRITER_IN_TAIL: the tail with the draft KV writer at its
        # end, one more program over the target and the draft (None when off).
        call_tail_writer, warm_tail_writer = self._tail_writer_program(fn_tail)
        if call_tail_writer is not None:
            # The spec worker's per-step gate (tail_writer.ready) carries only then.
            self.model_runner._tail_writer_ready = True
        _log_split_cut(self.name, cut)

        def tail_call():
            """The tail program for this launch: the writer form when the spec
            worker left a carry (tail_writer.take_pending), else the plain tail."""
            from sglang_tpu.models.deepseek_v41 import tail_writer

            carry = tail_writer.take_pending()
            if carry is None:
                return call_tail
            if call_tail_writer is None:
                raise RuntimeError(
                    "WRITER_IN_TAIL: a writer carry is pending but this verify "
                    "policy built no tail+writer program"
                )
            return _carrying_tail_writer(carry, call_tail_writer)

        def call(*args, **kwargs):
            # Decided at the first call (warmup), once buckets and shards exist.
            staged = self._split_staging(core, cut)
            if staged is None:  # phase 1: the tail reads the cut layer from HBM
                if tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_GUARD.get():
                    _log_guard_inert(self.name)
                run_tail = tail_call()
                call_head(*args, **kwargs)
                return run_tail(*args, **kwargs)
            staging, index = staged
            run_tail = tail_call()
            # The cut layer's ids (device-hashed, queued before this call) go to
            # the host now, so the gather overlaps the head program.
            ids = _engram_carried()[1][index]
            padded = int(args[0].shape[0])
            guard = self._split_guard(staging)
            if guard is not None:
                return _guarded_split_step(
                    guard,
                    staging,
                    index,
                    ids,
                    padded,
                    call_head,
                    run_tail,
                    self.name,
                    args,
                    kwargs,
                )
            ticket = staging.begin(ids, padded_tokens=padded)
            try:
                call_head(*args, **kwargs)
                head_done = staging.make_consumer_event()  # behind the head
                head_queued = time.monotonic_ns()
                rows = _split_tail_rows(ticket)
                _split_timing(staging).observe(padded, head_done, head_queued)
            except BaseException:
                _release_keeping_error(
                    ticket.abort
                )  # the tail has not read the rows yet
                raise
            try:
                out = _with_cut_rows(index, rows, run_tail, *args, **kwargs)
                event = staging.make_consumer_event()
                ticket.record_consumer(event if event is not None else out)
            except BaseException:
                # Through the consumer recording: a slot left STAGED is never reused.
                _release_keeping_error(
                    ticket.consumer_failed
                )  # the slot may be read: quarantined
                raise
            _log_split_staging(staging)
            return out

        def warmup_async(*args, **kwargs):
            from sglang_tpu.models.deepseek_v41 import tail_writer

            # WRITER_IN_TAIL warmup of a writer form: the tail+writer program in place
            # of the tail, submitted with the carry on the metadata and re-pinned on
            # it at the deferred wait (after a shared-compile join), as the staged
            # rows are (_with_engram).
            carry = tail_writer.take_pending()
            if carry is None:
                warm_t = warm_tail
            elif warm_tail_writer is None:
                raise RuntimeError(
                    "WRITER_IN_TAIL: a writer carry is pending but this verify "
                    "policy built no tail+writer program"
                )
            else:
                warm_t = _carrying_tail_writer_warm(carry, warm_tail_writer)
            staged = self._split_staging(core, cut)
            if staged is None:
                # Both submitted now, against this call's metadata; executed in order.
                head = warm_head(*args, **kwargs)
                tail = warm_t(*args, **kwargs)
                return PendingCall(lambda: (head.wait(), tail.wait())[1])
            staging, index = staged
            # As the first call() does: the guard's null rows, deadline worker and
            # topology check are built at warmup, not at the first serving step.
            self._split_guard(staging)
            # The serving sequence, so eager work (the ids copy forcing the hash
            # op) is flushed at the same boundaries: begin before the head, rows
            # after it, the tail on the slot buffer. Values do not matter here.
            metadata = get_forward_context().attn_backend.forward_metadata
            carried = metadata.engram
            ticket = staging.begin(
                carried[1][index], padded_tokens=int(args[0].shape[0])
            )
            try:
                head = warm_head(*args, **kwargs)
                rows = _split_tail_rows(ticket)
            except BaseException:
                _release_keeping_error(ticket.abort)
                raise
            try:
                tail = _with_engram(carried, index, rows, warm_t, *args, **kwargs)
                event = staging.make_consumer_event()
                ticket.record_consumer(event if event is not None else rows)
            except BaseException:
                _release_keeping_error(
                    ticket.consumer_failed
                )  # the slot may be read: quarantined
                raise

            def run():
                head.wait()
                # Re-pin the tail's rows on the metadata object this call's
                # artifact retains (deferred binding without shared SPMD).
                out = _with_engram(carried, index, rows, tail.wait, metadata=metadata)
                # The consumer event above predates this deferred launch: drain
                # it so no serving upload overwrites a slot it still reads.
                done = staging.make_consumer_event()
                if done is not None:
                    done.synchronize()
                return out

            return PendingCall(run)

        return call, warmup_async

    def _tail_writer_program(self, fn_tail):
        """SGLANG_TPU_DSV41_WRITER_IN_TAIL: ``fn_tail`` with the draft KV writer at
        its end (tail_writer.run_writer on the forward's output, the carry read from
        the traced metadata), compiled over the target and the draft model with the
        draft's KV pool in the donated state. None unless the spec worker attached
        its draft worker on the target model runner (tail_writer.attach), before the
        compile policy is installed."""
        draft_worker = getattr(self.model_runner, "_tail_writer_draft", None)
        if draft_worker is None:
            return None, None
        from sglang_tpu.models.deepseek_v41 import tail_writer

        draft_runner = draft_worker.model_runner

        def fn_tail_writer(input_ids, positions, forward_batch, *args, **kwargs):
            out = fn_tail(input_ids, positions, forward_batch, *args, **kwargs)
            metadata = get_forward_context().attn_backend.forward_metadata
            carry = getattr(metadata, "tail_writer", None)
            if carry is None:
                raise RuntimeError("the tail+writer program traced without a carry")
            _log_traced_tail_writer(self.name, carry.variant)
            return tail_writer.with_writer(
                out, tail_writer.run_writer(draft_worker, out, carry)
            )

        from sglang_tpu.models.deepseek_v41.direct_tracer import (
            discover_extra_tensor_attrs,
        )

        model = _TargetAndDraft(self.model_runner.model, draft_runner.model)
        # The draft's plain tensor attrs as its own policy registers them
        # (direct_tracer.prepare_direct_compile), discovered here: the target's
        # policy installs before the draft's.
        draft_extras, _ = discover_extra_tensor_attrs(draft_runner.model)
        extra = tuple(
            f"target.{a}" for a in self.get_model_extra_tensor_attrs()
        ) + tuple(f"draft.{a}" for a in draft_extras)
        pool = _WriterKVPool(
            primary=self.get_direct_compile_kv_pool(),
            draft_pool=draft_runner.token_to_kv_pool,
        )
        # What the program baked of the draft, checked against the draft policy
        # once it is installed (block_spec_worker._warmup_tail_writer).
        self.model_runner._tail_writer_draft_baked = (
            frozenset(draft_extras),
            draft_runner.token_to_kv_pool,
        )
        return super()._direct_compile(
            fn_tail_writer,
            name=f"{self.name}/tail+writer",
            model=model,
            model_extra_tensor_attrs=extra,
            kv_pool=pool,
        )

    def _split_staging(self, core, cut: int):
        """(SplitStaging, hash index) when the cut layer's table stays on the host
        (SGLANG_TPU_DSV41_ENGRAM_HBM=first with the device history): the split
        stages its rows during the head. None when the layer is served from HBM."""
        cached = getattr(self, "_split_staging_cache", None)
        if cached is not None:
            return cached or None
        embed = getattr(core.layers[cut].engram, "embed", None)
        if (
            embed is None
            or getattr(embed, "tpu_hbm_op", None) is not None
            # Without the device history the coordinator stages the cut layer's
            # packed rows itself (there are no device-hashed ids to stage from).
            or not tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.get()
        ):
            self._split_staging_cache = ()
            return None
        if tpu_envs.SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY.get():
            raise ValueError(
                "SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT with a host cut layer needs the "
                "verify ids hashed before the head program: turn "
                "SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY off"
            )
        from sglang_tpu.models.deepseek_v41.engram_split_staging import SplitStaging

        engram_host.shared_host_embeddings(self.model_runner.model)  # tags the index
        index = embed.tpu_hash_index
        staging = SplitStaging(
            embed,
            buckets=self._split_token_buckets(),
            device=core.embed_tokens.weight.device,
            threads=tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_STAGING_THREADS.get(),
            heads=int(self._engram_hasher.offsets.shape[1]),  # hash columns
            early=tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_STAGING_EARLY.get(),
        )
        seconds = staging.prefault()
        logger.info(
            "[dsv41] site=engram_split_staging used=True layer=%d index=%d "
            "buckets=%s threads=%d early=%s prefault_s=%.2f",
            cut,
            index,
            staging.buckets,
            staging.threads,
            staging.early,
            seconds,
        )
        self._split_staging_cache = (staging, index)
        return self._split_staging_cache

    def _split_guard(self, staging):
        """SGLANG_TPU_DSV41_ENGRAM_SPLIT_GUARD: this rank's SplitStepGuard, or
        None. Built at warmup (the first call(), or warmup_async()): the null rows
        of every bucket and, with a deadline, the staging's deadline worker."""
        if not tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_GUARD.get():
            return None
        guard = getattr(self, "_split_guard_cache", None)
        if guard is not None:
            return guard
        from sglang_tpu.models.deepseek_v41.engram_split_guard import (
            SplitStepGuard,
            register,
        )

        if get_parallel().attn_tp_size != 1:
            raise ValueError(
                "SGLANG_TPU_DSV41_ENGRAM_SPLIT_GUARD serves attention TP 1 (one "
                "scheduler per attention-DP rank) only; got attention TP "
                f"{get_parallel().attn_tp_size}"
            )
        if get_parallel().pp_size != 1:
            # The guard's step failure and shutdown are per scheduler; a pipeline
            # stage's peers would not see them.
            raise ValueError(
                "SGLANG_TPU_DSV41_ENGRAM_SPLIT_GUARD needs pipeline parallelism off; "
                f"got pp_size {get_parallel().pp_size}"
            )
        for bucket in staging.buckets:
            staging.null_rows(bucket)
        deadline = tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_GUARD_DEADLINE_S.get()
        if deadline > 0:
            staging.start_deadline_worker()
        guard = SplitStepGuard(
            null_rows=staging.null_rows,
            persistent_after=tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_GUARD_PERSISTENT_AFTER.get(),
            deadline_s=deadline if deadline > 0 else None,
        )
        logger.info(
            "[tpu] site=engram_split_guard used=True persistent_after=%d deadline_s=%s "
            "null_rows_buckets=%s",
            guard.persistent_after,
            guard.deadline_s,
            staging.buckets,
        )
        register(guard)
        self._split_guard_cache = guard
        return guard

    def _split_token_buckets(self) -> list[int]:
        """Every padded token count a target forward compiles: the token and batch
        buckets and, with speculative decoding, batch buckets x the verify width."""
        from sglang_tpu.compilation.spec_decode_compile_policy import (
            BaseSpecDecodeCompilePolicyMixin,
        )

        buckets = set(self.t_bucketer.buckets) | set(self.b_bucketer.buckets)
        if isinstance(self, BaseSpecDecodeCompilePolicyMixin):
            buckets |= {b * self.draft_token_num for b in self.b_bucketer.buckets}
        return sorted(buckets)

    def _split_carry_buffers(self, core, cut: int) -> _SplitCarry:
        carry = getattr(self, "_split_carry", None)
        if carry is None:
            device = core.embed_tokens.weight.device
            n_aux = sum(1 for i in (core.dspark_layers_to_capture or ()) if i < cut)
            from sglang.srt.layers.moe import get_moe_a2a_backend

            dp_ids = get_parallel().attn_dp_size > 1 and get_moe_a2a_backend().is_none()
            # Every forward family's padded rows, incl. TARGET_VERIFY's batch x width.
            rows = self._largest_forward_tokens()
            carry = _SplitCarry(
                rows=rows,
                hc=core.hc_mult,
                hidden=core.hidden_size,
                dtype=core.embed_tokens.weight.dtype,
                n_aux=n_aux,
                # The global DP buffer holds every attention-DP rank's padded rows.
                ids_len=(rows * get_parallel().attn_dp_size if dp_ids else 0),
                device=device,
            )
            self._split_carry = carry
        return carry

    def get_direct_compile_kv_pool(self):
        pool = super().get_direct_compile_kv_pool()
        if getattr(self, "_split_carry_factory", None) is None:
            return pool
        # One wrapper for the head and the tail: KV handbacks on a pool share its
        # installed-output table, as both phases of one forward should.
        wrapper = getattr(self, "_split_kv_pool", None)
        if wrapper is None or wrapper._kv_pool is not pool:
            wrapper = _SplitCarryKVPool(kv_pool=pool, carry=self._split_carry_factory)
            self._split_kv_pool = wrapper
        return wrapper


class _SplitCarry:
    """SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT: the head-to-tail carry's fixed-size
    device buffers (rows = the largest padded batch): residual [R, hc, H], pre
    [R, hc] f32, the head's DSpark captures [R, H] each, and the gathered
    input_ids_global when attention DP gathers them. Kept in the donated KV state."""

    def __init__(self, *, rows, hc, hidden, dtype, n_aux, ids_len, device):
        self.residual = torch.zeros((rows, hc, hidden), dtype=dtype, device=device)
        self.pre = torch.zeros((rows, hc), dtype=torch.float32, device=device)
        self.aux = [
            torch.zeros((rows, hidden), dtype=dtype, device=device)
            for _ in range(n_aux)
        ]
        self.ids = (
            torch.zeros((ids_len,), dtype=torch.int32, device=device)
            if ids_len
            else None
        )

    def tensors(self) -> list[torch.Tensor]:
        out = [self.residual, self.pre, *self.aux]
        return out + ([self.ids] if self.ids is not None else [])

    def set_tensors(self, tensors: list[torch.Tensor]) -> None:
        n = 2 + len(self.aux)
        self.residual, self.pre = tensors[0], tensors[1]
        self.aux = list(tensors[2:n])
        if self.ids is not None:
            self.ids = tensors[n]

    def as_dict(self) -> dict:
        d = {"residual": self.residual, "pre": self.pre, "aux": list(self.aux)}
        if self.ids is not None:
            d["input_ids_global"] = self.ids
        return d

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.tensors())


class _SplitCarryKVPool:
    """KVPool over the KV state followed by the split carry's buffers (the head
    writes them in place inside its program; direct_compile carries the writes as
    state and hands the buffers back, as for the top-k capture caches)."""

    def __init__(self, *, kv_pool, carry) -> None:
        """``carry``: the _SplitCarry, or a callable building it on first use."""
        self._kv_pool = kv_pool
        self._carry_or_factory = carry
        # KV swap handback (kv_handback): get_state is a fresh list and set_state
        # only stores the given tensors, so the wrapper keeps the pool's opt-in;
        # without it every split step would hand the KV state back by copy_.
        self.supports_kv_swap = getattr(kv_pool, "supports_kv_swap", False) is True

    @property
    def _carry(self) -> _SplitCarry:
        carry = self._carry_or_factory
        if not isinstance(carry, _SplitCarry):
            carry = self._carry_or_factory = carry()
        return carry

    def __getattr__(self, name):
        # Everything else (after_first_kv_swap, ...) is the KV pool's.
        if name.startswith("__") or name in ("_kv_pool", "_carry_or_factory"):
            raise AttributeError(name)
        return getattr(self._kv_pool, name)

    def get_state(self) -> list[torch.Tensor]:
        return [*self._kv_pool.get_state(), *self._carry.tensors()]

    def set_state(self, state: list[torch.Tensor]) -> None:
        n = len(self._carry.tensors())
        self._kv_pool.set_state(state[:-n])
        self._carry.set_tensors(state[-n:])


def _split_cut_layer(policy) -> int | None:
    """SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT: the target's cut layer (the last Engram
    layer, model layer 14), or None (env off, the draft, or fewer than two Engram
    layers)."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT.get():
        return None
    if getattr(policy, "_engram_hasher", None) is None:
        return None  # not the Engram target (the DSpark draft has no Engram)
    core = getattr(policy.model_runner.model, "model", None)
    layers = getattr(core, "layers", None)
    if layers is None:
        return None
    engram_layers = [
        i
        for i, layer in enumerate(layers)
        if getattr(layer, "engram", None) is not None
    ]
    if len(engram_layers) < 2:
        return None
    return engram_layers[-1]


@functools.cache
def _log_guard_inert(name: str) -> None:
    """SPLIT_GUARD is set but the cut layer is read from HBM (no host staging):
    nothing for the guard to do."""
    logger.info(
        "[tpu] site=engram_split_guard used=False graph=%s why=no_host_staging", name
    )


@functools.cache
def _log_split_cut(name: str, cut: int) -> None:
    logger.info(
        "[tpu] site=engram_split_cut used=True graph=%s cut_layer=%d", name, cut
    )


def _with_step_start(fn):
    """SGLANG_TPU_DSV41_STEP_START_IN_DRAFT: the draft forward with the busy
    step-start op inside its trace. Runs inside trace_forward, after the traced
    metadata is bound: a metadata carrying ``step_start`` has it expanded
    (draft_step_start.expand: the held relay, select_step_rows_packed, the draft
    row fields), the row fields written into the metadata as the compiled row op's
    outputs are mapped, the draft block's ids / positions / slots / lengths put in
    place of the batch's placeholders, and the relayed state + StepStartRows
    returned with the draft output. A metadata without a carry runs ``fn`` as is."""
    from sglang_tpu.models.deepseek_v41 import (
        attention_backend,
        draft_step_start,
        draft_verify_tokens,
    )

    @functools.wraps(fn)
    def run(input_ids, positions, forward_batch, *args, **kwargs):
        metadata = get_forward_context().attn_backend.forward_metadata
        carry = getattr(metadata, "step_start", None)
        if carry is None:
            return fn(input_ids, positions, forward_batch, *args, **kwargs)
        _log_traced_step_start(
            "draft", getattr(carry, "held", None), getattr(carry, "layout", None)
        )
        expanded = draft_step_start.expand(carry, attention_backend._row_fields_tensors)
        attention_backend.fill_row_fields(metadata, expanded.draft_fields)
        block = expanded.start.draft_inputs
        forward_batch.input_ids = block.input_ids
        forward_batch.positions = block.positions
        forward_batch.out_cache_loc = block.cache_locs
        forward_batch.seq_lens = block.seq_lens
        forward_batch.extend_prefix_lens = block.extend_prefix_lens
        forward_batch.extend_seq_lens = block.extend_seq_lens
        out = fn(block.input_ids, block.positions, forward_batch, *args, **kwargs)
        return draft_verify_tokens.with_step_start(
            out, (expanded.relayed, expanded.start)
        )

    return run


_TRACED_STEP_START_LOGGED: set = set()


def _log_traced_step_start(which: str, held: bool, layout: str) -> None:
    """Trace-time engagement (once per form): a program compiled with the step-start
    expanded in its trace (draft) or the verify rows built in its trace (verify)."""
    key = (which, held, layout)
    if key not in _TRACED_STEP_START_LOGGED:
        _TRACED_STEP_START_LOGGED.add(key)
        logger.info(
            "[dsv41] site=step_start_in_draft traced=%s held=%s layout=%s",
            which,
            held,
            layout,
        )


def _engram_carried():
    """The (local ids, staged) pair _carrying_engram put on the attention metadata."""
    return get_forward_context().attn_backend.forward_metadata.engram


def _with_engram(carried, index, rows, run, *args, metadata=None, **kwargs):
    """``run`` with ``carried``'s staged entry ``index`` replaced by ``rows`` on
    ``metadata`` (default: the current attention metadata)."""
    if metadata is None:
        metadata = get_forward_context().attn_backend.forward_metadata
    local_ids, staged = carried
    previous = metadata.engram
    metadata.engram = (local_ids, (*staged[:index], rows, *staged[index + 1 :]))
    try:
        return run(*args, **kwargs)
    finally:
        metadata.engram = previous


def _with_cut_rows(index, rows, run, *args, **kwargs):
    """The split tail reads the cut layer's staged rows, not its hash ids."""
    return _with_engram(_engram_carried(), index, rows, run, *args, **kwargs)


_SPLIT_GUARD_STEP = [0]


def _release_keeping_error(release) -> None:
    """Run a ticket cleanup (abort / consumer_failed) inside an exception handler:
    a cleanup failure is logged, never raised over the caller's original error.
    The staging releases or quarantines the slot before it can raise."""
    try:
        release()
    except Exception:  # noqa: BLE001 - keep the original exception
        try:
            logger.exception("Engram split: ticket cleanup raised during a failure")
        except Exception:  # noqa: BLE001
            pass


class _TargetAndDraft(torch.nn.Module):
    """WRITER_IN_TAIL: the model of the tail+writer program, the target and the
    draft as submodules (``target.`` / ``draft.`` names; tensors the draft shares
    with the target, e.g. its attached vocab, are aliases direct_compile dedupes)."""

    def __init__(self, target: torch.nn.Module, draft: torch.nn.Module) -> None:
        super().__init__()
        self.target = target
        self.draft = draft


class _WriterKVPool:
    """WRITER_IN_TAIL: the tail+writer program's KV state, the target's (with the
    split carry) followed by the draft's KV pool. Both are written in place inside
    the program and handed back as state, as each is in its own program."""

    def __init__(self, *, primary, draft_pool) -> None:
        self._primary = primary
        self._draft_pool = draft_pool
        # Checked at the first get_state, not here: the split carry in the primary
        # state is built on first use (after the token buckets that size it).
        self._checked = False
        # KV swap handback only when both pools opt in (see _SplitCarryKVPool).
        self.supports_kv_swap = (
            getattr(primary, "supports_kv_swap", False) is True
            and getattr(draft_pool, "supports_kv_swap", False) is True
        )

    def __getattr__(self, name):
        if name.startswith("__") or name in ("_primary", "_draft_pool", "_checked"):
            raise AttributeError(name)
        return getattr(self._primary, name)

    def get_state(self) -> list[torch.Tensor]:
        primary, draft = self._primary.get_state(), self._draft_pool.get_state()
        if not self._checked:
            shared = {_storage_key(t) for t in primary} & {
                _storage_key(t) for t in draft
            }
            if shared:
                raise ValueError(
                    f"WRITER_IN_TAIL: the target and draft KV states share "
                    f"{len(shared)} tensors; a program cannot donate one tensor twice"
                )
            self._checked = True
        return [*primary, *draft]

    def set_state(self, state: list[torch.Tensor]) -> None:
        split = len(state) - len(self._draft_pool.get_state())
        self._primary.set_state(state[:split])
        self._draft_pool.set_state(state[split:])


def _storage_key(t: torch.Tensor):
    """The buffer a state tensor donates (views of one storage share it). A
    storage-less tensor, or one whose storage has no address (empty or meta:
    data_ptr() is 0 there), is keyed by its own identity."""
    try:
        ptr = t.untyped_storage().data_ptr()
    except (RuntimeError, NotImplementedError):  # a storage-less (e.g. fake) tensor
        ptr = 0
    return ("ptr", ptr) if ptr else ("id", id(t))


def _carrying_tail_writer(carry, run):
    """Put the writer carry on the attention metadata (a graph input of the
    tail+writer program) for ``run``'s launch, and take it off afterwards."""

    @functools.wraps(run)
    def carried(*args, **kwargs):
        metadata = get_forward_context().attn_backend.forward_metadata
        metadata.tail_writer = carry
        try:
            return run(*args, **kwargs)
        finally:
            metadata.tail_writer = None

    return carried


def _carrying_tail_writer_warm(carry, warm):
    """The tail+writer program's warmup with ``carry`` on the attention metadata:
    bound while the call's inputs are captured, and re-pinned on the same metadata
    object at the deferred wait (shared SPMD warmup executes only after its join),
    then taken off."""

    @functools.wraps(warm)
    def carried(*args, **kwargs):
        metadata = get_forward_context().attn_backend.forward_metadata
        previous = metadata.tail_writer
        metadata.tail_writer = carry
        try:
            pending = warm(*args, **kwargs)
        finally:
            metadata.tail_writer = previous

        def run():
            before = metadata.tail_writer
            metadata.tail_writer = carry
            try:
                return pending.wait()
            finally:
                metadata.tail_writer = before

        return PendingCall(run)

    return carried


_TRACED_TAIL_WRITER_LOGGED: set = set()


def _log_traced_tail_writer(name: str, variant: str) -> None:
    """Trace-time engagement (once per form)."""
    key = (name, variant)
    if key not in _TRACED_TAIL_WRITER_LOGGED:
        _TRACED_TAIL_WRITER_LOGGED.add(key)
        logger.info(
            "[dsv41] site=writer_in_tail used=True program=%s/tail+writer variant=%s",
            name,
            variant,
        )


def _guarded_split_step(
    guard, staging, index, ids, padded, call_head, call_tail, name, args, kwargs
):
    """SGLANG_TPU_DSV41_ENGRAM_SPLIT_GUARD: one staged split step in which every
    rank runs the head and the tail, whatever staging does. A failed begin()
    or rows() binds the bucket's null rows (guard.failed / guard.rows) and marks
    the step for the scheduler hook (engram_split_guard.take_step_failure),
    which aborts the step's requests before any token is committed."""
    _SPLIT_GUARD_STEP[0] += 1
    step = _SPLIT_GUARD_STEP[0]
    ticket = begin_error = None
    try:
        ticket = staging.begin(ids, padded_tokens=padded)
    except Exception as e:  # noqa: BLE001 - every rank still runs the head and the tail
        begin_error = e
    try:
        call_head(*args, **kwargs)
    except BaseException:
        if ticket is not None:
            _release_keeping_error(ticket.abort)
        raise
    # Timing only: a diagnostic failure must not keep this rank from the tail its
    # peers enter (an interrupt still stops the step).
    try:
        head_done = _diagnostic(staging.make_consumer_event)  # behind the head
        head_queued = time.monotonic_ns()
    except BaseException:  # an interrupt: release before it propagates
        if ticket is not None:
            _release_keeping_error(ticket.abort)
        raise
    if ticket is None:
        rows, ok = (
            guard.failed(begin_error, step=step, padded_tokens=padded, graph=name),
            False,
        )
    else:
        rows, ok = guard.rows(ticket, step=step, padded_tokens=padded, graph=name)
    if ok:
        try:
            _diagnostic(
                lambda: _split_timing(staging).observe(padded, head_done, head_queued)
            )
        except BaseException:  # an interrupt: the tail has not read the rows yet
            _release_keeping_error(ticket.abort)
            raise
    try:
        out = _with_cut_rows(index, rows, call_tail, *args, **kwargs)
    except BaseException:
        if ok:
            _release_keeping_error(ticket.consumer_failed)  # may be read: quarantined
        raise
    if ok:
        # The tail ran on every rank: a failure recording its consumer quarantines
        # the slot (counted toward exhaustion) instead of failing this rank alone.
        try:
            event = _diagnostic(staging.make_consumer_event)
            ticket.record_consumer(event if event is not None else out)
        except Exception:  # noqa: BLE001 - keep the ranks in step
            _release_keeping_error(ticket.consumer_failed)
            guard.consumer_failed(ticket, step=step, padded_tokens=padded)
        except BaseException:
            _release_keeping_error(ticket.consumer_failed)
            raise
    _diagnostic(lambda: _log_split_staging(staging))
    return out


def _diagnostic(fn):
    """Run a timing / logging call whose failure must not change control flow:
    an ordinary exception is logged and None returned; interrupts propagate."""
    try:
        return fn()
    except Exception:  # noqa: BLE001 - diagnostics only
        try:
            logger.exception("Engram split: a diagnostic call raised")
        except Exception:  # noqa: BLE001
            pass
        return None


def _split_tail_rows(ticket):
    """The cut layer's packed rows for the tail (host gather + upload); the seam
    for a device row cache (the tail's staged_lookup unpacks them)."""
    return ticket.rows()


_SPLIT_STAGING_LOG_EVERY = 1000


class _SplitTiming:
    """Per token bucket: whether the cut layer's rows were late for the tail.

    A step is late when the head (an event recorded right behind it) has already
    finished on the device once the rows are uploaded: the device then idles
    until the tail is queued. ``late_wait`` sums the host time from queuing the
    head to the rows being ready over late steps: an upper bound on the exposed
    device idle (the head's own device time is inside it); compare with the
    head's device time from a profile. Steps without a queryable event count as
    unknown."""

    def __init__(self) -> None:
        self.buckets: dict[
            int, list[int]
        ] = {}  # [steps, late, unknown, late_ns, max_ns]

    def observe(self, padded: int, head_done, head_queued_ns: int) -> None:
        wait_ns = time.monotonic_ns() - head_queued_ns
        row = self.buckets.setdefault(padded, [0, 0, 0, 0, 0])
        row[0] += 1
        try:
            late = head_done is not None and bool(head_done.query())
        except Exception:  # an event without query(): unknown
            row[2] += 1
            return
        if head_done is None:
            row[2] += 1
        elif late:
            row[1] += 1
            row[3] += wait_ns
            row[4] = max(row[4], wait_ns)

    def summary(self) -> str:
        return " ".join(
            f"T{t}:steps={r[0]},late={r[1]},unknown={r[2]},"
            f"late_wait_us_mean={r[3] / max(1, r[1]) / 1e3:.1f},"
            f"late_wait_us_max={r[4] / 1e3:.1f}"
            for t, r in sorted(self.buckets.items())
        )


def _split_timing(staging) -> _SplitTiming:
    timing = getattr(staging, "_tpu_split_timing", None)
    if timing is None:
        timing = staging._tpu_split_timing = _SplitTiming()
    return timing


def _log_split_staging(staging) -> None:
    calls = getattr(staging, "_tpu_logged_calls", 0) + 1
    staging._tpu_logged_calls = calls
    if calls == 1 or calls % _SPLIT_STAGING_LOG_EVERY == 0:
        logger.info(
            "[dsv41] engram split staging: %s | late: %s",
            staging.stats.summary(),
            _split_timing(staging).summary(),
        )


def _carrying_engram(run):
    """Put the batch's staged Engram on the attention metadata, a pytree the
    direct tracer lifts as graph inputs (engram_host.staged_inputs), before
    ``run(input_ids, positions, forward_batch, ...)`` reads the metadata."""

    @functools.wraps(run)
    def carried(input_ids, positions, forward_batch, *args, **kwargs):
        metadata = get_forward_context().attn_backend.forward_metadata
        if metadata is None or not hasattr(metadata, "engram"):
            raise RuntimeError(
                "DeepSeek-V4.1 direct tracer: the attention metadata must be built "
                "before the compiled forward to carry the staged Engram rows"
            )
        staged = forward_batch.tpu_engram_staged
        carried_whole = getattr(staged, "carried_whole", False)
        if not carried_whole:
            staged = tuple(
                item if isinstance(item, torch.Tensor) else tuple(item)
                for item in staged
            )
        # else engram_device_history.VerifyStageInputs (STAGE_IN_VERIFY), which
        # the backend's bind_forward_metadata expands inside the trace.
        metadata.engram = (forward_batch.tpu_engram_local_ids, staged)
        if not carried_whole:
            return run(input_ids, positions, forward_batch, *args, **kwargs)
        out = None
        try:
            out = run(input_ids, positions, forward_batch, *args, **kwargs)
            return out
        finally:
            # The launch holds its inputs: drop the carried stage inputs (the
            # pre-commit history among them) so they do not outlive it. A deferred
            # warmup call still reads them at wait().
            if not isinstance(out, PendingCall):
                metadata.engram = None

    return carried
