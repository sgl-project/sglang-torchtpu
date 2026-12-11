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
from sglang_tpu.fused_eager import fused_eager_ops, submit, submit_pending
from sglang_tpu.models.deepseek_v41 import embed_rows_in_graph, engram_host

logger = logging.getLogger(__name__)


def _stage_host_engram(
    coordinator, hasher, input_ids, forward_batch, defer: frozenset[int] = frozenset()
):
    """Pack and stage this rank's Engram rows on the host via ``coordinator``.

    ``defer`` (SGLANG_TPU_DSV41_ENGRAM_SPLIT): hash indices left for
    ``coordinator.finish_deferred`` after the head program is dispatched; the
    staged tuple then holds the other layers only. Empty: as before."""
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
    # Empty defer passes no keyword: the unsplit calls are exactly as before.
    defer_kw = {"defer": defer} if defer else {}
    if coordinator.started:
        staged_result = coordinator.stage_all(
            padded_tokens, forward_batch=forward_batch, **defer_kw
        )
    elif forward_batch.forward_mode.is_target_verify():
        staged_result = coordinator.stage_verify(input_ids, forward_batch, **defer_kw)
    if staged_result is None:
        with torch.no_grad():
            hash_ids = engram_host.host_hash_ids(hasher, input_ids, forward_batch)
        staged_result = coordinator.stage_from_hashes(
            hash_ids, padded_tokens, **defer_kw
        )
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
        split = getattr(self.policy, "_split_programs", None)
        if split is not None:
            if owner is not None:
                raise ValueError(
                    "SGLANG_TPU_DSV41_ENGRAM_SPLIT does not support "
                    "SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY=1"
                )
            return self._forward_split(
                split,
                coordinator,
                hasher,
                fn,
                input_ids,
                positions,
                forward_batch,
                *args,
                **kwargs,
            )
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

    def _forward_split(
        self,
        split: "_SplitPrograms",
        coordinator,
        hasher,
        fn: Callable[..., Any],
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """SGLANG_TPU_DSV41_ENGRAM_SPLIT: the target forward as two programs.

        1. stage every Engram layer but the host one (``defer``): the head's
           staged tuple holds the HBM layer only;
        2. dispatch the head (layers [0, split)), which returns the mHC carry;
        3. pack and upload the host layer (``finish_deferred``) while the head
           runs on the device;
        4. put every layer's staged rows on the batch and dispatch the tail
           (layers [split, n), logits, DSpark aux) on the carry;
        5. one consumer event after the tail covers both programs' uploads
           (stream order), then the next-chunk prefetch.

        Every forward mode (extend, decode, TARGET_VERIFY, IDLE) runs both
        programs: an IDLE rank skipping one would leave its peers in the MoE
        collectives. ``fn`` is the whole-forward callable the base shim picked;
        only whether it is the warmup one matters (the split pair replaces it).
        """
        plan = self.policy._engram_split_plan()
        warmup = fn is not None and fn is self.warmup_async_fn
        head, tail = (
            (split.head_warmup, split.tail_warmup)
            if warmup
            else (split.head, split.tail)
        )
        device = input_ids.device
        padded_tokens = int(input_ids.shape[0])
        saved_ids = forward_batch.tpu_engram_local_ids
        saved_staged = forward_batch.tpu_engram_staged
        uploads: list[Any] = []
        recorded_events: list[Any] = []
        raw_consumers: list[torch.Tensor] = []
        policy = self.policy

        def split_fn(f_ids, f_pos, f_batch, *f_args, **f_kwargs):
            policy._split_key_stage = "head"
            try:
                head_out = _timed_split_stage(
                    "head", head, f_ids, f_pos, f_batch, *f_args, **f_kwargs
                )
            finally:
                policy._split_key_stage = None
            # The head is dispatched: the host layer's pack and H2D upload now
            # overlap with it on the device.
            finished = coordinator.finish_deferred()
            if finished is not None:
                staged, late = finished
                uploads.extend(late)
                f_batch.tpu_engram_staged = staged
                f_batch.tpu_engram_local_ids = engram_host.local_row_ids(
                    padded_tokens,
                    len(staged),
                    int(f_batch.tpu_engram_local_ids.shape[2]),
                    device,
                )
            pending_head = isinstance(head_out, PendingCall)
            # Warmup: the head has not run yet, so the tail is traced on a
            # carry of the head's form (zeros) and joins the same warmup queue
            # (shared SPMD compile included); its warmup run reads the zeros.
            carry = (
                _placeholder_carry(policy, f_ids, f_kwargs)
                if pending_head
                else head_out
            )
            policy._split_key_stage = "tail"
            try:
                with _own_metadata_copy(pending_head):
                    # The tail's donated KV pool is the one the head handed back:
                    # direct_compile's KV handback runs inside the head call
                    # (_CompiledArtifact.__call__) before it returns, so the pool
                    # holds the head's layer writes (KV source layers 2, 8) when
                    # the tail donates it. A warmup head runs at wait(), before
                    # the tail's (PendingCall order below).
                    tail_out = _timed_split_stage(
                        "tail",
                        tail,
                        f_ids,
                        f_pos,
                        f_batch,
                        *f_args,
                        split_carry=tuple(carry),
                        **f_kwargs,
                    )
            finally:
                policy._split_key_stage = None
            if pending_head:
                assert isinstance(tail_out, PendingCall)

                def run_both():
                    head_out.wait()
                    return tail_out.wait()

                return PendingCall(run_both)
            event = coordinator.make_consumer_event()
            if event is not None:
                recorded_events.append(event)
            else:
                raw_consumers.extend(
                    engram_host.collect_output_tensors(tail_out, device=device)
                )
            return tail_out

        try:
            head_uploads = _stage_host_engram(
                coordinator,
                hasher,
                input_ids,
                forward_batch,
                defer=frozenset((plan.host_hash_index,)),
            )
            uploads.extend(head_uploads)
            out = super()._forward(
                split_fn, input_ids, positions, forward_batch, *args, **kwargs
            )
            all_uploads, uploads[:] = list(uploads), []
            if isinstance(out, PendingCall):
                # As the unsplit warmup branch: clear needs_consumer now, bind the
                # completion at wait().
                coordinator.record_consumers(all_uploads, [])

                def bind(res):
                    event = coordinator.make_consumer_event()
                    if event is not None:
                        coordinator.bind_consumer_event(all_uploads, event)
                    else:
                        consumers = engram_host.collect_output_tensors(
                            res, device=device
                        )
                        if consumers:
                            for upload in all_uploads:
                                upload.consumers = consumers
                                upload.needs_consumer = False
                    return res

                return out.then(bind)
            if recorded_events:
                coordinator.record_consumer_event(all_uploads, recorded_events[-1])
                if coordinator.has_next_prompt_prefetch():
                    coordinator.finish_forward(padded_tokens)
            else:
                consumers = raw_consumers or engram_host.collect_output_tensors(
                    out, device=device
                )
                coordinator.record_consumers(all_uploads, consumers)
                if coordinator.has_next_prompt_prefetch():
                    coordinator.flush_consumers(consumers)
                    coordinator.finish_forward(padded_tokens)
            return out
        finally:
            # A head or tail that raised leaves its deferred stage unfinished.
            coordinator.discard_deferred()
            if uploads:
                coordinator.record_consumers(list(uploads), [])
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


@dataclasses.dataclass(frozen=True)
class _SplitPrograms:
    """SGLANG_TPU_DSV41_ENGRAM_SPLIT: the head and tail direct-compiled callables
    (serving call, warmup call) of the split target forward."""

    head: Callable[..., Any]
    head_warmup: Callable[..., Any]
    tail: Callable[..., Any]
    tail_warmup: Callable[..., Any]


_SPLIT_STAGE_LOGGED: set = set()


def _timed_split_stage(stage, run, *args, **kwargs):
    """Run one split stage; log its first dispatch per specialization (which
    traces it, and compiles it unless the warmup queue defers that)."""
    import time

    start = time.perf_counter()
    out = run(*args, **kwargs)
    forward_batch = args[2]
    key = (
        stage,
        forward_batch.forward_mode,
        int(args[0].shape[0]) if isinstance(args[0], torch.Tensor) else None,
        isinstance(out, PendingCall),
    )
    if key not in _SPLIT_STAGE_LOGGED:
        _SPLIT_STAGE_LOGGED.add(key)
        logger.info(
            "[dsv41] site=engram_split stage=%s mode=%s tokens=%s async=%s "
            "first_dispatch=%.3fs programs_seen=%d",
            stage,
            getattr(forward_batch.forward_mode, "name", forward_batch.forward_mode),
            key[2],
            key[3],
            time.perf_counter() - start,
            sum(1 for k in _SPLIT_STAGE_LOGGED if k[0] == stage),
        )
    return out


def _placeholder_carry(policy, input_ids, kwargs):
    """Zeros of the head's carry form for tracing the tail in warmup:
    residual [T, hc_mult, hidden] in the model dtype, pre-mix [T, hc_mult] fp32
    (deepseek_v4_mhc: the split-sinkhorn pre). The carry's form is in the tail's
    specialization key, so a head whose real carry differs compiles a new tail
    program at serving (logged) instead of running a mismatched one.
    TODO(engram-split): take the form from the head's traced outputs."""
    model = policy.model_runner.model.model
    embeds = kwargs.get("input_embeds")
    tokens = int((embeds if embeds is not None else input_ids).shape[0])
    hidden = int(policy.model_runner.model_config.hf_config.hidden_size)
    device = input_ids.device if input_ids is not None else embeds.device
    residual = torch.zeros(
        (tokens, model.hc_mult, hidden), dtype=policy.model_runner.dtype, device=device
    )
    pre = torch.zeros((tokens, model.hc_mult), dtype=torch.float32, device=device)
    return residual, pre


class _own_metadata_copy:
    """Warmup only: give the tail its own attention-metadata object. A deferred
    head call reads its inputs (``metadata.engram`` among them, set from the
    head's staged rows) when it runs, so the tail's carrying must not overwrite
    them on the shared object."""

    def __init__(self, active: bool):
        self.active = active
        self.backend = None

    def __enter__(self):
        if not self.active:
            return self
        import copy

        from sglang.srt.model_executor.forward_context import has_forward_context

        if not has_forward_context():
            return self
        self.backend = get_forward_context().attn_backend
        self.metadata = self.backend.forward_metadata
        if self.metadata is not None:
            self.backend.forward_metadata = copy.copy(self.metadata)
        return self

    def __exit__(self, *exc):
        if self.backend is not None:
            self.backend.forward_metadata = self.metadata
        return False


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
        (get_schedule().enable_mixed_chunk, "mixed chunk (MIXED forwards) is on"),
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
        if self._engram_split_on() and getattr(self, "_split_programs", None) is None:
            raise ValueError(
                "SGLANG_TPU_DSV41_ENGRAM_SPLIT needs --tpu-compile-tracer direct "
                "and the shared host Engram tables"
            )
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
            fuse = _fuses_id_clamp(forward_batch)
            with fused_eager_ops(fuse) as fused:
                safe_ids = torch.where(
                    (ids < 0) | (ids >= engram_host._MM_PAD_SHIFT_VALUE),
                    fallback_id,
                    ids,
                )
            if fused:
                submit((safe_ids,))
            elif self._launch_prep_cut:
                self._cut_id_clamp(safe_ids)
            if fuse:
                _log_id_clamp(int(ids.shape[0]), fused)
            forward_batch.input_embeds = self._embed(safe_ids)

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
        stage = self.__dict__.get("_split_key_stage")
        if stage is not None:
            # SGLANG_TPU_DSV41_ENGRAM_SPLIT: which program, and the form of the
            # tail's carry input (its rows follow the token bucket).
            carry = kwargs.get("split_carry")
            key = (
                *key,
                "engram_split",
                stage,
                None
                if carry is None
                else tuple((tuple(t.shape), str(t.dtype)) for t in carry),
            )
        if not self._decoder_replay_on():
            return key
        # The decoder row bucket (None: no decoder replay in this forward).
        return (*key, getattr(attention_metadata, "tail_rows", None))

    def prepare_forward_batch(self, forward_batch: ForwardBatch) -> None:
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
        call, warmup_async = super()._direct_compile(fn)
        if self._engram_hasher is None or not engram_host.shared_host_tables(
            self.model_runner.model
        ):
            return call, warmup_async
        if self._engram_split_on():
            self._split_programs = self._compile_split(fn)
        return _carrying_engram(call), _carrying_engram(warmup_async)

    def _engram_split_on(self) -> bool:
        from sglang_tpu.models.deepseek_v41 import engram_split

        return (
            self.is_v41
            and not self.model_runner.is_draft_worker
            and self._engram_hasher is not None
            and engram_split.enabled()
        )

    def _compile_split(self, fn) -> _SplitPrograms:
        """SGLANG_TPU_DSV41_ENGRAM_SPLIT: direct-compile the head and the tail
        of the target forward ``fn`` (each its own boundary and cache; the
        specialization key adds the stage). Each reads its staged Engram rows
        from the attention metadata (_carrying_engram).

        The head's metadata carries the HBM layer's staged rows only: if the
        host layer's upload slot were a head input too, PJRT would order that
        H2D after the head (a buffer the running program reads), and the
        upload could no longer overlap with the head."""
        from sglang_tpu.models.deepseek_v41 import engram_split_forward

        lm = self.model_runner.model

        def head_fn(input_ids, positions, forward_batch, *args, **kwargs):
            plan = self._engram_split_plan()
            return engram_split_forward.head_forward(
                lm,
                plan.split_layer,
                input_ids,
                positions,
                forward_batch,
                *args,
                **kwargs,
            )

        def tail_fn(input_ids, positions, forward_batch, *args, split_carry, **kwargs):
            plan = self._engram_split_plan()
            return engram_split_forward.tail_forward(
                fn,
                lm,
                plan.split_layer,
                input_ids,
                positions,
                forward_batch,
                *args,
                split_carry=split_carry,
                **kwargs,
            )

        base = self.name
        head, head_warmup = super()._direct_compile(head_fn, name=f"{base}_head")
        tail, tail_warmup = super()._direct_compile(tail_fn, name=f"{base}_tail")
        logger.info("[dsv41] site=engram_split installed head and tail programs")
        return _SplitPrograms(
            head=_carrying_engram(head),
            head_warmup=_carrying_engram(head_warmup),
            tail=_carrying_engram(tail),
            tail_warmup=_carrying_engram(tail_warmup),
        )

    def _engram_split_plan(self):
        """The split plan, made at the first split forward: the DSpark capture
        layers are set after the policy installs (the draft attaches later)."""
        plan = self.__dict__.get("_engram_split_plan_cached")
        if plan is not None:
            return plan
        from sglang_tpu.models.deepseek_v41 import engram_split

        server_args = self.model_runner.server_args
        algorithm = str(getattr(server_args, "speculative_algorithm", None) or "")
        if "DSPARK" in algorithm.upper():
            assert self.model_runner.model.model.dspark_layers_to_capture is not None, (
                "SGLANG_TPU_DSV41_ENGRAM_SPLIT: DSpark serves but the target's "
                "capture layers are not set yet"
            )
        plan = engram_split.plan_for_model(self.model_runner.model, server_args)
        self.__dict__["_engram_split_plan_cached"] = plan
        return plan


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
