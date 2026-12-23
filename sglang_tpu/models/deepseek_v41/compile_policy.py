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
from sglang_tpu.models.deepseek_v41 import embed_rows_in_graph, engram_host

logger = logging.getLogger(__name__)


def _stage_host_engram(coordinator, hasher, input_ids, forward_batch):
    """Pack and stage this rank's Engram rows on the host via ``coordinator``."""
    padded_tokens = input_ids.shape[0]
    device = input_ids.device
    engram_host.move_hasher_to_host(hasher)
    # DSpark verify commits wait here, after the next draft is dispatched; both
    # paths below read or write hasher.history.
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


_SERVED_DP = 8
_PREP_FLAG_DPS = (8, 16)
_TP8_LAYOUT_TP = 8


def _attn_tp_host_cut_layout(dp: int, tp: int, *, prep_flags: bool) -> str | None:
    """Admit the TP8 layout (attention TP 8 = tp, attention DP 1) for launch-prep flags."""
    if prep_flags and dp == 1 and tp == _TP8_LAYOUT_TP:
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
) -> list[str]:
    from sglang.srt.layers.dp_attention import deployment_attn_dp_size
    from sglang.srt.runtime_context import get_disagg, get_schedule
    from sglang_tpu.experimental import is_experimental_spec

    parallel = get_parallel()
    dp = deployment_attn_dp_size()
    attn_tp1 = dp in served_dps and parallel.tp_size == dp
    layout = (
        None
        if attn_tp1
        else _attn_tp_host_cut_layout(dp, parallel.tp_size, prep_flags=prep_flags)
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
    configuration."""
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
    ]
    refused += [reason for failed, reason in reasons if failed]
    if refused:
        raise ValueError(
            "SGLANG_TPU_DSV41_LAUNCH_PREP_CUT / SGLANG_TPU_DSV41_HOST_PAD_PREP serve "
            "only the DSpark DP8 / DP16 / TP8-layout deployments; "
            "refused because " + "; ".join(refused) + ". Unset them."
        )


def _tp_draw_extends() -> bool:
    """SGLANG_TPU_SPEC_TARGET_TP_DETERMINISTIC on the TP8 layout."""
    if not tpu_envs.SGLANG_TPU_SPEC_TARGET_TP_DETERMINISTIC.get():
        return False
    from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled

    return dsv41_tp8_layout_enabled()


def _warmup_derived_fields(forward_batch: Any) -> tuple[str, ...]:
    derived = ["mrope_positions"]
    if forward_batch.global_num_token_non_padded is not None:
        derived.append("num_token_non_padded")
    return tuple(derived)


def _warmup_source_tensors(forward_batch: Any) -> list:
    derived = _warmup_derived_fields(forward_batch)
    out = [v for name, v in _tensor_attrs(forward_batch).items() if name not in derived]
    out += _tensor_attrs(forward_batch.spec_info).values()
    return out


def _fuses_id_clamp(forward_batch: ForwardBatch) -> bool:
    """SGLANG_TPU_DSV41_FUSED_ID_CLAMP, for a mode with a fixed token count per
    request."""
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
    from torch._dynamo import eval_frame

    return eval_frame._stance.stance == "fail_on_recompile"


def _tp8_layout_compiles_per_rank() -> bool:
    """Under the DSV4.1 TP8 layout (SGLANG_TPU_DSV41_TP8_LAYOUT) the graphs are
    not declared spmd_safe until audited; each rank compiles its own graphs."""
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

    # SGLANG_TPU_DSV41_LAUNCH_PREP_CUT / _HOST_PAD_PREP / _EMBED_ROWS, read once in __init__.
    _embed_rows_max_tokens = 0
    _embed_rows_pending = False
    _launch_prep_cut = False
    _host_pad_prep = False
    _fused_id_clamp_extend = False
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
        self._launch_prep_cut = tpu_envs.SGLANG_TPU_DSV41_LAUNCH_PREP_CUT.get()
        self._host_pad_prep = tpu_envs.SGLANG_TPU_DSV41_HOST_PAD_PREP.get()
        self._fused_id_clamp_extend = (
            tpu_envs.SGLANG_TPU_DSV41_FUSED_ID_CLAMP.get()
            and tpu_envs.SGLANG_TPU_DSV41_FUSED_ID_CLAMP_EXTEND.get()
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
            logger.info(
                "[tpu] site=launch_prep cut=%s host_pad=%s draft=%s used=True",
                self._launch_prep_cut,
                self._host_pad_prep,
                self.model_runner.is_draft_worker,
            )

    def install(self) -> bool:
        if self.is_v41:
            self._check_attention_tp()
        return super().install()

    def _check_attention_tp(self) -> None:
        from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled

        if not dsv41_tp8_layout_enabled():
            return
        device = getattr(self.model_runner, "device", None)
        if device is not None:
            from sglang.srt.layers import dp_attention

            device = torch.device(device)
            if ("attn_tp", device) not in dp_attention._RANK_TENSORS:
                dp_attention._init_rank_tensors(device)
        self._refuse_attn_tp_input_scattering("the TP8 layout replicates rows")

    def _refuse_attn_tp_input_scattering(self, why: str) -> None:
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
        self._check_decoder_tail_cap()
        super()._install_forward_shim(
            fn=fn, compiled=compiled, warmup_async=warmup_async
        )
        if self._engram_hasher is None:
            return
        base = self.compiled_forward_shim
        assert base is not None
        self.compiled_forward_shim = _EngramCompiledForwardShim(
            base.fn, policy=self, warmup_async_fn=base.warmup_async_fn
        )
        setattr(self.owner, self.method_name, self.compiled_forward_shim)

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
        submit_pending((safe_ids,))

    # ------------------------------------------------------------------ #
    # Decoder SWA bounded replay: one shared decoder row bucket per forward
    # ------------------------------------------------------------------ #

    def _decoder_replay_on(self) -> bool:
        backend = self.model_runner.attn_backend
        return bool(getattr(backend, "decoder_replay", False))

    def _pick_decoder_rows_bucket(self, forward_batch: ForwardBatch) -> None:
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
        return tuple(v for v in variants if v != "decT")

    def _check_decoder_tail_cap(self) -> None:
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
        forward_batch.decoder_replay_warmup = True
        return args, kw

    def _direct_compile_specialization_key(
        self, attention_metadata: Any, *args: Any, **kwargs: Any
    ) -> tuple[Any, ...]:
        key = super()._direct_compile_specialization_key(
            attention_metadata, *args, **kwargs
        )
        if not self._decoder_replay_on():
            return key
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
        submit_pending(_launch_prep_tensors(forward_batch))

    def _materialize_warmup_inputs(self, forward_batch: ForwardBatch) -> None:
        if self._host_pad_prep and self._warms_host_padded(forward_batch):
            for name in _HOST_PADDED_EXTEND_FIELDS:
                value = getattr(forward_batch, name)
                if isinstance(value, torch.Tensor):
                    setattr(forward_batch, name, _to_host(value))
            if self._engram_hasher is not None:
                n1 = self._engram_hasher.max_ngram_size - 1
                forward_batch.engram_history = torch.zeros(
                    (int(forward_batch.seq_lens.shape[0]), n1), dtype=torch.int32
                )
        if self._launch_prep_cut:
            submit_pending(_warmup_source_tensors(forward_batch))

    def _warms_host_padded(self, forward_batch: ForwardBatch) -> bool:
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
        if not self._launch_prep_cut:
            return
        if forward_batch.mrope_positions is not None:
            forward_batch.mrope_positions = dummy_mrope_positions(
                forward_batch.positions, forward_batch.forward_mode
            )
        if forward_batch.global_num_token_non_padded is None:
            return
        forward_batch.num_token_non_padded = None
        derive_local_num_token_non_padded(forward_batch)

    def _ignored_argnames(self) -> tuple[str, ...]:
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
            forward_batch.engram_history = torch.zeros(
                (1, self._engram_hasher.max_ngram_size - 1), dtype=torch.int32
            )
        return True

    def _dp_idle_extend_device(self, forward_batch: ForwardBatch) -> torch.device:
        sampling_info = forward_batch.sampling_info
        if sampling_info is not None and is_host_padded(sampling_info):
            return torch.device("cpu")
        return super()._dp_idle_extend_device(forward_batch)

    def _install_embed_rows(self) -> None:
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
        pending_calls = super().precompile()
        if _tp_draw_extends() and not self.model_runner.is_draft_worker:
            pending_calls.append(PendingCall(self._warm_folded_row_gather))
        return pending_calls

    def _warm_folded_row_gather(self) -> None:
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

    def _direct_compile(self, fn):
        if self.is_v41:
            from sglang_tpu.models.deepseek_v41.direct_tracer import (
                prepare_direct_compile,
            )

            prepare_direct_compile(self)
        call, warmup_async = super()._direct_compile(fn)
        self.direct_program = call
        if self._engram_hasher is None or not engram_host.shared_host_tables(
            self.model_runner.model
        ):
            return call, warmup_async
        return _carrying_engram(call), _carrying_engram(warmup_async)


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
        metadata.engram = (
            forward_batch.tpu_engram_local_ids,
            tuple(
                item if isinstance(item, torch.Tensor) else tuple(item)
                for item in staged
            ),
        )
        return run(input_ids, positions, forward_batch, *args, **kwargs)

    return carried
