"""Minimal mathematical interface for TPU speculative decoding.

One step maps state s = (prefix x_{1:n}, root token r = x_{n+1}, draft context)
to s' through:

  draft:  s -> d, q        draft chain d_1..d_N after r, draft dists q_j
  verify: s, d, q -> p, A  target dists p on [r, d_1..d_N] in one forward,
                           then lossless acceptance A = (correct prefix, bonus)
  commit: s, d, p, A -> s' extend prefix by the accepted tokens, root := bonus,
                           feed target features phi(p-forward) to the draft

TPU only runs chains (no draft trees). EAGLE3 (autoregressive, topk 1), DFlash
(block-parallel) and DSpark (DFlash plus Markov correction and confidence
budget) differ only in how they realize these three maps. All tensors keep
static shapes; raggedness is a mask. Data types live in spec_types, shared
device ops in spec_ops; p and phi are the target's LogitsProcessorOutput.

TpuSpecWorker plugs into the scheduler as a BaseSpecWorker: decode batches go
through ScheduleBatch -> SpecState -> step -> GenerationBatchResult. verify is
shared (every chain algorithm runs the same target TARGET_VERIFY forward);
draft, commit and extend are algorithm specific.

Decode state stays padded to the batch bucket across steps and is re-padded only
when the batch composition changes; only the scheduler-facing result is live bs.
"""

from __future__ import annotations

import contextlib
import functools
import itertools
import sys
from abc import abstractmethod
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
from torch import nn

from sglang.srt.compilation.compiled_op import warmup_compiled_op
from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.environ import envs
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.layers.dp_attention import get_dp_tp_group, is_dp_attention_enabled
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.managers.overlap_utils import RelayPayload
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.memory_pool import KVCache, MHATokenToKVPool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
    LogitsOutputMode,
    PPProxyTensors,
)
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_memory,
    get_parallel,
    get_schedule,
    get_spec,
    mamba_track_grid,
    max_speculative_num_draft_tokens,
)
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.spec_info import SpecInput
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite
from sglang.srt.speculative.spec_utils import (
    SIMULATE_ACC_LEN,
    SIMULATE_ACC_METHOD,
    SIMULATE_ACC_TOKEN_MODE,
    gather_spec_extras_func,
    prepare_mamba_track_for_verify,
    sample_simulated_acc_len,
)
from sglang.srt.utils.common import ceil_align
from sglang.srt.utils.device import is_pin_memory_available
from sglang_tpu._logging import get_logger
from sglang_tpu.compilation import host_input_mirror, kv_handback, slot_metadata
from sglang_tpu.compilation.bucketer import Bucketer
from sglang_tpu.compilation.decoder_compile_policy import DecoderTpuCompilePolicy
from sglang_tpu.compilation.recompilation_checker import (
    snapshot_recompilation_baseline,
)
from sglang_tpu.compilation.warmup_queue import eager_warmup
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental import (
    pd_decode_draft_prefill,
    register_host_batch_padder,
)
from sglang_tpu.experimental.sampling.sampling_batch_info import (
    HostPaddedSamplingInfo,
    is_host_padded,
)
from sglang_tpu.experimental.speculative import (
    host_input_memo,
    int32_future_map,
    relay_pad,
)
from sglang_tpu.experimental.speculative.draft_forward import set_bucket_dp_metadata
from sglang_tpu.experimental.speculative.draft_info import HostPaddedDraftInput
from sglang_tpu.experimental.speculative.draft_worker import TpuDraftWorker
from sglang_tpu.experimental.speculative.host_verify_rows import (
    HostVerifyRows,
    StepHostRows,
    record_host_rows,
)
from sglang_tpu.experimental.speculative.idle_step import idle_step
from sglang_tpu.experimental.speculative.packed_result import (
    PackedResult,
    packed_result_d2h_decision,
)
from sglang_tpu.experimental.speculative.pd_draft_prefill import (
    build_pd_hidden_pool,
    prebuilt_extend_groups,
    prebuilt_extend_view,
    register_pd_draft_prefiller,
)
from sglang_tpu.experimental.speculative.pd_hidden_pool import (
    PdHiddenPool,
    register_pd_hidden_pool,
)
from sglang_tpu.experimental.speculative.spec_ops import (
    TARGET_CANDIDATES,
    accept_candidates_step,
    accept_greedy_step,
    accept_greedy_top_k_step,
    accept_sampled_filtered_step,
    accept_sampled_step,
    accept_target_only_step,
    accept_top_k_candidates_step,
    build_verify_tokens,
    finalize_accept,
    live_relay_rows,
    live_result_rows,
    pad_state_rows,
    select_verify_rows,
    select_verify_rows_packed,
    simulated_draw_params,
    simulated_real_accept_logits_step,
    simulated_real_accept_top_k_step,
    simulated_real_draft_accept_inputs,
)
from sglang_tpu.experimental.speculative.spec_types import (
    AcceptResult,
    BucketState,
    CommitResult,
    DraftResult,
    PendingAccept,
    SpecState,
    StepStartRows,
    TpuSpecVerifyInput,
    VerifyRows,
    map_carry,
)
from sglang_tpu.experimental.speculative.spec_utils import (
    eager_int32,
    overridden_fields,
    pad_rows,
    padded_h2d,
    spec_int_dtype,
)
from sglang_tpu.fused_eager import submit_pending
from sglang_tpu.mamba_pool import (
    TpuMambaPool,
    committed_read_offsets,
    verify_track_steps,
)
from sglang_tpu.overlap_utils_tpu import flush_direct_handoff_tpu
from sglang_tpu.sampler import (
    TpuSampler,
    can_use_greedy_top1,
    warmup_sample_cut,
    warmup_sample_draw_rows,
)
from sglang_tpu.top_k import register_tpu_top_k_ops

if TYPE_CHECKING:
    from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker

logger = get_logger(__name__)

# apply_dflash_simulated_acceptance's fixed_token_id, so both paths emit the same tokens.
_SIMULATED_TOKEN = 100


# The target sampler compiles one filter program per need_* combination.
_SAMPLING_WARMUP_VARIANTS = [{"greedy": True}] + [
    {"greedy": False, "top_k": top_k, "top_p": top_p, "min_p": min_p}
    for top_k, top_p, min_p in itertools.product((False, True), repeat=3)
]


_VERIFY_INPUT_PACK_LOGGED: set[tuple[bool, str]] = set()
_SIM_ON_DEVICE_LOGGED: set[bool] = set()


def _new_verify_fb_memo(*, dp_attention: bool, linear_attn: bool, lora: bool):
    """SGLANG_TPU_DSV41_VERIFY_FB_MEMO's memo, or None (flag off: no import)."""
    if not tpu_envs.SGLANG_TPU_DSV41_VERIFY_FB_MEMO.get():
        return None
    if dp_attention or linear_attn or lora:
        why = (
            "dp_attention" if dp_attention else "linear_attn" if linear_attn else "lora"
        )
        logger.info("[dsv41] site=verify_fb_memo enabled=False why=%s", why)
        return None
    from sglang.srt.runtime_context import get_observability
    from sglang_tpu.models.deepseek_v41 import verify_fb_memo

    return verify_fb_memo.new_memo(log_interval=get_observability().decode_log_interval)


def _verify_input_pack_decision(worker: TpuSpecWorker) -> bool:
    """SGLANG_TPU_DSV41_VERIFY_INPUT_PACK for this worker, fixed per process:
    only a worker class that declares support itself packs (a subclass does not
    inherit it: it may read the unpacked device fields); the flag is read first
    (flag off logs nothing) and each outcome is logged once."""
    if not tpu_envs.SGLANG_TPU_DSV41_VERIFY_INPUT_PACK.get():
        return False
    supported = bool(vars(type(worker)).get("_supports_verify_input_pack", False))
    why = "block_worker" if supported else f"unsupported_worker={type(worker).__name__}"
    if (supported, why) not in _VERIFY_INPUT_PACK_LOGGED:
        _VERIFY_INPUT_PACK_LOGGED.add((supported, why))
        logger.info("[dsv41] site=verify_input_pack used=%s why=%s", supported, why)
    return supported


def _check_draft_lm_head_group(draft_model: nn.Module, *, attn_tp_size: int) -> None:
    """Reject a draft head sharded over another group than the draft runs in.

    Under DP attention the draft runs in the attention-TP group. A head built in
    the draft's scope, or a target head under --enable-dp-lm-head, shards over
    that group; a shared target head sharded over the full TP group would draft
    from one shard.
    """
    lm_head = draft_model.lm_head
    if (
        isinstance(lm_head, VocabParallelEmbedding)
        and lm_head.enable_tp
        and lm_head.tp_size != attn_tp_size
    ):
        raise ValueError(
            "Under DP attention the draft shares a target lm_head sharded over the "
            "full TP group; pass --enable-dp-lm-head to shard it over the "
            "attention-TP group the draft runs in."
        )


# step()'s verify-to-commit span when no worker runs them as one program.
_NO_WINDOW = contextlib.nullcontext()


class _IdleStepInputs(NamedTuple):
    """An idle DP rank's all-padding step inputs at one batch bucket; read only
    downstream, so they are reused across steps."""

    verify_input: TpuSpecVerifyInput
    # Distinct tensors: the dynamo tracer guards on aliased inputs.
    bonus_tokens: torch.Tensor
    seq_lens: torch.Tensor
    accept_lens: torch.Tensor
    rows: VerifyRows
    live_mask: torch.Tensor
    # SGLANG_TPU_DSV41_STEP_START_ROWS: rows' StepStartRows (the draft inputs
    # and ring rows built with them), reused with them; None otherwise.
    step_start: StepStartRows | None = None


def drafts_sample(dp_attention: bool) -> bool:
    """Whether the drafts sample (else greedy, sampled requests taking the
    target-only accept). Greedy under DP attention, and under the DSV4.1 TP8
    layout (no DP attention): the DSpark Markov head has no sampled-block path,
    and a sampled draft would draw from each rank's own RNG."""
    if dp_attention:
        return False
    from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled

    return not dsv41_tp8_layout_enabled()


def _warm_executes() -> bool:
    """Under the DSV4.1 TP8 layout the step-op warmups also execute each op once."""
    from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled

    return dsv41_tp8_layout_enabled()


def _warm_execute(op: Callable, *args: Any, **kwargs: Any) -> None:
    """Execute compiled op ``op`` once on its warm arguments (after the warmup
    queue compiled it: queued behind the precompile), output dropped, when
    _warm_executes. warmup_compiled_op only compiles: serving's first launch of
    a bucket was then the executable's first execute, a one-time cost on the
    serving thread (at each phase's first verify, the first launches of
    pad_state_rows / select_step_rows_packed / build_verify_tokens).
    The ops take no donated input and return fresh buffers, so executing them on
    scratch (or live, read-only) inputs changes no state."""
    if not _warm_executes():
        return
    from sglang_tpu.compilation.pending_call import PendingCall
    from sglang_tpu.compilation.warmup_queue import current_warmup_queue

    def run() -> None:
        op(*args, **kwargs)

    queue = current_warmup_queue()
    if queue is None:
        run()
    else:
        queue.calls.append(PendingCall(run))


def _warm_op(op: Callable, *args: Any, **kwargs: Any) -> None:
    """warmup_compiled_op, then _warm_execute."""
    warmup_compiled_op(op, *args, **kwargs)
    _warm_execute(op, *args, **kwargs)


def _is_tail_writer_accept(accept) -> bool:
    """SGLANG_TPU_DSV41_WRITER_IN_TAIL's verify accept (tail_writer.TailWriterAccept);
    imported here so a worker without the flag never loads the DSV4.1 module."""
    if isinstance(accept, (AcceptResult, PendingAccept)):
        return False
    from sglang_tpu.models.deepseek_v41.tail_writer import TailWriterAccept

    return isinstance(accept, TailWriterAccept)


class TpuSpecWorker(BaseSpecWorker):
    """Speculative decoding as draft -> verify -> commit.

    Every abstract method is per-algorithm but required: the maps, extend, and
    the batch.spec_info / verify ForwardBatch formats. verify, decode dispatch
    and result packing are shared.
    """

    supports_logprobs = False
    supports_grammar = False
    # Opt in only when verification applies the scheduler's additive snapshot
    # at the padded batch size. Live penalizer state is still unsupported.
    supports_additive_penalties = False
    # SGLANG_TPU_DSV41_RELAY_PAD, read once in __init__ (relay_pad.py).
    _relay_pad = False
    # SGLANG_TPU_SPEC_FRESH_RELAY_ROWS without the relay pad, read once in __init__.
    _fresh_relay_rows = False
    # SGLANG_TPU_DSV41_VERIFY_INPUT_PACK: worker classes whose serving path takes
    # select_verify_rows_packed opt in, each in its own class body (not
    # inherited); the decision is read once in __init__.
    _supports_verify_input_pack = False
    _verify_input_pack = False
    # SGLANG_TPU_DSV41_PACKED_RESULT_D2H (packed_result.py), decided in __init__:
    # true only for a worker whose commit returns the packed kv_fence_tail.
    _packed_result_d2h = False
    # SGLANG_TPU_DSV41_ACCEPT_IN_WRITER, decided in __init__ by a worker whose
    # commit computes a PendingAccept in its draft KV writer (TpuBlockSpecWorker);
    # only step() then asks verify() to defer the accept (_fused_accept_variant).
    _accept_in_writer = False
    # Verify steps that would fuse but ran the standalone accept because the TP
    # rank check reads the accept before commit on that step (_rank_check_due).
    _accept_in_writer_rank_check_steps = 0
    # SGLANG_TPU_DSV41_SIM_ACCEPT_ON_DEVICE, decided in __init__: the fused
    # writer's simulated accept draws its lengths on device (sim_dev variants).
    _sim_accept_on_device = False
    # SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_RELEASE_AT_BATCH_START (with
    # DEFER_DROP), decided in __init__: forward_batch_generation drops the KV
    # tensors earlier handbacks swapped out before its first launch.
    _kv_release_at_batch_start = False
    # SGLANG_TPU_DSV41_STEP_START_ROWS, decided in __init__ by a worker that
    # implements _select_step_start_rows (TpuBlockSpecWorker). _step_start holds
    # the running step's StepStartRows (step / idle step), None outside one.
    _step_start_rows = False
    _step_start: StepStartRows | None = None
    # SGLANG_TPU_DSV41_EAGER_INT32_INPUTS (spec_utils.spec_int_dtype): worker
    # classes whose whole decode cycle follows the int32 dtype opt in, each in its
    # own class body (not inherited); any other worker refuses the flag.
    _supports_eager_int32 = False
    # spec_int_dtype() read once in __init__: the decode cycle's device ints.
    _spec_int_dtype = torch.int64
    # SGLANG_TPU_DSV41_VERIFY_FB_MEMO's memo (__init__), None: off.
    _verify_fb_memo = None
    # SGLANG_TPU_DSV41_LEAN_VERIFY's lean_verify.LeanVerify (a worker's warmup
    # decides it), None: off.
    _lean_verify = None

    def __init__(
        self,
        target_worker: TpModelWorker,
        draft_worker: TpuDraftWorker | EagleDraftWorker,
        num_drafts: int,
    ) -> None:
        super().__init__()
        if eager_int32():
            if not vars(type(self)).get("_supports_eager_int32", False):
                raise NotImplementedError(
                    "SGLANG_TPU_DSV41_EAGER_INT32_INPUTS supports the block spec "
                    f"worker only, not {type(self).__name__}"
                )
        self._spec_int_dtype = spec_int_dtype()
        # Off until init_cuda_graphs sizes it: no worker inherits another's relay.
        relay_pad.configure(None)
        parallel = get_parallel()
        # A PD prefill only extends; the last stage hosts the draft (TpuPipelineStageWorker the rest).
        if parallel.pp_size > 1 and (
            get_disagg().disaggregation_mode != "prefill"
            or not parallel.pp_group.is_last_rank
        ):
            raise NotImplementedError(
                "TpuSpecWorker supports PP only on the last stage of a "
                "--disaggregation-mode prefill server."
            )
        self._target_worker = target_worker
        runner = target_worker.model_runner
        self._bsearch_filtering = tpu_envs.SGLANG_TPU_ENABLE_BSEARCH_SAMPLING.get()
        if not isinstance(runner.sampler, TpuSampler):
            # HOST_PADDED sampling params stay on host until TpuSampler uploads
            # them; with full logits it samples exactly like a plain Sampler
            # (--sampling-backend pytorch).
            runner.sampler = TpuSampler()
        self._draft_worker = draft_worker
        self.num_drafts = num_drafts
        self.num_verify_rows = num_drafts + 1
        self.device = target_worker.device
        # Ranks that share one batch: the attention-TP group under DP attention.
        self._tp_group = get_dp_tp_group()
        self._tp_sync = SpecTpSync(self._tp_group)
        self._mixed_steps = 0
        self._rank_check_interval = tpu_envs.SGLANG_TPU_SPEC_RANK_CHECK_INTERVAL.get()
        self._block_verification = tpu_envs.SGLANG_TPU_SPEC_BLOCK_VERIFICATION.get()
        self._verify_ct = 0
        self._dp_attention = is_dp_attention_enabled()
        if self._dp_attention and envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.get():
            # It lets DP ranks mix prefill and decode in one step; dispatch and
            # the idle-rank mirror assume every rank runs the same phase.
            raise NotImplementedError(
                "TpuSpecWorker does not support mixed prefill/decode DP steps."
            )
        # Request alignment multiple under attention TP (1 under the DSV4.1 TP8 layout).
        from sglang_tpu.attn_tp_runtime import attn_tp_request_align

        self._attn_tp_size = attn_tp_request_align(parallel.attn_tp_size)
        self._verify_top_k_width = self.verify_top_k_width()
        # SGLANG_TPU_DSV41_VERIFY_TOP1_PRODUCTION: the width-1 verify serves only
        # eligible greedy batches (attention DP: when no rank samples). Off: every
        # verify of a width-1 head reads the top-1 (simulated acceptance only).
        from sglang_tpu.models.deepseek_v41.vocab_parallel_head import production_top1

        self._top1_production = production_top1()
        self._dp_step_sampled = False
        # An idle DP rank mirrors its peers' draft syncs without knowing whether they
        # sample; greedy drafts sync one [pbs, gamma] int64 either way, and sampled
        # requests take the target-only accept, as TPU EAGLE does.
        self._sampled_drafts = drafts_sample(self._dp_attention)
        if self._dp_attention:
            _check_draft_lm_head_group(
                draft_worker.model_runner.model, attn_tp_size=parallel.attn_tp_size
            )
        self._target_has_linear_attn = (
            mambaish_config(target_worker.model_runner.model_config) is not None
        )
        self._bucket: BucketState | None = None
        # The running step's host rows, shared by its draft and verify forwards.
        self._step_host_rows: StepHostRows | None = None
        # SGLANG_TPU_DSV41_VERIFY_FB_MEMO (process configuration).
        self._verify_fb_memo = _new_verify_fb_memo(
            dp_attention=self._dp_attention,
            linear_attn=self._target_has_linear_attn,
            lora=runner.lora_manager is not None,
        )
        self._kv_release_at_batch_start = bool(
            tpu_envs.SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_RELEASE_AT_BATCH_START.get()
            and tpu_envs.SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_DEFER_DROP.get()
        )
        # hash_uniforms counter; every TP rank advances it identically, once per sampled step.
        self._rng_step = torch.zeros((1,), dtype=torch.int64).to(self.device)
        # SGLANG_TPU_SPEC_TARGET_TP_DETERMINISTIC (the DSV4.1 TP8 layout): extend
        # draws the prompt's first token from hash uniforms keyed by
        # this counter and the DP group, so every rank of the TP group agrees without
        # the SPEC_TARGET broadcast. Every rank of a group runs the same extends, so
        # the counters stay equal.
        self._tp_target_draws = self._tp_deterministic_target()
        self._extend_draws = 0
        # Off (the default): no device digest, no per-extend context manager.
        self._extend_digest = (
            torch.zeros((), dtype=torch.int64).to(self.device)
            if self._tp_target_draws
            else None
        )
        self._fold_next_extend = False
        self._accept_threshold_single = get_spec().speculative_accept_threshold_single
        self._accept_threshold_acc = get_spec().speculative_accept_threshold_acc
        # Filled per batch bucket once the target compile policy exists.
        self._all_drafts: dict[int, torch.Tensor] = {}
        self._idle_inputs: dict[tuple[int, int], _IdleStepInputs] = {}
        # Benchmark knob: force the accept length (SGLANG_SIMULATE_ACC_LEN), as core DFlash does.
        self._simulate_acc_len = SIMULATE_ACC_LEN
        if self._simulate_acc_len > 0 and SIMULATE_ACC_TOKEN_MODE not in (
            "fixed",
            "real-draft-token",
        ):
            raise NotImplementedError(
                "TpuSpecWorker supports SGLANG_SIMULATE_ACC_TOKEN_MODE=fixed or "
                f"real-draft-token, got {SIMULATE_ACC_TOKEN_MODE!r}."
            )
        # real-draft-token commits the draft's real tokens and the target's greedy bonus,
        # so the output is model text (reasoning/tool parsers see real output).
        self._simulate_real_tokens = SIMULATE_ACC_TOKEN_MODE == "real-draft-token"
        # Filled per batch bucket in init_cuda_graphs when simulating.
        self._simulated_drafts: dict[int, torch.Tensor] = {}
        self._simulated_bonus: dict[int, torch.Tensor] = {}
        # Per (batch bucket, forced num_correct_drafts).
        self._simulated_correct: dict[tuple[int, int], torch.Tensor] = {}
        self._sim_accept_logged: set[tuple[int, bool]] = set()
        self._sim_accept_on_device = self._sim_accept_on_device_decision()
        # int32 [lower, upper, threshold] (spec_ops.simulated_draw_params), built
        # with the simulated tensors when _sim_accept_on_device.
        self._sim_draw_params: torch.Tensor | None = None
        register_host_batch_padder(self._pad_bs)
        # Built in init_cuda_graphs: the target KV pool it pages after does not exist yet.
        self._pd_hidden_pool: PdHiddenPool | None = None
        self._relay_pad = tpu_envs.SGLANG_TPU_DSV41_RELAY_PAD.get()
        relay_pad.check_mixed_flag(self._relay_pad)
        self._fresh_relay_rows = (
            tpu_envs.SGLANG_TPU_SPEC_FRESH_RELAY_ROWS.get() and not self._relay_pad
        )
        if self._relay_pad:
            from sglang_tpu.models.deepseek_v41.compile_policy import (
                check_relay_pad_config,
            )

            check_relay_pad_config(
                model_runner=runner,
                carries_draft_state=(
                    type(self).make_dummy_carry is not TpuSpecWorker.make_dummy_carry
                ),
            )
        # The bucket's relay scatter rows, keyed like self._bucket (relay pad only).
        self._relay_write_index: tuple[torch.Tensor, torch.Tensor] | None = None
        self._verify_input_pack = _verify_input_pack_decision(self)
        # Every worker decides (and logs) here; only a class that opts in packs.
        self._packed_result_d2h = packed_result_d2h_decision(self)

    def _init_pd_hidden_pool(self) -> PdHiddenPool | None:
        """The PD hidden pool when the decode runs the draft prompt pass, else None."""
        disagg_mode = get_disagg().disaggregation_mode
        if not pd_decode_draft_prefill() or disagg_mode == "null":
            return None
        if self._dp_attention:
            # Prebuilt batches land per DP rank; the draft pass would need the idle mirror.
            raise NotImplementedError(
                "SGLANG_TPU_PD_DECODE_DRAFT_PREFILL does not support DP attention."
            )
        pool = build_pd_hidden_pool(self.target_worker.model_runner)
        register_pd_hidden_pool(pool)
        if disagg_mode == "decode":
            register_pd_draft_prefiller(
                self.prefill_draft_from_pd,
                max_prompt_tokens=self._pd_draft_max_prompt_tokens,
            )
        return pool

    @property
    def ships_pd_hidden(self) -> bool:
        """Whether this PD prefill hands the draft's hidden rows to the decode."""
        return (
            self._pd_hidden_pool is not None
            and get_disagg().disaggregation_mode == "prefill"
        )

    def write_pd_hidden(
        self, batch: ScheduleBatch, target_hidden: torch.Tensor
    ) -> torch.Tensor:
        """Store an extend's target hidden rows for the decode; returns the kv_fence_tail."""
        assert self._pd_hidden_pool is not None
        cache_loc_cpu = batch.out_cache_loc
        assert cache_loc_cpu.device.type == "cpu", cache_loc_cpu.device
        segments = self._pd_hidden_pool.write_segments(
            cache_loc_cpu, target_hidden.shape[0]
        )
        return self._pd_hidden_pool.write(
            target_hidden, segments=segments.to(self.device, non_blocking=True)
        )

    def _pd_draft_max_prompt_tokens(self) -> int:
        """The decode draft prompt pass takes a prompt in one extend bucket."""
        t_bucketer = self._compile_policy().t_bucketer
        assert t_bucketer is not None
        return t_bucketer.max_val

    def prefill_draft_from_pd(self, batch: ScheduleBatch) -> None:
        """Draft prompt pass of a PD decode's prebuilt batch, from the shipped hidden rows."""
        assert self._pd_hidden_pool is not None
        compile_policy = self._compile_policy()
        t_bucketer = compile_policy.t_bucketer
        assert t_bucketer is not None
        cap = compile_policy._extend_compile_cap()
        vocab_size = self.target_worker.model_runner.model_config.vocab_size
        for group in prebuilt_extend_groups(
            batch, max_tokens=t_bucketer.max_val, max_reqs=cap
        ):
            view = prebuilt_extend_view(batch, group, vocab_size=vocab_size)
            # The draft graphs and writer were warmed with the allocator's dtype.
            view.out_cache_loc = view.out_cache_loc.to(
                compile_policy.live_cache_loc_dtype()
            )
            padded_tokens = t_bucketer.next_bucket(max(view.extend_num_tokens, cap))
            cache_loc = pad_rows(view.out_cache_loc, padded_tokens).to(
                self.device, non_blocking=True
            )
            bonus_tokens = padded_h2d(
                torch.tensor(
                    [req.output_ids[-1] for req in view.reqs], dtype=torch.int64
                ),
                self._pad_bs(len(view.reqs)),
                self.device,
            )
            self.extend_draft_from_hidden(
                view,
                target_hidden=self._pd_hidden_pool.read(cache_loc),
                cache_loc=cache_loc,
                bonus_tokens=bonus_tokens,
            )

    def extend_draft_from_hidden(
        self,
        batch: ScheduleBatch,
        *,
        target_hidden: torch.Tensor,
        cache_loc: torch.Tensor,
        bonus_tokens: torch.Tensor,
    ) -> None:
        """The draft's prompt pass over an extend batch's target hidden [token bucket, F]."""
        raise NotImplementedError(
            f"{type(self).__name__} does not run the PD decode draft prompt pass."
        )

    def _warmup_pd_hidden(self) -> None:
        """The prefill's hidden write or the decode's read, per extend token bucket."""
        pool = self._pd_hidden_pool
        if pool is None:
            return
        compile_policy = self._compile_policy()
        assert compile_policy.t_bucketer is not None
        cap = compile_policy._extend_compile_cap()
        with torch.no_grad():
            for tokens in compile_policy.t_bucketer.buckets:
                if tokens < cap:
                    continue
                if self.ships_pd_hidden:
                    segments = pool.write_segments(
                        torch.zeros((0,), dtype=torch.int64), tokens
                    )
                    pool.write(
                        torch.zeros(
                            (tokens, pool.feature_size),
                            dtype=pool.buffer.dtype,
                            device=self.device,
                        ),
                        segments=segments.to(self.device),
                    ).cpu()
                else:
                    cache_loc = torch.zeros(
                        (tokens,), dtype=compile_policy.live_cache_loc_dtype()
                    ).to(self.device)
                    pool.read(cache_loc).cpu()
            for pbs in self._b_bucketer().buckets:
                padded_h2d(torch.zeros((0,), dtype=torch.int64), pbs, self.device)

    def init_cuda_graphs(self) -> None:
        super().init_cuda_graphs()
        # accept_drafts_candidates' TopK op must exist before its first trace.
        register_tpu_top_k_ops()
        # Before the Raiden manager, which registers it, and before its warmup.
        self._pd_hidden_pool = self._init_pd_hidden_pool()
        self._all_drafts = {
            padded_bs: torch.full(
                (padded_bs,), self.num_drafts, dtype=torch.int32, device=self.device
            )
            for padded_bs in self._b_bucketer().buckets
        }
        if self._relay_pad:
            # Scratch rows for any bucket's padded rows, the extend cap included.
            relay_pad.configure(
                max(
                    self._b_bucketer().max_val,
                    self._compile_policy()._extend_compile_cap(),
                )
            )
        # With SGLANG_TPU_SPEC_SIM_ACCEPT_COMPILED the compiled accept is built first, so
        # the eager warmups below (via _warmup_accept) consume its outputs, as serving's
        # eager consumers do. Flag off keeps the original order.
        sim_accept_first = self._sim_accept_compiled_enabled()
        if sim_accept_first:
            self._build_simulated_tensors()
            self._warmup_sim_accept_compiled()
        self._warmup_logical_bs_ops()
        self._warmup_extend_sampling()
        self._warmup_relay_and_results()
        if self._relay_pad:
            self._warmup_relay_pad()
        self._warmup_pd_hidden()
        if not self._sampled_drafts and get_disagg().disaggregation_mode != "prefill":
            self._warmup_target_only_accept()
        if (
            self._verify_top_k_width == 1
            and getattr(self, "_top1_production", True)
            and get_disagg().disaggregation_mode != "prefill"
        ):
            self._warmup_greedy_top1_accept()
        # A PD prefill server never verifies, so its mamba pool has no checkpoints.
        if (
            self._target_has_linear_attn
            and get_disagg().disaggregation_mode != "prefill"
        ):
            self._warmup_linear_attn_commit()
        if self._simulate_acc_len > 0 and not sim_accept_first:
            self._build_simulated_tensors()
        self._snapshot_warm_baseline()

    def _build_simulated_tensors(self) -> None:
        # Uploaded once, so each round only picks one (values stay data,
        # never baked into a program).
        buckets = self._b_bucketer().buckets
        self._simulated_drafts = {
            pbs: torch.full(
                (pbs, self.num_drafts), _SIMULATED_TOKEN, dtype=spec_int_dtype()
            ).to(self.device)
            for pbs in buckets
        }
        self._simulated_bonus = {
            pbs: torch.full((pbs,), _SIMULATED_TOKEN, dtype=spec_int_dtype()).to(
                self.device
            )
            for pbs in buckets
        }
        self._simulated_correct = {
            (pbs, n): torch.full((pbs,), n, dtype=spec_int_dtype()).to(self.device)
            for pbs in buckets
            for n in range(self.num_verify_rows)
        }
        if self._sim_accept_on_device:
            self._sim_draw_params = torch.tensor(
                simulated_draw_params(self._simulate_acc_len, self.num_verify_rows),
                dtype=torch.int32,
            ).to(self.device)

    def _sim_accept_on_device_decision(self) -> bool:
        """SGLANG_TPU_DSV41_SIM_ACCEPT_ON_DEVICE: the fused writer draws the
        simulated accept lengths (the sim_dev variants); logged once per process.
        Off without real-draft-token simulation or with another draw method."""
        if not tpu_envs.SGLANG_TPU_DSV41_SIM_ACCEPT_ON_DEVICE.get():
            return False
        why = "fused_writer_draws"
        if not (self._simulate_acc_len > 0 and self._simulate_real_tokens):
            why = "no_real_draft_token_simulation"
        elif SIMULATE_ACC_METHOD != "match-expected":
            why = f"method={SIMULATE_ACC_METHOD}"
        used = why == "fused_writer_draws"
        if used not in _SIM_ON_DEVICE_LOGGED:
            _SIM_ON_DEVICE_LOGGED.add(used)
            logger.info(
                "[dsv41] site=sim_accept_on_device used=%s why=%s acc_len=%s",
                used,
                why,
                self._simulate_acc_len,
            )
        return used

    @staticmethod
    def _snapshot_warm_baseline() -> None:
        # torch_tpu compiles asynchronously: wait for the warmups' compiles to land
        # in the cache, or the checker counts them as serving-time compiles.
        torch.accelerator.synchronize()
        snapshot_recompilation_baseline()

    @property
    def verify_window_rows(self) -> int:
        """Capacity for both the preceding commit and the next verification."""
        return int(max_speculative_num_draft_tokens())

    def verify_widths(self) -> Sequence[int]:
        """Active widths to warm; adaptive workers override with every reachable width."""
        return (self.num_verify_rows,)

    def _warmup_logical_bs_ops(
        self, *, batch_sizes: Sequence[int] | None = None
    ) -> None:
        # torch_tpu compiles one program per shape even for a plain H2D copy.
        max_bs = min(
            self.target_worker.model_runner.max_running_requests,
            self._b_bucketer().max_val,
        )
        live_sizes = range(1, max_bs + 1) if batch_sizes is None else batch_sizes
        # Every bucket: DP attention can run any bucket above a rank's own.
        bucket_sizes = (
            list(self._b_bucketer().buckets)
            if batch_sizes is None
            else sorted(
                {pbs for bs in live_sizes for pbs in self._decode_buckets_for(bs)}
            )
        )
        # Live bs: HOST_PADDED req_pool_indices re-uploaded after filter/merge.
        # Bucket: host-padded sampling params and the plan's padded verify window.
        int_dtype = spec_int_dtype()
        h2d_shapes = (
            [((bs,), torch.int64) for bs in live_sizes]
            + [
                ((pbs,), dtype)
                for pbs in bucket_sizes
                for dtype in (torch.int64, torch.int32, torch.float32)
            ]
            + [((pbs, 1), torch.float32) for pbs in bucket_sizes]
            + [
                ((pbs, 2 * self.verify_window_rows), int_dtype)
                for pbs in (() if self._verify_input_pack else bucket_sizes)
            ]
            # SGLANG_TPU_DSV41_VERIFY_INPUT_PACK: the window with the committed base.
            + [
                ((pbs, 2 * self.verify_window_rows + 1), int_dtype)
                for pbs in (bucket_sizes if self._verify_input_pack else ())
            ]
        )
        # The resolve gathers' dtype (SGLANG_TPU_DSV41_INT32_FUTURE_MAP: int32).
        relay_dtype = int32_future_map.future_map_int_dtype()
        with torch.no_grad(), eager_warmup() as materialize:
            # Relay pad gathers the bucket state instead (_relayed_bucket_rows).
            for bs in () if self._relay_pad else live_sizes:
                # _bucket_state pads the relayed live state to each bucket it can run.
                for padded_bs in self._decode_buckets_for(bs):
                    _warm_op(
                        pad_state_rows,
                        torch.zeros((bs,), dtype=relay_dtype, device=self.device),
                        torch.zeros((bs,), dtype=relay_dtype, device=self.device),
                        self.make_dummy_carry(bs),
                        padded_bs,
                    )
            for shape, dtype in h2d_shapes:
                materialize(
                    torch.zeros(shape, dtype=dtype).to(self.device, non_blocking=True)
                )
            for pbs in bucket_sizes:
                # _bucket_state derives live_mask from the padded pool rows.
                materialize(
                    torch.zeros((pbs,), dtype=torch.int64, device=self.device) != 0
                )
                # ... which serving holds as an upload (the scheduler's rows or
                # padded_h2d's): under EAGER_MODE=DEFER_AND_FUSE the mask over a
                # device fill above fuses the fill, a different program, so warm
                # the bare mask over an uploaded buffer too (_bucket_state ends
                # it there).
                materialize(
                    torch.zeros((pbs,), dtype=torch.int64).to(
                        self.device, non_blocking=True
                    )
                    != 0
                )
            for width, pbs in itertools.product(self.verify_widths(), bucket_sizes):
                # The generic spec-op context only knows the active width. The
                # worker owns the full-capacity candidate shape used in serving.
                if self._verify_input_pack:
                    _warm_op(
                        select_verify_rows_packed,
                        torch.zeros(
                            (pbs, 2 * self.verify_window_rows + 1),
                            dtype=int_dtype,
                            device=self.device,
                        ),
                        torch.zeros((pbs,), dtype=int_dtype, device=self.device),
                        width,
                    )
                    if self._step_start_rows:
                        # Busy and idle steps' step-start op, at this bucket x width.
                        self._warmup_step_start_rows(pbs, width)
                else:
                    _warm_op(
                        select_verify_rows,
                        torch.zeros(
                            (pbs, 2 * self.verify_window_rows),
                            dtype=int_dtype,
                            device=self.device,
                        ),
                        torch.zeros((pbs,), dtype=int_dtype, device=self.device),
                        torch.zeros((pbs,), dtype=int_dtype, device=self.device),
                        width,
                    )
                if _warm_executes():
                    # verify()'s build_verify_tokens (precompiled by the generic
                    # spec-op warmup, in these forms), executed once here too.
                    _warm_op(
                        build_verify_tokens,
                        torch.zeros((pbs,), dtype=int_dtype, device=self.device),
                        torch.zeros(
                            (pbs, width - 1), dtype=int_dtype, device=self.device
                        ),
                    )
                # Eager ops compile per input layout, so bump finalize_accept's output.
                accept = self._warmup_accept(pbs, width)
                next_seq_lens = accept.next_seq_lens
                materialize((next_seq_lens + width).to(torch.int32))
                if self._rank_check_runs():
                    # The rank check's digest and its host read, at this bucket.
                    self._rank_check_digest(accept).cpu()
            if self._dp_attention:
                # After the step-start op warmups above, which the builder calls.
                self._warmup_idle_step_inputs(bucket_sizes, materialize)

    def _warmup_idle_step_inputs(
        self,
        bucket_sizes: Sequence[int],
        materialize: Callable[[torch.Tensor], None],
    ) -> None:
        """The idle step builder itself at every bucket: an idle DP rank runs
        whichever bucket its peers agree on (_forward_idle_decode).

        Its live mask is an eager op over the uploaded pool rows. Under
        EAGER_MODE=DEFER_AND_FUSE the device-filled mask the loop above warms
        fuses its fill, so it is a different program. Built and dropped: serving
        still builds (and caches) its own inputs."""
        for pbs in bucket_sizes:
            materialize(self._build_idle_step_inputs(pbs).live_mask)

    def _warmup_accept(self, padded_bs: int, width: int) -> AcceptResult:
        """finalize_accept outputs at padded_bs, the inputs eager consumers see while serving."""

        def zeros(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, dtype=spec_int_dtype(), device=self.device)

        if self._sim_accept_compiled_enabled():
            # Serving's accept outputs then come from the compiled simulated accept, not
            # finalize_accept: warm the eager consumers on its outputs (the full-vocab
            # form, reachable on every server; built and warmed before these warmups).
            vocab_size = self.target_worker.model_runner.model_config.vocab_size
            return simulated_real_accept_logits_step(
                torch.zeros(
                    (padded_bs * width, vocab_size),
                    dtype=torch.float32,
                    device=self.device,
                ),
                zeros(padded_bs, width - 1),
                self._simulated_correct[(padded_bs, 0)],
                self._all_drafts[padded_bs],
                zeros(padded_bs),
                torch.ones((padded_bs,), dtype=torch.bool, device=self.device),
            )
        return finalize_accept(
            zeros(padded_bs, width - 1),
            zeros(padded_bs),
            zeros(padded_bs),
            zeros(padded_bs),
            torch.ones((padded_bs,), dtype=torch.bool, device=self.device),
        )

    @property
    def retraction_draft_kv_pools(self) -> tuple[KVCache, ...]:
        # Core backs up only EAGLE draft pools; without these, a request resumed
        # on a PD decode server drafts over whatever KV its new slots hold.
        pools = tuple(
            runner.token_to_kv_pool for runner in self._draft_worker.draft_runners
        )
        disagg = get_disagg()
        if (
            disagg.disaggregation_mode == "decode"
            and disagg.disaggregation_decode_retraction_backup == "cpu_tensor"
        ):
            unsupported = [
                type(pool).__name__
                for pool in pools
                if not isinstance(pool, (MHATokenToKVPool, SWAKVPool))
            ]
            if unsupported:
                raise NotImplementedError(
                    f"TpuSpecWorker cannot back up draft KV pools {unsupported} "
                    "to CPU on decode retraction; pass "
                    "--disaggregation-decode-retraction-backup none to abort "
                    "retracted requests instead."
                )
        return pools

    @abstractmethod
    def draft(
        self,
        batch: ScheduleBatch,
        bucket: BucketState,
        rows: VerifyRows,
        verify_input: TpuSpecVerifyInput,
    ) -> DraftResult:
        """Sample a draft chain d ~ q after bucket.state.bonus_tokens.

        Why: verify needs the candidate tokens d and, for sampled requests, the
        q they were drawn from (lossless acceptance divides by q).
        Noop: never; an algorithm without drafts is plain decode.
        """

    @abstractmethod
    def commit(
        self,
        batch: ScheduleBatch,
        state: SpecState,
        rows: VerifyRows,
        verify_input: TpuSpecVerifyInput,
        logits_output: LogitsProcessorOutput,
        accept: AcceptResult | PendingAccept,
    ) -> CommitResult:
        """Commit the accepted tokens: advance the prefix, update the draft context.

        accept is a PendingAccept only for a worker that sets _accept_in_writer
        (SGLANG_TPU_DSV41_ACCEPT_IN_WRITER); its commit realises it and returns
        it as CommitResult.accept.

        Why: the next draft must condition on the committed tokens' target
        features (DFlash/DSpark inject them into draft KV, EAGLE3 carries them).
        Noop: the draft-context update is a noop for a draft that never reads
        target features; the advanced SpecState must still be returned, with an
        output of the step's last KV write as kv_fence_tail.
        """

    @abstractmethod
    def extend(
        self, batch: ScheduleBatch, *, pp_proxy_tensors: PPProxyTensors | None
    ) -> GenerationBatchResult:
        """Extend: target forward on new prompt tokens, seed the draft context, set next_draft_input.

        next_draft_input.kv_fence_tail must be an output of the last KV write.
        pp_proxy_tensors carries the previous stage's activations on the last PP stage.

        Why: new prompt tokens have no draft context yet, and the first decode
        step reads its root token from next_draft_input.
        Noop: the draft seeding is a noop for a draft that never reads target
        features; the target forward and next_draft_input never are.
        """

    @abstractmethod
    def get_spec_state(self, batch: ScheduleBatch) -> SpecState:
        """Get the live [bs] SpecState from batch.spec_info.

        Why: batch.spec_info is the algorithm's own SpecInput type, which the
        scheduler carries across steps (prepare_for_decode, filter/merge).
        Noop: never; the root tokens live only there.
        """

    def verify_top_k_width(self) -> int | None:
        """The target's distributed top-k width if this algorithm's verify may read only it.

        Why: greedy and candidate acceptance need just the target's top-k, which the
        verify reduces before the vocabulary gather instead of gathering every logit.
        Noop: None keeps full-vocabulary verify logits.
        """
        return None

    @abstractmethod
    def state_to_spec_info(self, state: SpecState) -> SpecInput:
        """SpecState -> the next step's batch.spec_info.

        Why: the inverse of get_spec_state; the scheduler stores the result and
        hands it back next step.
        Noop: never.
        """

    def make_verify_input(
        self, *, batch: ScheduleBatch, verify_tokens: torch.Tensor, rows: VerifyRows
    ) -> SpecInput:
        """The algorithm's own TARGET_VERIFY spec_info for [pbs * (N + 1)] verify rows.

        Why: attention backends and the dynamo tracer key on the algorithm's
        verify type; its compile policy must warm the same structure.
        Workers using the shared verify or idle-verify path must implement this.
        A custom verify may construct its spec_info directly.
        """
        raise NotImplementedError("Shared verification requires make_verify_input().")

    def make_dummy_carry(self, rows: int) -> Any:
        """A zero draft_carry of rows rows on device, shaped and typed like serving.

        Why: warmup and idle results must hand the relay the carry's real
        layout. Noop (None) for drafts that keep their context in draft KV.
        """
        return None

    def verify(
        self,
        batch: ScheduleBatch,
        bucket: BucketState,
        rows: VerifyRows,
        draft_result: DraftResult,
        verify_input: TpuSpecVerifyInput,
        *,
        grammar_barrier: Callable[[], None] | None = None,
        defer_accept: bool = False,
    ) -> tuple[LogitsProcessorOutput, AcceptResult | PendingAccept]:
        """Score [r, d] with the target in one forward and accept losslessly.

        The returned LogitsProcessorOutput holds [pbs * (N + 1), ...] verify rows:
        next_token_logits is p (or its distributed top-k when the accept reads only
        that), hidden_states is the target feature phi.

        defer_accept (step() only, SGLANG_TPU_DSV41_ACCEPT_IN_WRITER): when the
        accept may run inside commit's draft KV writer (_fused_accept_variant),
        return a PendingAccept with its inputs instead; commit realises it.
        """
        # Ahead of the verify's first read of the draft, which waits for the draft;
        # a draft worker may have built them already, before its length read.
        slot_metadata.prepare(
            self.target_worker.model_runner.attn_backend,
            verify_input.req_pool_indices_cpu,
            reuse=True,
            kv_len_bound=self._slot_kv_len_bound(verify_input),
        )
        verify_tokens = draft_result.verify_tokens
        if verify_tokens is None:
            verify_tokens = build_verify_tokens(
                bucket.state.bonus_tokens, draft_result.draft_tokens
            )
        spec_info = self.make_verify_input(
            batch=batch,
            verify_tokens=verify_tokens,
            rows=rows,
        )
        # SGLANG_TPU_DSV41_WRITER_IN_TAIL: the writer's inputs, built before the
        # launch, for the verify program to run the writer at its end.
        tail_writer_step = (
            self._tail_writer_carry(bucket, draft_result, rows, verify_input, batch)
            if defer_accept and getattr(self, "_writer_in_tail", False)
            else None
        )
        if tail_writer_step is not None:
            from sglang_tpu.models.deepseek_v41 import tail_writer

            tail_writer.set_pending(tail_writer_step[0])
        try:
            logits_output = self._forward_target_verify(
                batch=batch,
                bucket_state=bucket.state,
                verify_tokens=verify_tokens,
                rows=rows,
                verify_input=verify_input,
                spec_info=spec_info,
                logits_output_mode=self._verify_logits_output_mode(
                    bucket, draft_result, batch
                ),
                host_rows=(
                    None
                    if self._step_host_rows is None
                    else self._step_host_rows.verify_rows()
                ),
            )
        finally:
            if tail_writer_step is not None:
                # Taken by the verify policy's call; never left for a later forward.
                tail_writer.take_pending()
        if tail_writer_step is not None:
            carry, merged_accept = tail_writer_step
            self._check_tail_writer_output(bucket, logits_output, carry.variant)
            if merged_accept is not None:
                # Not a rank-check step (a committing carry is built only then):
                # the check counts this verify as the fused writer's does.
                self._count_unchecked_verify()
                return logits_output, merged_accept
            # A carry committing nothing (attention DP: this rank's step does not
            # fuse to the program its peers run): its own accept and writer follow.
        if defer_accept:
            variant = self._fused_accept_variant(
                bucket, draft_result, logits_output, batch=batch
            )
            if variant is not None and not self._rank_check_due():
                # Not a rank-check step: the check only counts this verify.
                self._count_unchecked_verify()
                return logits_output, self._pending_accept(
                    variant, bucket, draft_result, logits_output
                )
            if variant is not None:
                # A rank-check step (under TP): the digest reads the accept
                # before commit, so this step runs the standalone accept op.
                self._accept_in_writer_rank_check_steps += 1
                logger.info(
                    "[dsv41] site=accept_in_writer rank_check_unfused_steps=%d "
                    "verify_step=%d",
                    self._accept_in_writer_rank_check_steps,
                    self._verify_ct + 1,
                )
        accept = self._accept(bucket, draft_result, logits_output)
        self._check_rank_agreement(accept)
        return logits_output, accept

    def _tail_writer_carry(self, bucket, draft_result, rows, verify_input, batch=None):
        """SGLANG_TPU_DSV41_WRITER_IN_TAIL's carry for this verify; workers without
        the writer-in-tail path never carry (TpuBlockSpecWorker overrides it)."""
        return None

    def _fused_accept_variant(
        self,
        bucket: BucketState,
        draft_result: DraftResult,
        logits_output: LogitsProcessorOutput,
        batch: ScheduleBatch | None = None,
    ) -> str | None:
        """The fused accept variant serving's step runs for this verify, or None
        (the standalone accept op); _fused_accept_variant_of on this step.

        Every input is shared by the TP group (the bucket, the batch's sampling
        kind, the logits form the verify asked for, static config), so all
        ranks pick the same writer program. A verify whose logits form is not
        the requested one would make that choice rank-local: hard fail."""
        has_top_k = bool(logits_output.has_next_token_global_top_k)
        variant = self._fused_accept_variant_of(
            padded_bs=int(draft_result.draft_tokens.shape[0]),
            has_top_k=has_top_k,
            greedy=bucket.temperatures is None or bucket.top_ks is None,
        )
        # Only a step that would take a fused writer under TP needs the form
        # check (DP8 and unfusable steps keep their control flow unchanged).
        if (
            variant is not None
            and self._rank_check_runs()
            and has_top_k
            != (
                self._verify_logits_output_mode(bucket, draft_result, batch)
                is LogitsOutputMode.DISTRIBUTED_TOP_K
            )
        ):
            raise RuntimeError(
                "ACCEPT_IN_WRITER: the verify's logits form (top-k="
                f"{has_top_k}) is not the one it requested"
            )
        return variant

    def _check_tail_writer_output(self, bucket, logits_output, variant) -> None:
        """WRITER_IN_TAIL: a carried verify returned the writer's outputs, in the
        logits form its variant was picked for (as _fused_accept_variant checks the
        separate path); hard fail here, naming the step, rather than in commit."""
        from sglang_tpu.models.deepseek_v41 import tail_writer

        has_top_k = bool(logits_output.has_next_token_global_top_k)
        if tail_writer.writer_of(logits_output) is None:
            raise RuntimeError(
                "WRITER_IN_TAIL: the verify did not run the carried writer "
                f"(variant={variant}, padded_bs={bucket.live_mask.shape[0]})"
            )
        if has_top_k != variant.endswith("_top_k"):
            raise RuntimeError(
                f"WRITER_IN_TAIL: the verify's logits form (top-k={has_top_k}) is "
                f"not the one variant {variant} was picked for"
            )

    def _fused_accept_variant_of(
        self, *, padded_bs: int, has_top_k: bool, greedy: bool
    ) -> str | None:
        """The one predicate of SGLANG_TPU_DSV41_ACCEPT_IN_WRITER: it decides at
        runtime (_fused_accept_variant) and builds the writer's warm set
        (_fused_accept_warm_set). Mirrors _accept's dispatch: the variant
        (spec_ops.FUSED_ACCEPT) of the compiled accept op _accept would call, when
        that op is deterministic (no rng_step) and nothing reads the accept
        before commit's writer; else None.

        Gates: the worker's decision (env, opt-in, PACKED_RESULT_D2H); no
        linear attention (its commit reads the accept first); compiled
        simulation (SIM_ACCEPT_COMPILED) for the simulated
        variants. Idle steps never verify, so never fuse. The TP rank check is
        a per-step gate in verify (_rank_check_due), not part of the predicate:
        both forms are warmed at every bucket.
        """
        if not self._accept_in_writer or self._target_has_linear_attn:
            return None
        if self._simulate_acc_len > 0:
            if not self._simulate_real_tokens:
                return None  # fixed-token simulation: finalize_accept
            if not self._sim_accept_compiled(padded_bs):
                return None
            prefix = "sim_dev_" if self._sim_accept_on_device else "sim_"
            return prefix + ("top_k" if has_top_k else "logits")
        if not greedy:
            return None  # sampled / filtered / target-only / candidates: rng_step
        if has_top_k:
            return "greedy_top_k"
        # _accept's greedy (temperatures or top_ks None) is wider than the
        # verify's (temperatures None): with top-k negotiated, a full-vocab
        # verify of an _accept-greedy batch keeps accept_greedy_step (warmed by
        # its own op), so greedy_logits fuses only without negotiated top-k.
        if self._verify_top_k_width is not None:
            return None
        return "greedy_logits"

    def _fused_accept_warm_set(self) -> list[tuple[str, int]]:
        """Every (variant, bucket) _fused_accept_variant can return while serving:
        the predicate over each bucket and each batch kind (greedy or not, with
        draft candidates or not), its top-k as the verify reads it
        (_verify_reads_top_k)."""
        forms = set()
        for pbs in self._b_bucketer().buckets:
            for greedy, candidates in itertools.product((True, False), repeat=2):
                variant = self._fused_accept_variant_of(
                    padded_bs=pbs,
                    has_top_k=self._verify_reads_top_k(
                        greedy=greedy, candidates=candidates
                    ),
                    greedy=greedy,
                )
                if variant is not None:
                    forms.add((variant, pbs))
        return sorted(forms, key=lambda f: (f[1], f[0]))

    def _pending_accept(
        self,
        variant: str,
        bucket: BucketState,
        draft_result: DraftResult,
        logits_output: LogitsProcessorOutput,
    ) -> PendingAccept:
        """The inputs _accept would pass that variant's op, in its order (the same
        tensors; the simulated sampler drawn once, as _accept draws it)."""
        if variant.endswith("_top_k"):
            target = logits_output.next_token_global_top_k_token_ids
        else:
            target = logits_output.next_token_logits
        return self._pending_accept_on(variant, bucket, draft_result, target)

    def _pending_accept_on(
        self,
        variant: str,
        bucket: BucketState,
        draft_result: DraftResult,
        target: torch.Tensor,
    ) -> PendingAccept:
        """_pending_accept with ``target`` as the verify's top-k ids or logits."""
        draft_tokens = draft_result.draft_tokens
        bs, n = draft_tokens.shape
        forced = ()
        if variant.startswith("sim_dev_"):
            # The writer draws each request's length: no host draw.
            forced = (self._sim_draw_params,)
            rows = bs * (n + 1)
        elif variant.startswith("sim_"):
            forced = (self._simulated_accept(bs)[0],)
            rows = bs * (n + 1)
        else:
            rows = bs * self.num_verify_rows
        if variant.endswith("_top_k"):
            assert target.shape == (rows, self._top_k_ids_width()), target.shape
        else:
            assert target.shape[0] == rows, target.shape
        return PendingAccept(
            variant=variant,
            inputs=(
                target,
                draft_tokens,
                *forced,
                draft_result.num_verify_drafts,
                bucket.state.seq_lens,
                bucket.live_mask,
            ),
        )

    def _rank_check_digest(self, accept: AcceptResult) -> torch.Tensor:
        """The rank check's device digest (int64 [3] or [5]); warmed at every verify
        bucket (_warmup_logical_bs_ops), since its eager ops compile per shape."""
        fields = [
            self._rng_step.view(()),
            accept.accept_tokens.sum(),
            accept.next_seq_lens.sum(),
        ]
        if getattr(self, "_tp_target_draws", False):
            # TP-deterministic first tokens: the extend count and the rolling digest
            # of every extend's sampled tokens since startup.
            fields += [
                torch.tensor(self._extend_draws, dtype=torch.int64).to(
                    self._rng_step.device
                ),
                self._extend_digest.view(()),
            ]
        return torch.stack([f.to(torch.int64) for f in fields])

    def _rank_check_runs(self) -> bool:
        return bool(
            getattr(self, "_rank_check_interval", 0) > 0
            and self._tp_group.world_size > 1
        )

    def _rank_check_due(self) -> bool:
        """Whether this step's verify is a rank-check step: the next
        _check_rank_agreement call digests. From the verify count every TP rank
        advances in lockstep (one per verify), never from local data, so all
        ranks of the group agree on it each step."""
        return (
            self._rank_check_runs()
            and (self._verify_ct + 1) % self._rank_check_interval == 0
        )

    def _count_unchecked_verify(self) -> None:
        """_check_rank_agreement's count for a verify that is not a rank-check
        step and has no realised accept (SGLANG_TPU_DSV41_ACCEPT_IN_WRITER), so
        the check runs on the same verify steps as without the fused writer."""
        if self._rank_check_runs():
            assert not self._rank_check_due()
            self._verify_ct += 1

    def _check_rank_agreement(self, accept: AcceptResult) -> None:
        """Raise if TP ranks committed different tokens; nothing broadcasts them."""
        if not self._rank_check_runs():
            return
        self._verify_ct += 1
        if self._verify_ct % self._rank_check_interval:
            return
        digest = self._rank_check_digest(accept).cpu()
        gathered = [torch.empty_like(digest) for _ in range(self._tp_group.world_size)]
        torch.distributed.all_gather(gathered, digest, group=self._tp_group.cpu_group)
        if any(not torch.equal(g, gathered[0]) for g in gathered):
            raise RuntimeError(
                f"TP ranks diverged at verify step {self._verify_ct}: "
                f"[rng_step, sum(accept_tokens), sum(next_seq_lens)(, extend_draws, "
                f"extend_digest)] per rank = "
                f"{[g.tolist() for g in gathered]}"
            )

    def _top_k_ids_width(self) -> int:
        """Columns of the verify's top-k ids: 1 for the top-1 greedy verify
        (negotiated width 1), else TARGET_CANDIDATES."""
        # getattr: accept-only test doubles never negotiate a width.
        return (
            1 if getattr(self, "_verify_top_k_width", None) == 1 else TARGET_CANDIDATES
        )

    def _verify_logits_output_mode(
        self,
        bucket: BucketState,
        draft_result: DraftResult,
        batch: ScheduleBatch | None = None,
    ) -> LogitsOutputMode:
        """DISTRIBUTED_TOP_K when the accept reads only the target's top-k (eligible greedy or candidates)."""
        if not getattr(self, "_top1_production", True):
            if self._verify_reads_top_k(
                greedy=bucket.temperatures is None,
                candidates=draft_result.draft_candidates is not None,
            ):
                return LogitsOutputMode.DISTRIBUTED_TOP_K
            return LogitsOutputMode.FULL_VOCAB
        if (
            self._verify_top_k_width == 1
            and getattr(self, "_dp_attention", False)
            and (
                batch is None
                or getattr(batch, "is_tpu_sampled_in_batch", True)
                or getattr(self, "_dp_step_sampled", False)
            )
        ):
            # Under attention DP the vocab-parallel head's collectives pair across
            # all DP ranks: every rank must agree via the MLP-synced vote.
            return LogitsOutputMode.FULL_VOCAB
        batch_allows = True
        if batch is not None:
            if getattr(batch, "sampling_info", None) is not None:
                batch_allows = can_use_greedy_top1(batch)
            else:
                batch_allows = not (
                    getattr(batch, "return_logprob", False)
                    or getattr(batch, "has_grammar", False)
                )
        greedy_eligible = (
            bucket.temperatures is None
            and getattr(bucket, "top_ks", None) is None
            and getattr(bucket, "greedy_top1_eligible", True)
            and batch_allows
        )
        if self._verify_reads_top_k(
            greedy=greedy_eligible,
            candidates=draft_result.draft_candidates is not None,
        ):
            return LogitsOutputMode.DISTRIBUTED_TOP_K
        return LogitsOutputMode.FULL_VOCAB

    def _verify_reads_top_k(self, *, greedy: bool, candidates: bool) -> bool:
        """_verify_logits_output_mode's rule: a negotiated top-k width and an
        eligible greedy batch (or draft candidates at width TARGET_CANDIDATES).

        At width 1 (DSV4.1 top-1 FP8 verify head), ONLY eligible greedy batches
        use DISTRIBUTED_TOP_K — both in real serving and under simulation.
        Non-greedy (temp > 0) or candidate batches always keep FULL_VOCAB."""
        if self._verify_top_k_width is None:
            return False
        if self._verify_top_k_width == 1:
            # Without VERIFY_TOP1_PRODUCTION the width-1 head is negotiated only
            # under simulated real-draft-token acceptance, whose accept reads the
            # top-1 whatever the batch samples.
            return greedy if getattr(self, "_top1_production", True) else True
        return greedy or candidates

    def _accept(
        self,
        bucket: BucketState,
        draft_result: DraftResult,
        logits_output: LogitsProcessorOutput,
    ) -> AcceptResult:
        """Accept and finalize in one program; ranks agree without a broadcast (hash_uniforms)."""
        draft_tokens = draft_result.draft_tokens
        state = bucket.state
        if self._simulate_acc_len > 0 and self._simulate_real_tokens:
            forced_correct, _, _ = self._simulated_accept(draft_tokens.shape[0])
            if self._sim_accept_compiled(draft_tokens.shape[0]):
                bs, n = draft_tokens.shape
                if logits_output.has_next_token_global_top_k:
                    top_ids = logits_output.next_token_global_top_k_token_ids
                    assert top_ids.shape == (bs * (n + 1), self._top_k_ids_width()), (
                        top_ids.shape
                    )
                    op, target = simulated_real_accept_top_k_step, top_ids
                else:
                    op = simulated_real_accept_logits_step
                    target = logits_output.next_token_logits
                    assert target.shape[0] == bs * (n + 1), target.shape
                return op(
                    target,
                    draft_tokens,
                    forced_correct,
                    draft_result.num_verify_drafts,
                    state.seq_lens,
                    bucket.live_mask,
                )
            if logits_output.has_next_token_global_top_k:
                target_argmax = logits_output.next_token_global_top_k_token_ids[:, 0]
            else:
                target_argmax = torch.argmax(logits_output.next_token_logits, dim=-1)
            bs, n = draft_tokens.shape
            num_correct_drafts, bonus_tokens = simulated_real_draft_accept_inputs(
                target_argmax.reshape(bs, n + 1),
                draft_tokens,
                forced_correct,
                draft_result.num_verify_drafts,
            )
            return finalize_accept(
                draft_tokens,
                num_correct_drafts,
                bonus_tokens,
                state.seq_lens,
                bucket.live_mask,
            )
        if self._simulate_acc_len > 0:
            num_correct_drafts, bonus_tokens, draft_tokens = self._simulated_accept(
                draft_tokens.shape[0]
            )
            return finalize_accept(
                draft_tokens,
                num_correct_drafts,
                bonus_tokens,
                state.seq_lens,
                bucket.live_mask,
            )
        num_rows = draft_tokens.shape[0] * self.num_verify_rows
        if logits_output.has_next_token_global_top_k:
            top_logits = logits_output.next_token_global_top_k_logits
            top_ids = logits_output.next_token_global_top_k_token_ids
            assert top_ids.shape == (num_rows, self._top_k_ids_width()), top_ids.shape
            if bucket.temperatures is None or bucket.top_ks is None:
                return accept_greedy_top_k_step(
                    top_ids,
                    draft_tokens,
                    draft_result.num_verify_drafts,
                    state.seq_lens,
                    bucket.live_mask,
                )
            assert top_ids.shape == (num_rows, TARGET_CANDIDATES), top_ids.shape
            assert draft_result.draft_candidates is not None
            assert bucket.target_candidates
            draft_ids, draft_logits = draft_result.draft_candidates
            accept, self._rng_step = accept_top_k_candidates_step(
                top_logits,
                top_ids,
                draft_tokens,
                draft_result.num_verify_drafts,
                draft_ids,
                draft_logits,
                bucket.temperatures,
                bucket.top_ks,
                state.seq_lens,
                bucket.live_mask,
                self._rng_step,
                self._block_verification,
            )
            return accept
        target_logits = logits_output.next_token_logits
        assert target_logits.shape[0] == num_rows, (
            "verify logits must keep the bucket rows"
        )
        if bucket.temperatures is None or bucket.top_ks is None:
            return accept_greedy_step(
                target_logits,
                draft_tokens,
                draft_result.num_verify_drafts,
                state.seq_lens,
                bucket.live_mask,
            )
        if draft_result.draft_candidates is not None:
            # The draft only sends candidates when the bucket allows it.
            assert bucket.target_candidates
            draft_ids, draft_logits = draft_result.draft_candidates
            accept, self._rng_step = accept_candidates_step(
                target_logits,
                draft_tokens,
                draft_result.num_verify_drafts,
                draft_ids,
                draft_logits,
                bucket.temperatures,
                bucket.top_ks,
                state.seq_lens,
                bucket.live_mask,
                self._rng_step,
                self._block_verification,
            )
        elif draft_result.draft_logits is None:
            # A deterministic draft is a one-hot q: TPU EAGLE's target-only rule.
            accept, self._rng_step = accept_target_only_step(
                target_logits,
                draft_tokens,
                draft_result.num_verify_drafts,
                bucket.temperatures,
                bucket.top_ks,
                bucket.top_ps,
                bucket.min_ps,
                self._accept_threshold_single,
                self._accept_threshold_acc,
                state.seq_lens,
                bucket.live_mask,
                self._rng_step,
            )
        elif bucket.need_filters:
            accept, self._rng_step = accept_sampled_filtered_step(
                target_logits,
                draft_tokens,
                draft_result.num_verify_drafts,
                draft_result.draft_logits.float(),
                bucket.temperatures,
                bucket.top_ks,
                bucket.top_ps,
                bucket.min_ps,
                state.seq_lens,
                bucket.live_mask,
                self._rng_step,
            )
        else:
            accept, self._rng_step = accept_sampled_step(
                target_logits,
                draft_tokens,
                draft_result.num_verify_drafts,
                draft_result.draft_logits.float(),
                bucket.temperatures,
                bucket.top_ks,
                state.seq_lens,
                bucket.live_mask,
                self._rng_step,
            )
        return accept

    def _sim_accept_compiled(self, padded_bs: int) -> bool:
        """Whether the simulated real-draft-token accept runs as one compiled program;
        logged once per (bucket, used)."""
        used = tpu_envs.SGLANG_TPU_SPEC_SIM_ACCEPT_COMPILED.get()
        key = (int(padded_bs), bool(used))
        if key not in self._sim_accept_logged:
            self._sim_accept_logged.add(key)
            logger.info("[spec] site=sim_accept_compiled bs=%d used=%s", key[0], key[1])
        return bool(used)

    def _sim_accept_compiled_enabled(self) -> bool:
        """Serving will run a simulated_real_accept_*_step: simulated real-draft-token
        accept, a server that verifies, and the flag."""
        # The flag first: with it off (the default) nothing else is read, so
        # workers and test doubles without the simulation attributes are unaffected.
        return bool(
            tpu_envs.SGLANG_TPU_SPEC_SIM_ACCEPT_COMPILED.get()
            and self._simulate_acc_len > 0
            and self._simulate_real_tokens
            and get_disagg().disaggregation_mode != "prefill"
        )

    def _warmup_sim_accept_compiled(self) -> None:
        """The simulated accept ops serving can call, at every bucket and verify width:
        the full-vocab one (float32 logits, as the other full-vocab accept warmups)
        always, since a verify without draft candidates (e.g. sampled batches) gathers no
        top-k; the top-k one (int32 ids, width _top_k_ids_width) too when the verify
        can gather top-k."""
        if not self._sim_accept_compiled_enabled():
            return

        def zeros(*shape: int, dtype=None) -> torch.Tensor:
            dtype = spec_int_dtype() if dtype is None else dtype
            return torch.zeros(shape, dtype=dtype, device=self.device)

        vocab_size = self.target_worker.model_runner.model_config.vocab_size
        forms = [(simulated_real_accept_logits_step, vocab_size, torch.float32)]
        if self._verify_top_k_width is not None:
            forms.append(
                (
                    simulated_real_accept_top_k_step,
                    self._top_k_ids_width(),
                    torch.int32,
                )
            )
        with torch.no_grad():
            for (op, cols, dtype), width, pbs in itertools.product(
                forms, self.verify_widths(), self._b_bucketer().buckets
            ):
                warmup_compiled_op(
                    op,
                    zeros(pbs * width, cols, dtype=dtype),
                    zeros(pbs, width - 1),
                    self._simulated_correct[(pbs, 0)],
                    self._all_drafts[pbs],
                    zeros(pbs),
                    torch.ones((pbs,), dtype=torch.bool, device=self.device),
                )

    def _simulated_accept(
        self, padded_bs: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forced num_correct_drafts, bonus_tokens and draft_tokens, all _SIMULATED_TOKEN."""
        # Host CPU RNG, seeded alike on every rank, as in apply_dflash_simulated_acceptance.
        commit_len = sample_simulated_acc_len(
            self._simulate_acc_len, SIMULATE_ACC_METHOD, self.num_verify_rows
        )
        return (
            self._simulated_correct[(padded_bs, commit_len - 1)],
            self._simulated_bonus[padded_bs],
            self._simulated_drafts[padded_bs],
        )

    def step(
        self,
        batch: ScheduleBatch,
        bucket: BucketState,
        verify_input: TpuSpecVerifyInput,
        *,
        grammar_barrier: Callable[[], None] | None = None,
    ) -> tuple[CommitResult, LogitsProcessorOutput, AcceptResult]:
        # Algorithms that only need these rows after drafting can fuse their preparation.
        if self._step_start_rows and verify_input.verify_window_packed is not None:
            # The draft inputs and commit's ring rows come with the rows, from
            # one program; draft() and commit() take them for these rows only.
            self._step_start = self._select_busy_step_start_rows(
                verify_input.verify_window_packed,
                bucket.state.seq_lens,
                bonus_tokens=bucket.state.bonus_tokens,
                live_mask=bucket.live_mask,
                req_pool_indices=bucket.state.req_pool_indices,
            )
            rows = self._step_start.rows
        else:
            self._before_step_without_step_start()
            if (
                self._verify_input_pack
                and verify_input.verify_window_packed is not None
            ):
                rows = select_verify_rows_packed(
                    verify_input.verify_window_packed,
                    bucket.state.seq_lens,
                    self.num_verify_rows,
                )
            else:
                rows = select_verify_rows(
                    verify_input.verify_cache_candidates,
                    verify_input.committed_lens,
                    bucket.state.seq_lens,
                    self.num_verify_rows,
                )
        try:
            self._step_host_rows = self._new_step_host_rows(
                seq_lens=bucket.state.seq_lens, verify_input=verify_input
            )
            from sglang_tpu.envs import host3_fast_enabled

            if host3_fast_enabled():
                commit_cm = None
                commit_entered = False
                exc_info: tuple = (None, None, None)
                try:
                    try:
                        with host_input_memo.step_scope(verify_input):
                            draft_result = self.draft(batch, bucket, rows, verify_input)
                            if rows is None:
                                rows = self._step_start.rows
                                self._rows_in_trace_step = True
                            commit_cm = self._commit_in_verify_window(
                                bucket, rows, draft_result, batch=batch
                            )
                            if commit_cm is not _NO_WINDOW:
                                commit_cm.__enter__()
                                commit_entered = True
                            if self._accept_in_writer:
                                logits_output, accept = self.verify(
                                    batch,
                                    bucket,
                                    rows,
                                    draft_result,
                                    verify_input,
                                    grammar_barrier=grammar_barrier,
                                    defer_accept=True,
                                )
                            else:
                                logits_output, accept = self.verify(
                                    batch,
                                    bucket,
                                    rows,
                                    draft_result,
                                    verify_input,
                                    grammar_barrier=grammar_barrier,
                                )
                    finally:
                        self._step_host_rows = None
                        self._rows_in_trace_step = False
                    if self._target_has_linear_attn:
                        self._commit_linear_attn_states(
                            batch=batch,
                            accept=accept,
                            pre_verify_lens=bucket.state.seq_lens,
                            verify_input=verify_input,
                        )
                    committed = self.commit(
                        batch, bucket.state, rows, verify_input, logits_output, accept
                    )
                except BaseException:
                    exc_info = sys.exc_info()
                    raise
                finally:
                    if commit_entered:
                        commit_cm.__exit__(*exc_info)
            else:
                with contextlib.ExitStack() as commit_window:
                    try:
                        with host_input_memo.step_scope(verify_input):
                            draft_result = self.draft(batch, bucket, rows, verify_input)
                            if rows is None:
                                # SGLANG_TPU_DSV41_STEP_START_IN_DRAFT: the draft program
                                # ran the step-start op and returned the rows; the verify
                                # builds its row fields in its own program.
                                rows = self._step_start.rows
                                self._rows_in_trace_step = True
                            commit_window.enter_context(
                                self._commit_in_verify_window(
                                    bucket, rows, draft_result, batch=batch
                                )
                            )
                            logits_output, accept = self.verify(
                                batch,
                                bucket,
                                rows,
                                draft_result,
                                verify_input,
                                grammar_barrier=grammar_barrier,
                                # SGLANG_TPU_DSV41_ACCEPT_IN_WRITER only: off, the call is as before.
                                **(
                                    {"defer_accept": True} if self._accept_in_writer else {}
                                ),
                            )
                    finally:
                        self._step_host_rows = None
                        self._rows_in_trace_step = False
                    if self._target_has_linear_attn:
                        self._commit_linear_attn_states(
                            batch=batch,
                            accept=accept,
                            pre_verify_lens=bucket.state.seq_lens,
                            verify_input=verify_input,
                        )
                    committed = self.commit(
                        batch, bucket.state, rows, verify_input, logits_output, accept
                    )
            if isinstance(accept, PendingAccept) or _is_tail_writer_accept(accept):
                # Realised by commit's draft KV writer (or, WRITER_IN_TAIL, by the
                # verify program's): the step's AcceptResult.
                accept = committed.accept
                assert accept is not None
        finally:
            self._step_start = None
        return committed, logits_output, accept

    def _commit_in_verify_window(
        self,
        bucket: BucketState,
        rows: VerifyRows,
        draft_result: DraftResult,
        batch: ScheduleBatch | None = None,
    ) -> contextlib.AbstractContextManager:
        """The span from step()'s verify to its commit, in which a worker may run
        the verify and commit's writer as one program
        (SGLANG_TPU_DSV41_COMMIT_IN_VERIFY); none by default."""
        del bucket, rows, draft_result, batch
        return _NO_WINDOW

    def _select_step_start_rows(
        self,
        verify_window_packed: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        bonus_tokens: torch.Tensor,
        live_mask: torch.Tensor,
        req_pool_indices: torch.Tensor,
    ) -> StepStartRows:
        """The step-start op (SGLANG_TPU_DSV41_STEP_START_ROWS) on device inputs;
        only a worker that sets _step_start_rows implements it."""
        raise NotImplementedError(type(self).__name__)

    def _before_step_without_step_start(self) -> None:
        """step() runs no step-start op this step (a worker may finish work held
        for it first)."""

    def _select_busy_step_start_rows(self, *args, **kwargs) -> StepStartRows:
        """step()'s step-start op (the idle step builder calls
        _select_step_start_rows itself); a worker may run more work in it."""
        return self._select_step_start_rows(*args, **kwargs)

    def _warmup_step_start_rows(self, padded_bs: int, width: int) -> None:
        """Warm _select_step_start_rows at one bucket x verify width."""
        raise NotImplementedError(type(self).__name__)

    def _slot_kv_len_bound(self, verify_input: TpuSpecVerifyInput) -> int:
        # The committed base may trail the device by a commit; the verify writes
        # up to its candidate window past it. An idle DP rank has no requests.
        window = 2 * self.verify_window_rows
        memoized = host_input_memo.slot_kv_len_bound(verify_input, window)
        if memoized is not None:
            return memoized
        seq = verify_input.seq_lens_cpu
        committed = int(seq.max()) if seq.numel() else 0
        return committed + window

    def _commit_linear_attn_states(
        self,
        *,
        batch: ScheduleBatch,
        accept: AcceptResult,
        pre_verify_lens: torch.Tensor,
        verify_input: TpuSpecVerifyInput,
    ) -> None:
        """Select each slot's verify checkpoint at its last accepted token, and
        the checkpoints radix tracking snapshots."""
        runner = self.target_worker.model_runner
        attn_backend = runner.attn_backend
        assert isinstance(attn_backend, HybridLinearAttnBackend), type(attn_backend)
        track_indices, steps_to_track = batch.mamba_track_indices, None
        if track_indices is not None:
            track_grid = mamba_track_grid(batch.tree_cache.page_size)
            if self._may_cross_track_boundary(verify_input, track_grid):
                # Device lengths: under overlap the host committed_lens trail by one commit.
                steps_to_track = verify_track_steps(
                    pre_verify_lens, accept.last_steps, track_grid
                )
            else:
                track_indices = None
        # Slots come from the verify forward's bucket metadata; padded rows accept 0,
        # so their -1 step leaves the slot untouched.
        attn_backend.update_mamba_state_after_mtp_verify(
            last_correct_step_indices=accept.last_steps,
            mamba_track_indices=track_indices,
            mamba_steps_to_track=steps_to_track,
            model=runner.model,
        )

    def _may_cross_track_boundary(
        self, verify_input: TpuSpecVerifyInput, track_grid: int
    ) -> bool:
        """Whether a request may cross a track boundary in this verify: its device
        length runs from at least the host committed base to at most the KV bound."""
        low = verify_input.seq_lens_cpu
        high, _ = verify_input.kv_lens_after_rows(self.num_verify_rows)
        return bool((low // track_grid != high // track_grid).any())

    def forward_batch_generation(
        self,
        batch: ScheduleBatch,
        on_publish: Callable[[torch.Tensor], None] | None = None,
        grammar_barrier: Callable[[], None] | None = None,
        *,
        pp_proxy_tensors: PPProxyTensors | None = None,
        on_publish_verify: Callable[[torch.Tensor], None] | None = None,
    ) -> GenerationBatchResult:
        self._check_supported(batch=batch, pp_proxy_tensors=pp_proxy_tensors)
        if self._kv_release_at_batch_start:
            # Before this batch's launches; the last batch's left the launch worker
            # ~1 ms ago at 6 rows. Correct at any time: only the cost moves.
            kv_handback.release_held()
        if getattr(batch, "mixed_verify", None) is not None:
            # A mixed prefill + verify DP step (sglang.srt.speculative.mixed_verify);
            # checked first: its verify-only and idle ranks see is_extend_in_batch.
            result = self._forward_mixed(
                batch,
                grammar_barrier=grammar_barrier,
                on_publish_verify=on_publish_verify,
            )
        elif batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            # Mixed prefill samples another token for its running requests.
            if batch.has_grammar and grammar_barrier is not None:
                grammar_barrier()
            result = self.extend(batch, pp_proxy_tensors=pp_proxy_tensors)
        elif batch.forward_mode.is_idle():
            if self._dp_attention and max(batch.global_num_tokens or (0,)) > 0:
                # DP peers decode: enter their step's collectives too.
                self._forward_idle_decode(batch)
            result = self._idle_result()
        else:
            result = self._forward_decode(batch, grammar_barrier=grammar_barrier)
        next_draft_input = result.next_draft_input
        assert isinstance(next_draft_input, HostPaddedDraftInput)
        # Rows with requests write KV; idle rows write only the reserved slot 0.
        assert not batch.reqs or next_draft_input.kv_fence_tail is not None
        if on_publish is not None:
            on_publish(result.new_seq_lens)
        return result

    def _forward_mixed(
        self,
        batch: ScheduleBatch,
        *,
        grammar_barrier: Callable[[], None] | None,
        on_publish_verify: Callable[[torch.Tensor], None] | None,
    ) -> GenerationBatchResult:
        """A mixed prefill + verify DP step, run as its verify half then its prompt
        half (two forwards). Every rank runs both halves in this order at the
        plan's shapes; a rank without a part runs that half idle.

        - Verify half: the decode step of the running requests at the plan's
          verify bucket (``global_num_tokens`` = every rank's verify count).
        - Prompt half: the extend of the prompt batch at the step's MLP-synced
          token counts.

        Returns the prompt part's result with the verify part's result as
        ``mixed_verify_result`` (scheduler: process_batch_result_prefill /
        _decode), or the verify-only rank's decode result, or an idle result.
        """
        from sglang.srt.speculative.mixed_verify import mixed_parts
        from sglang_tpu.experimental.speculative.mixed_step import (
            idle_like,
            verify_sync_fields,
        )

        plan = batch.mixed_verify
        prompt, verify = mixed_parts(batch)
        self._mixed_steps += 1
        if verify is not None and verify is not batch:
            self._check_supported(batch=verify, pp_proxy_tensors=None)
        sync = verify_sync_fields(plan)
        if verify is not None and verify is not batch:
            # The MLP sync wrote this step's gathered columns on the synced
            # container only; the attached verify batch keeps an older step's.
            # WRITER_IN_TAIL's DP-shared program choice reads this one.
            verify.is_tpu_sampled_in_batch = getattr(
                batch, "is_tpu_sampled_in_batch", True
            )
        if verify is not None:
            with overridden_fields(verify, **sync):
                verify_result = self._forward_decode(
                    verify, grammar_barrier=grammar_barrier
                )
        else:
            verify_result = None
            # MIXED needs a verifying rank, so the verify bucket is never empty.
            self._forward_idle_decode(idle_like(batch, **sync))

        if prompt is not None:
            if prompt.has_grammar and grammar_barrier is not None:
                grammar_barrier()
            result = self.extend(prompt, pp_proxy_tensors=None)
        else:
            self.extend(
                batch if batch.forward_mode.is_idle() else idle_like(batch),
                pp_proxy_tensors=None,
            )
            result = None

        if verify_result is None:
            return result if result is not None else self._idle_result()
        if result is None:
            # Verify-only rank: the batch is the running decode batch itself.
            return verify_result
        if on_publish_verify is not None:
            on_publish_verify(verify_result.new_seq_lens)
        result.mixed_verify_result = verify_result
        return result

    def _forward_decode(
        self, batch: ScheduleBatch, *, grammar_barrier: Callable[[], None] | None = None
    ) -> GenerationBatchResult:
        # Under relay pad the resolve leaves batch.seq_lens unset (relay_pad.py).
        bs = batch.batch_size() if self._relay_pad else batch.seq_lens.shape[0]
        padded_bs = self._decode_bucket(batch, bs)
        verify_input = TpuSpecVerifyInput.from_batch(
            batch,
            self.num_verify_rows,
            padded_bs,
            pack_window=self._verify_input_pack,
            window_dtype=self._spec_int_dtype,
        )
        bucket = self._bucket_state(batch, padded_bs, verify_input)
        prev_dp_sampled = getattr(self, "_dp_step_sampled", False)
        self._dp_step_sampled = (
            bool(getattr(batch, "is_tpu_sampled_in_batch", True))
            if getattr(self, "_dp_attention", False)
            else False
        )
        try:
            committed, logits_output, accept = self.step(
                batch, bucket, verify_input, grammar_barrier=grammar_barrier
            )
        finally:
            self._dp_step_sampled = prev_dp_sampled
        next_state = committed.state
        # The scheduler stores this key as the next spec_info.future_indices.
        self._bucket = bucket._replace(key=batch.req_pool_indices, state=next_state)
        # Hidden rows stay on device; the overlap result copy would ship them to CPU.
        logits_output.hidden_states = None
        result = self._pack_decode_result(
            bs=bs, next_state=next_state, logits_output=logits_output, accept=accept
        )
        next_draft_input = result.next_draft_input
        assert isinstance(next_draft_input, HostPaddedDraftInput)
        next_draft_input.kv_fence_tail = committed.kv_fence_tail
        if self._packed_result_d2h:
            # The tail is the packed result: the result-copy worker copies it
            # alone and splits the scheduler's host fields from it.
            result._tpu_packed_result = PackedResult(
                tensor=committed.kv_fence_tail,
                width=self.num_verify_rows,
                live_bs=bs,
            )
        if self._relay_pad:
            # Live rows of the bucket tensors commit's relay step scattered.
            relay_pad.served_map().mark_written(
                live_seq_lens=result.new_seq_lens,
                live_bonus=next_draft_input.bonus_tokens,
            )
        return result

    def _relay_rows(
        self, batch: ScheduleBatch, padded_bs: int, verify_input: TpuSpecVerifyInput
    ) -> torch.Tensor:
        """The [padded_bs] scatter rows of this batch's relay, uploaded once per
        bucket composition (keyed like self._bucket)."""
        cached = self._relay_write_index
        if (
            cached is not None
            and cached[0] is batch.req_pool_indices
            and cached[1].shape[0] == padded_bs
        ):
            return cached[1]
        live = verify_input.req_pool_indices_cpu[: batch.batch_size()]
        index = relay_pad.served_map().write_index(live, padded_bs)
        self._relay_write_index = (batch.req_pool_indices, index)
        return index

    def _relayed_bucket_rows(
        self, batch: ScheduleBatch, padded_bs: int, verify_input: TpuSpecVerifyInput
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(bonus_tokens, seq_lens, live_mask) of the batch at padded_bs, gathered
        from the relay with padded rows reading its zero row: pad_state_rows'
        values, and _bucket_state's live mask, in one compiled op."""
        relay = relay_pad.served_map()
        live = verify_input.req_pool_indices_cpu[: batch.batch_size()]
        seq_lens, bonus_tokens, live_mask = relay.gather_bucket(
            relay.read_index(live, padded_bs), verify_input.req_pool_indices
        )
        return bonus_tokens, seq_lens, live_mask

    def _decode_buckets_for(self, bs: int) -> list[int]:
        """Decode buckets a rank with bs live requests can run (_decode_bucket)."""
        local = self._pad_bs(bs)
        if not self._dp_attention:
            return [local]
        smallest = max(local, self._pad_bs(ceil_align(bs, self._attn_tp_size)))
        return [b for b in self._b_bucketer().buckets if b >= smallest]

    def _decode_bucket(self, batch: ScheduleBatch, bs: int) -> int:
        """The decode batch bucket; DP-attention ranks agree on one from the synced sizes.

        Matches the draft's DP peer rows (requests aligned to attention TP, topk
        1), so the policies' DP padding of draft, verify and draft extend is a no-op.
        """
        if not self._dp_attention:
            return self._pad_bs(bs)
        max_bs = max(batch.global_num_tokens)
        assert max_bs >= bs, (batch.global_num_tokens, bs)
        return self._pad_bs(ceil_align(max_bs, self._attn_tp_size))

    def _bucket_state(
        self,
        batch: ScheduleBatch,
        padded_bs: int,
        verify_input: TpuSpecVerifyInput,
    ) -> BucketState:
        """The previous step's padded state, re-padded after filter/merge/extend or a new bucket."""
        bucket = self._bucket
        # filter_batch/merge_batch rebind future_indices; identity pins the
        # composition. Under DP attention the shared bucket can move by itself.
        if (
            bucket is not None
            and verify_input.future_indices is bucket.key
            and bucket.state.seq_lens.shape[0] == padded_bs
        ):
            return bucket
        req_pool_indices = verify_input.req_pool_indices
        assert req_pool_indices.dtype == batch.req_pool_indices.dtype
        sampling_info = batch.sampling_info
        assert is_host_padded(sampling_info)
        sampled = not sampling_info.is_all_greedy
        greedy_top1_eligible = (
            (False if sampled else can_use_greedy_top1(batch, sampling_info))
            if getattr(self, "_top1_production", True)
            else True
        )
        # Host rows padded to the local bucket; DP attention may run a larger one.
        params = sampling_info.host_params_at(padded_bs) if sampled else {}
        if self._relay_pad:
            bonus_tokens, seq_lens, live_mask = self._relayed_bucket_rows(
                batch, padded_bs, verify_input
            )
            draft_carry = None
        else:
            state = self.get_spec_state(batch)
            bonus_tokens, seq_lens, draft_carry = pad_state_rows(
                state.bonus_tokens, state.seq_lens, state.draft_carry, padded_bs
            )
            # The plan pads with the reserved pool row 0, which no live request holds.
            live_mask = req_pool_indices != 0
            # Its own program, the bare mask over the uploaded rows that
            # _warmup_logical_bs_ops warms per bucket; left queued it would join
            # whatever the next flush takes.
            submit_pending((live_mask,))
        return BucketState(
            key=batch.req_pool_indices,
            state=SpecState(
                bonus_tokens=bonus_tokens,
                seq_lens=seq_lens,
                req_pool_indices=req_pool_indices,
                draft_carry=draft_carry,
            ),
            live_mask=live_mask,
            temperatures=(
                params["temperatures"].view(-1).to(self.device, non_blocking=True)
                if sampled
                else None
            ),
            top_ks=(
                params["top_ks"].to(self.device, non_blocking=True) if sampled else None
            ),
            top_ps=(
                params["top_ps"].to(self.device, non_blocking=True) if sampled else None
            ),
            min_ps=(
                params["min_ps"].to(self.device, non_blocking=True) if sampled else None
            ),
            **(
                host_input_memo.sampled_row_filters(sampling_info, _sampled_row_filters)
                if sampled
                else {}
            ),
            greedy_top1_eligible=greedy_top1_eligible,
        )

    def _forward_idle_decode(self, batch: ScheduleBatch) -> None:
        """Run a decode step's forwards on all-padding rows of a DP rank with no requests.

        Every DP rank must issue the same collectives in order, those over its
        own TP group included; the active code at the shared bucket does.
        """
        padded_bs = self._decode_bucket(batch, 0)
        inputs = self._idle_step_inputs(padded_bs)
        state = SpecState(
            bonus_tokens=inputs.bonus_tokens,
            seq_lens=inputs.seq_lens,
            req_pool_indices=inputs.verify_input.req_pool_indices,
            draft_carry=self.make_dummy_carry(padded_bs),
        )
        # The forwards' preparation writes these; the idle batch must stay idle.
        with overridden_fields(
            batch,
            forward_mode=ForwardMode.DECODE,
            spec_info=batch.spec_info,
            input_ids=batch.input_ids,
            out_cache_loc=batch.out_cache_loc,
        ):
            self._forward_idle_step(batch=batch, state=state, inputs=inputs)

    def _idle_step_inputs(self, padded_bs: int) -> _IdleStepInputs:
        """An idle DP rank's inputs at this bucket, built once and reused: an
        idle rank runs every step in lockstep with its peers, so rebuilding and
        uploading them (and their forward metadata) each step would be a fixed
        per-step host cost on every idle rank."""
        # The verify width is part of the rows' shape (adaptive workers change it).
        key = (padded_bs, self.num_verify_rows)
        inputs = self._idle_inputs.get(key)
        if inputs is None:
            inputs = self._build_idle_step_inputs(padded_bs)
            self._idle_inputs[key] = inputs
        return inputs

    def _build_idle_step_inputs(self, padded_bs: int) -> _IdleStepInputs:
        verify_input = TpuSpecVerifyInput.idle(
            verify_window_rows=self.verify_window_rows,
            padded_bs=padded_bs,
            device=self.device,
            pack_window=self._verify_input_pack,
            window_dtype=self._spec_int_dtype,
        )
        seq_lens = self._device_int_zeros(padded_bs)
        if self._step_start_rows and verify_input.verify_window_packed is not None:
            # The rows, the draft inputs and commit's ring rows of the idle step
            # in one program; cached with the rows, so a
            # steady idle step launches none of them.
            bonus_tokens = self._device_int_zeros(padded_bs)
            # Padded rows have req_pool_indices 0.
            live_mask = verify_input.req_pool_indices != 0
            start = self._select_step_start_rows(
                verify_input.verify_window_packed,
                seq_lens,
                bonus_tokens=bonus_tokens,
                live_mask=live_mask,
                req_pool_indices=verify_input.req_pool_indices,
            )
            return _IdleStepInputs(
                verify_input=verify_input,
                bonus_tokens=bonus_tokens,
                seq_lens=seq_lens,
                accept_lens=self._device_int_zeros(padded_bs),
                rows=start.rows,
                live_mask=live_mask,
                step_start=start,
            )
        if self._verify_input_pack and verify_input.verify_window_packed is not None:
            rows = select_verify_rows_packed(
                verify_input.verify_window_packed, seq_lens, self.num_verify_rows
            )
        else:
            rows = select_verify_rows(
                verify_input.verify_cache_candidates,
                verify_input.committed_lens,
                seq_lens,
                self.num_verify_rows,
            )
        return _IdleStepInputs(
            verify_input=verify_input,
            bonus_tokens=self._device_int_zeros(padded_bs),
            seq_lens=seq_lens,
            accept_lens=self._device_int_zeros(padded_bs),
            rows=rows,
            # Padded rows have req_pool_indices 0.
            live_mask=verify_input.req_pool_indices != 0,
        )

    def _forward_idle_step(
        self,
        *,
        batch: ScheduleBatch,
        state: SpecState,
        inputs: _IdleStepInputs,
    ) -> None:
        """The active step's forwards and syncs in order on idle rows: draft, verify, commit."""
        # No temperatures means the greedy draft.
        idle_bucket = BucketState(
            key=state.req_pool_indices,
            state=state,
            live_mask=inputs.live_mask,
            temperatures=None,
            top_ks=None,
        )
        # Idle rows hold seq_lens 0: no read, and the active ranks' collectives
        # wait on this rank's forwards.
        self._step_host_rows = self._new_step_host_rows(
            seq_lens=state.seq_lens,
            verify_input=inputs.verify_input,
            seq_lens_cpu=torch.zeros(state.seq_lens.shape, dtype=torch.int64),
        )
        self._step_start = inputs.step_start
        try:
            with idle_step(), host_input_memo.step_scope(inputs.verify_input):
                self._forward_idle_draft_verify(
                    batch=batch, state=state, inputs=inputs, idle_bucket=idle_bucket
                )
        finally:
            self._step_host_rows = None
            self._step_start = None

    def _new_step_host_rows(
        self,
        *,
        seq_lens: torch.Tensor,
        verify_input: TpuSpecVerifyInput,
        seq_lens_cpu: torch.Tensor | None = None,
    ) -> StepHostRows | None:
        """The step's host rows, or None where no attention backend reads them:
        their seq_lens read would only add a host sync. With
        SGLANG_TPU_SPEC_DEVICE_ROWS the backend builds the rows on the device
        instead, so the read is skipped; host lengths (idle ranks) still give rows."""
        if not host_input_mirror.has_consumer():
            return None
        if seq_lens_cpu is None and tpu_envs.SGLANG_TPU_SPEC_DEVICE_ROWS.get():
            return None
        return StepHostRows(
            seq_lens=seq_lens,
            verify_input=verify_input,
            num_rows=self.num_verify_rows,
            seq_lens_cpu=seq_lens_cpu,
        )

    def _forward_idle_draft_verify(
        self,
        *,
        batch: ScheduleBatch,
        state: SpecState,
        inputs: _IdleStepInputs,
        idle_bucket: BucketState,
    ) -> None:
        rows, verify_input = inputs.rows, inputs.verify_input
        draft_result = self.draft(batch, idle_bucket, rows, verify_input)
        verify_tokens = draft_result.verify_tokens
        if verify_tokens is None:
            verify_tokens = build_verify_tokens(
                state.bonus_tokens, draft_result.draft_tokens
            )
        # SGLANG_TPU_DSV41_WRITER_IN_TAIL under attention DP: the idle rank runs the
        # tail+writer program its busy peers run (the target program carries their
        # collectives, so every rank launches the same one), committing nothing.
        idle_carry = self._idle_tail_writer_carry(
            idle_bucket, draft_result, rows, verify_input, batch
        )
        if idle_carry is not None:
            from sglang_tpu.models.deepseek_v41 import tail_writer

            tail_writer.set_pending(idle_carry[0])
        try:
            logits_output = self._forward_idle_verify(
                batch=batch,
                state=state,
                rows=rows,
                verify_input=verify_input,
                verify_tokens=verify_tokens,
            )
        finally:
            if idle_carry is not None:
                tail_writer.take_pending()
        if idle_carry is not None:
            self._check_tail_writer_output(
                idle_bucket, logits_output, idle_carry[0].variant
            )
        # The carry committed nothing: the idle accept and writer as without it.
        accept = finalize_accept(
            draft_result.draft_tokens,
            inputs.accept_lens,
            state.bonus_tokens,
            state.seq_lens,
            inputs.live_mask,
        )
        self.commit(batch, state, rows, verify_input, logits_output, accept)

    def _idle_tail_writer_carry(
        self, idle_bucket, draft_result, rows, verify_input, batch=None
    ):
        """SGLANG_TPU_DSV41_WRITER_IN_TAIL: an idle DP rank's writer carry (the
        DSpark block worker builds it); None here, so no other worker changes."""
        return None

    def _forward_idle_verify(
        self,
        *,
        batch: ScheduleBatch,
        state: SpecState,
        rows: VerifyRows,
        verify_input: TpuSpecVerifyInput,
        verify_tokens: torch.Tensor,
    ) -> LogitsProcessorOutput:
        """verify()'s collectives on idle rows: the target forward (accept broadcasts nothing)."""
        # The head's collectives pair across ranks: an idle rank asks for the logits
        # form the verifying ranks do. Under DP attention, top-1 verify is only used
        # when the synced batch confirms every DP rank is greedy (defaulting to
        # FULL_VOCAB when unsynced or when any rank samples).
        assert self._verify_top_k_width in (None, 1), self._verify_top_k_width
        top1 = self._verify_top_k_width == 1 and (
            not getattr(batch, "is_tpu_sampled_in_batch", True)
            if getattr(self, "_top1_production", True)
            else True
        )
        return self._forward_target_verify(
            batch=batch,
            bucket_state=state,
            verify_tokens=verify_tokens,
            rows=rows,
            verify_input=verify_input,
            spec_info=self.make_verify_input(
                batch=batch, verify_tokens=verify_tokens, rows=rows
            ),
            logits_output_mode=(
                LogitsOutputMode.DISTRIBUTED_TOP_K
                if top1
                else LogitsOutputMode.FULL_VOCAB
            ),
            host_rows=(
                None
                if self._step_host_rows is None
                else self._step_host_rows.verify_rows()
            ),
        )

    def _warmup_greedy_top1_accept(self) -> None:
        """Warm accept_greedy_top_k_step at width 1 for real greedy top-1 verifies.

        precompile_spec_v2_ops warms accept_greedy_top_k_step at TARGET_CANDIDATES;
        when _verify_top_k_width == 1, real greedy verify steps (and rank-check
        steps that bypass ACCEPT_IN_WRITER) pass [pbs * width, 1] int32 top-1 ids.
        """
        if self._verify_top_k_width != 1:
            return
        int_dtype = spec_int_dtype()
        with torch.no_grad():
            for width, padded_bs in itertools.product(
                self.verify_widths(), self._b_bucketer().buckets
            ):
                warmup_compiled_op(
                    accept_greedy_top_k_step,
                    torch.zeros(
                        (padded_bs * width, 1), dtype=torch.int32, device=self.device
                    ),
                    torch.zeros(
                        (padded_bs, width - 1), dtype=int_dtype, device=self.device
                    ),
                    torch.full(
                        (padded_bs,), width - 1, dtype=torch.int32, device=self.device
                    ),
                    self._device_int_zeros(padded_bs),
                    torch.ones((padded_bs,), dtype=torch.bool, device=self.device),
                )

    def _warmup_target_only_accept(self) -> None:
        """Target-only acceptance, target filter included, per batch bucket."""
        vocab_size = self.target_worker.model_runner.model_config.vocab_size
        with torch.no_grad():
            for width, padded_bs in itertools.product(
                self.verify_widths(), self._b_bucketer().buckets
            ):
                warmup_compiled_op(
                    accept_target_only_step,
                    torch.zeros(
                        (padded_bs * width, vocab_size),
                        dtype=torch.float32,
                        device=self.device,
                    ),
                    torch.zeros(
                        (padded_bs, width - 1),
                        dtype=spec_int_dtype(),
                        device=self.device,
                    ),
                    torch.full(
                        (padded_bs,), width - 1, dtype=torch.int32, device=self.device
                    ),
                    *self._sampling_param_warmup_args(padded_bs),
                    self._accept_threshold_single,
                    self._accept_threshold_acc,
                    self._device_int_zeros(padded_bs),
                    torch.ones((padded_bs,), dtype=torch.bool, device=self.device),
                    self._rng_step,
                )

    def _tp_deterministic_target(self) -> bool:
        """SGLANG_TPU_SPEC_TARGET_TP_DETERMINISTIC under the DSV4.1 TP8 layout
        (one TP group of eight, no DP attention). Every rank of the group holds the
        same logits (the vocab-parallel head returns them to all), draws the
        prompt's first token from the same hash uniforms and skips the SPEC_TARGET
        broadcast."""
        from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled
        from sglang_tpu.envs import envs as tpu_envs

        on = bool(
            tpu_envs.SGLANG_TPU_SPEC_TARGET_TP_DETERMINISTIC.get()
            and self._tp_group.world_size > 1
            and dsv41_tp8_layout_enabled()
        )
        if on and not tpu_envs.SGLANG_TPU_ENABLE_BSEARCH_SAMPLING.get():
            raise ValueError(
                "SGLANG_TPU_SPEC_TARGET_TP_DETERMINISTIC needs "
                "SGLANG_TPU_ENABLE_BSEARCH_SAMPLING=1: the sort-based fallback draws "
                "with the device RNG"
            )
        return on

    def target_draws(self):
        """Around the extend target sampling: with group-deterministic
        targets, the sampler draws hash uniforms keyed by this worker's extend counter
        and its DP group (both identical on every rank of the TP group); otherwise a
        no-op context."""
        if not getattr(self, "_tp_target_draws", False):
            return contextlib.nullcontext()
        return self._tp_target_draws_ctx()

    @contextlib.contextmanager
    def _tp_target_draws_ctx(self):
        from sglang.srt.runtime_context import get_parallel
        from sglang_tpu.sampler import tp_deterministic_draws

        step = self._extend_draws
        self._extend_draws += 1
        # Only tokens drawn here fold into the rank-check digest (warmup's fold is
        # rolled back: _warm_tp_extend_draw).
        self._fold_next_extend = True
        # Streams 0-2 are the spec ops' (draft / accept / bonus); 3 + 8 * dp_rank
        # keeps every DP group's draws distinct (the TP8 layout's one group is 3).
        with tp_deterministic_draws(step, 3 + 8 * int(get_parallel().attn_dp_rank)):
            yield

    @staticmethod
    def _fold_extend_digest(
        digest: torch.Tensor, next_token_ids: torch.Tensor
    ) -> torch.Tensor:
        """``digest`` with the tokens folded in. Hash each (token, position):
        order-sensitive and collision-resistant, reduced mod 2^31 - 1 into the
        rolling digest. Eager: warmed per extend row count (_warmup_extend_sampling)."""
        from sglang_tpu.sampler import _fmix32

        pos = torch.arange(
            next_token_ids.numel(), dtype=torch.int32, device=next_token_ids.device
        )
        h = _fmix32(next_token_ids.to(torch.int32) * 1663821227 + pos * -1640531535)
        return (digest * 1000003 + (h.to(torch.int64) & 0xFFFFFFFF).sum()) % 2147483647

    def sync_target_tokens(self, next_token_ids: torch.Tensor) -> torch.Tensor:
        """extend()'s sync of the target's sampled tokens."""
        if getattr(self, "_tp_target_draws", False):
            # Every rank of the TP group drew the same tokens (target_draws); no
            # rank broadcasts, so every rank skips the collective alike. The tokens fold
            # into a rolling digest the rank check compares, so a divergent first
            # token stays visible after its request finishes.
            digest = getattr(self, "_extend_digest", None)
            self._fold_tp_extend_digest(next_token_ids)
            # End the program here, where _warm_tp_extend_draw ends warmup's: the
            # draw's tail (and the fold, with the rank check on) as one launch.
            # Without it the next flush takes them together with whatever serving
            # queues next (serving compiles at buckets 1/2/4).
            self._submit_tp_extend(next_token_ids, digest)
            return next_token_ids
        if not self._dp_attention:
            return self._tp_sync.sync(SpecTpSyncSite.SPEC_TARGET, next_token_ids)
        return self._sync_target_tokens_at_cap(next_token_ids)[
            : next_token_ids.shape[0]
        ]

    def _fold_tp_extend_digest(self, next_token_ids: torch.Tensor) -> bool:
        """Group-deterministic targets: consume the fold flag target_draws armed and,
        with the rank check on, fold the sampled tokens (at the batch bucket, as
        sampled) into the rolling extend digest. An idle rank's empty host rows
        (both members idle alike) fold nothing. Returns whether it folded."""
        fold, self._fold_next_extend = self._fold_next_extend, False
        if (
            fold
            and self._rank_check_interval > 0
            and next_token_ids.numel()
            and next_token_ids.device == self._extend_digest.device
        ):
            self._extend_digest = self._fold_extend_digest(
                self._extend_digest, next_token_ids
            )
            return True
        return False

    def _sync_target_tokens_at_cap(self, next_token_ids: torch.Tensor) -> torch.Tensor:
        """The synced tokens before sync_target_tokens trims them: the extend cap
        rows under DP attention or group-deterministic targets, else the sampled
        rows."""
        if getattr(self, "_tp_target_draws", False):
            # Every rank of the TP group drew these tokens (target_draws; the TP8
            # layout): no broadcast;
            # they fold into the rank-check digest as in sync_target_tokens, and
            # return padded to the extend cap (the relay pad's rows; an idle rank's
            # empty host rows become host zeros [cap]).
            self._fold_tp_extend_digest(next_token_ids)
            cap = self._compile_policy()._extend_compile_cap()
            return torch.nn.functional.pad(
                next_token_ids, (0, cap - next_token_ids.shape[0])
            )
        if not self._dp_attention:
            return self._tp_sync.sync(SpecTpSyncSite.SPEC_TARGET, next_token_ids)
        # Every DP rank must issue the collective at one shape; an idle rank has no rows.
        cap = self._compile_policy()._extend_compile_cap()
        rows = next_token_ids.shape[0]
        padded = torch.nn.functional.pad(next_token_ids, (0, cap - rows))
        return self._tp_sync.sync(SpecTpSyncSite.SPEC_TARGET, padded)

    def _submit_tp_extend(
        self, tokens: torch.Tensor, digest_before: torch.Tensor | None
    ) -> list[torch.Tensor]:
        """Group-deterministic targets: end the extend's draw program where
        _warm_tp_extend_draw ends warmup's, at ``tokens`` (the relay pad's cap
        tokens in the carried dtype) and, when the sync folded them (the digest is
        no longer ``digest_before``), the rolling digest: one launch, so the next
        flush (the relay scatter's compiled-op inputs, or a host upload) never
        takes them with whatever serving queues in between. Returns the
        launched tensors."""
        outputs = [tokens]
        digest = getattr(self, "_extend_digest", None)
        if digest is not digest_before:
            outputs.append(digest)
        submit_pending(outputs)
        return outputs

    def _device_zeros(self, rows: int) -> torch.Tensor:
        """[rows] int64 zeros by a warmed H2D copy; a device fill compiles per shape."""
        return torch.zeros((rows,), dtype=torch.int64).to(
            self.device, non_blocking=True
        )

    def _device_int_zeros(self, rows: int) -> torch.Tensor:
        """_device_zeros in the carried state's dtype (spec_int_dtype): seq lens,
        bonus tokens, relay indices."""
        return torch.zeros((rows,), dtype=spec_int_dtype()).to(
            self.device, non_blocking=True
        )

    def _pad_bs(self, bs: int) -> int:
        return self._b_bucketer().next_bucket(bs)

    def _relay_extend_tokens(self, next_token_ids: torch.Tensor) -> torch.Tensor:
        """Relay pad's extend tokens (block extend): the synced cap rows in the
        carried dtype."""
        return self._sync_target_tokens_at_cap(next_token_ids).to(spec_int_dtype())

    def _warm_tp_extend_draw(
        self,
        materialize: Callable[[torch.Tensor], None],
        sample: Callable[[], torch.Tensor],
        sync: Callable[[torch.Tensor], torch.Tensor],
    ) -> None:
        """Serving's TP-deterministic extend at one warmup shape: ``sample`` inside
        target_draws() (the hashed race on this DP group's stream), then ``sync`` of
        its tokens, which folds them into the rank-check digest (target_draws arms
        the fold). The synced tokens and, when it folded, the digest launch as ONE
        program (submit_pending through the last of them, as serving's next flush
        takes every op issued before it), then are copied out: the draw's tail,
        the fold and the sync's pad / cast compile here together rather than at
        the first prompt. Then restores the extend counter, the digest and the fold
        flag: warmup's draws never reach the rank check."""
        saved = (self._extend_draws, self._extend_digest, self._fold_next_extend)
        try:
            with self.target_draws():
                tokens = sample()
            for output in self._submit_tp_extend(sync(tokens), saved[1]):
                materialize(output)
        finally:
            self._extend_draws, self._extend_digest, self._fold_next_extend = saved

    def _warmup_extend_sampling(self) -> None:
        """Extend samples at the batch bucket off the extend cap rows; warm every variant."""
        runner = self.target_worker.model_runner
        cap = self._compile_policy()._extend_compile_cap()
        if self._pad_bs(cap) != cap:
            raise ValueError(
                f"TpuSpecWorker needs the extend compile cap {cap} to be a batch "
                f"bucket; extend would sample {self._pad_bs(cap)} rows off {cap}."
            )
        extend_sizes = range(1, cap + 1)
        vocab_size = runner.model_config.vocab_size
        # A multimodal wrapper's eager outer logits processor emits live rows,
        # which TpuSampler pads to the batch bucket (whatever the input modality).
        eager_logits = not self._compile_policy()._compiles_logits_processor()
        # First, so the eager warmup below runs the draw boundaries serving runs.
        warmup_sample_draw_rows(
            device=self.device,
            row_buckets={self._pad_bs(bs) for bs in extend_sizes} | {cap},
            vocab_size=vocab_size,
        )
        with torch.no_grad(), eager_warmup() as materialize:
            for pbs in sorted({self._pad_bs(bs) for bs in extend_sizes}):
                for variant in _SAMPLING_WARMUP_VARIANTS:
                    # A target that keeps extend outputs padded samples all cap rows,
                    # materializing the pbs-row params to them.
                    variants = {(pbs, False), (cap, True)}
                    if pbs == 1:
                        # Unpadded [1, 1] params broadcast over the cap rows as-is.
                        variants.add((cap, False))
                    for rows, params_on_cpu in variants:
                        logits_output = LogitsProcessorOutput(
                            next_token_logits=self._warmup_extend_logits(
                                cap, rows, vocab_size
                            )
                        )
                        info = self._warmup_sampling_info(
                            pbs, vocab_size, params_on_cpu=params_on_cpu, **variant
                        )
                        # The softmax cut serving's sample hook makes, when it would.
                        with warmup_sample_cut(runner.sampler, info, logits_output):
                            # Positions as serving passes them: a cut sample takes the
                            # host mirror (_sample_extend_with_cuts; an unseeded draw
                            # reads none). An unread device fill would join the cut
                            # softmax as an extra output, a program serving never runs.
                            positions = torch.zeros((rows,), dtype=torch.int64)
                            if not getattr(runner.sampler, "cut_this_sample", False):
                                positions = torch.zeros(
                                    (rows,), dtype=torch.int64, device=self.device
                                )
                            next_token_ids = runner.sampler(
                                logits_output, info, False, None, None, positions
                            )
                            # Dead at the sampler's return, as serving's argument:
                            # a live fill would join the draw's tail program.
                            del positions
                        tp_draws = getattr(self, "_tp_target_draws", False)
                        if self._relay_pad:
                            # Relay pad's extend takes the cap tokens in the carried
                            # dtype (block extend): serving's producer program,
                            # launched whole.
                            materialize(self._relay_extend_tokens(next_token_ids))
                            if not tp_draws:
                                continue
                        else:
                            # extend() broadcasts these tokens; the collective
                            # compiles per shape.
                            materialize(self.sync_target_tokens(next_token_ids))
                        if tp_draws and self._rank_check_interval > 0:
                            # Serving folds the drawn tokens into the rank-check digest
                            # (sync_target_tokens skips it in warmup): its eager ops here.
                            materialize(
                                self._fold_extend_digest(
                                    self._extend_digest, next_token_ids
                                )
                            )
                        # Serving draws these rows from hash uniforms (target_draws)
                        # and folds them into the rank-check digest (relay pad: on
                        # the way to the cap tokens in the carried dtype): compile
                        # them here, not at the first prompt. Positions both ways
                        # serving passes them: device (seq_lens - 1) and host (the
                        # sample hook's host positions for a TP-deterministic draw that reads
                        # none). A device fill fuses into an eager draw (greedy's
                        # argmax), so the host form compiles a program of its own
                        # (seen at the first extends at bs 2 / 3).
                        for positions in (
                            (
                                torch.zeros(
                                    (rows,), dtype=torch.int64, device=self.device
                                ),
                                torch.zeros((rows,), dtype=torch.int64),
                            )
                            if tp_draws
                            else ()
                        ):
                            self._warm_tp_extend_draw(
                                materialize,
                                functools.partial(
                                    runner.sampler,
                                    LogitsProcessorOutput(
                                        next_token_logits=self._warmup_extend_logits(
                                            cap, rows, vocab_size
                                        )
                                    ),
                                    self._warmup_sampling_info(
                                        pbs,
                                        vocab_size,
                                        params_on_cpu=params_on_cpu,
                                        **variant,
                                    ),
                                    False,
                                    None,
                                    None,
                                    positions,
                                ),
                                (
                                    self._relay_extend_tokens
                                    if self._relay_pad
                                    else self.sync_target_tokens
                                ),
                            )
            if self._dp_attention:
                # A DP rank without prompts syncs no rows.
                materialize(
                    self.sync_target_tokens(
                        torch.zeros((0,), dtype=torch.int64, device=self.device)
                    )
                )
            cap_tokens = None
            if self._relay_pad:
                # Relay pad's extend trims the launched cap tokens (carried dtype)
                # to the sampled, then the live rows, and the scheduler copies
                # them out: a slice of a materialized buffer, not of a pending
                # fill (e.g. s32 cap -> bs 2, or s32[4] -> s32[3] / s32[2]).
                cap_tokens = torch.zeros(
                    (cap,), dtype=self._spec_int_dtype, device=self.device
                )
                submit_pending((cap_tokens,))
            for bs in extend_sizes:
                # The shim pads the device-resident extend bs fields (seq_lens,
                # req_pool_indices int64; orig_seq_lens int32) to the cap.
                for dtype in (torch.int64, torch.int32):
                    materialize(
                        torch.nn.functional.pad(
                            torch.zeros((bs,), dtype=dtype).to(self.device),
                            (0, cap - bs),
                        )
                    )
                # ModelRunner.sample positions, then the block-draft extend trim; a
                # target that keeps extend outputs padded samples at the cap rows.
                materialize(torch.zeros((bs,), dtype=torch.int64).to(self.device) - 1)
                for rows in {self._pad_bs(bs), cap}:
                    materialize(
                        torch.zeros((rows,), dtype=torch.int64, device=self.device)[:bs]
                    )
                if cap_tokens is not None:
                    for rows in {self._pad_bs(bs), cap}:
                        materialize(cap_tokens[:rows][:bs])
                if eager_logits and self._pad_bs(bs) != bs:
                    materialize(
                        torch.nn.functional.pad(
                            torch.zeros((bs, vocab_size), dtype=torch.float32).to(
                                self.device
                            ),
                            (0, 0, 0, self._pad_bs(bs) - bs),
                        )
                    )

    def _warmup_extend_logits(
        self, cap: int, rows: int, vocab_size: int
    ) -> torch.Tensor:
        """Fresh logits materialized like the compiled cap output, trimmed to rows."""
        # Held by the caller alone, as in serving: the sampler then donates the
        # buffer to its in-place ops, and donation changes the compiled program.
        logits = torch.zeros((cap, vocab_size), dtype=torch.float32).to(self.device)
        return logits if rows == cap else logits[:rows]

    def _sampling_param_warmup_args(
        self, padded_bs: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """[pbs] temperatures, top_ks, top_ps, min_ps typed as _bucket_state uploads them.

        Distinct tensors: serving uploads each param separately, and Dynamo
        guards on aliased inputs.
        """
        temperatures, top_ps, min_ps = (
            torch.ones((padded_bs,), dtype=torch.float32, device=self.device)
            for _ in range(3)
        )
        top_ks = torch.ones((padded_bs,), dtype=torch.int32, device=self.device)
        return temperatures, top_ks, top_ps, min_ps

    def _warmup_sampled_accept(
        self, padded_bs: int, draft_tokens: torch.Tensor, draft_logits: torch.Tensor
    ) -> None:
        """verify's sampled acceptance at padded_bs, with and without target filters."""
        width = draft_tokens.shape[1] + 1
        target_logits = torch.zeros(
            (padded_bs * width, draft_logits.shape[-1]),
            dtype=torch.float32,
            device=self.device,
        )
        temperatures, top_ks, top_ps, min_ps = self._sampling_param_warmup_args(
            padded_bs
        )
        args = (
            target_logits,
            draft_tokens,
            torch.full((padded_bs,), width - 1, dtype=torch.int32, device=self.device),
            draft_logits.float(),
            temperatures,
            top_ks,
        )
        tail = (
            self._device_int_zeros(padded_bs),
            torch.ones((padded_bs,), dtype=torch.bool, device=self.device),
            self._rng_step,
        )
        warmup_compiled_op(accept_sampled_step, *args, *tail)
        warmup_compiled_op(accept_sampled_filtered_step, *args, top_ps, min_ps, *tail)

    def _warmup_candidates_accept(
        self,
        padded_bs: int,
        draft_tokens: torch.Tensor,
        draft_candidates: tuple[torch.Tensor, torch.Tensor],
    ) -> None:
        """verify's candidates acceptance at padded_bs, for drafts sending a q on candidates."""
        vocab_size = self.target_worker.model_runner.model_config.vocab_size
        temperatures, top_ks, _, _ = self._sampling_param_warmup_args(padded_bs)
        if self._verify_top_k_width == TARGET_CANDIDATES or (
            self._verify_top_k_width is not None
            and not getattr(self, "_top1_production", True)
        ):
            rows = padded_bs * self.num_verify_rows
            warmup_compiled_op(
                accept_top_k_candidates_step,
                torch.zeros(
                    (rows, TARGET_CANDIDATES), dtype=torch.float32, device=self.device
                ),
                torch.zeros(
                    (rows, TARGET_CANDIDATES), dtype=torch.int32, device=self.device
                ),
                draft_tokens,
                self._all_drafts[padded_bs],
                *draft_candidates,
                temperatures,
                top_ks,
                self._device_int_zeros(padded_bs),
                torch.ones((padded_bs,), dtype=torch.bool, device=self.device),
                self._rng_step,
                self._block_verification,
            )
        warmup_compiled_op(
            accept_candidates_step,
            torch.zeros(
                (padded_bs * self.num_verify_rows, vocab_size),
                dtype=torch.float32,
                device=self.device,
            ),
            draft_tokens,
            self._all_drafts[padded_bs],
            *draft_candidates,
            temperatures,
            top_ks,
            self._device_int_zeros(padded_bs),
            torch.ones((padded_bs,), dtype=torch.bool, device=self.device),
            self._rng_step,
            self._block_verification,
        )

    def _warmup_relay_and_results(self) -> None:
        """FutureMap relay and result D2H run per live bs outside any compiled op."""
        runner = self.target_worker.model_runner
        max_bs = min(runner.max_running_requests, self._b_bucketer().max_val)
        cap = self._compile_policy()._extend_compile_cap()
        # A scratch map runs the production publish/stash; live buffers stay untouched.
        # The served class (SGLANG_TPU_DSV41_INT32_FUTURE_MAP: int32 buffers), so
        # its stores, casts and gathers are the served forms.
        future_map = int32_future_map.future_map_class()(
            self.device, runner.spec_algorithm, runner.req_to_token_pool
        )
        int32_map = isinstance(future_map, int32_future_map.Int32SpecFutureMap)
        with torch.no_grad():
            for bs in range(1, max_bs + 1):
                # Relay pad relays buckets instead (_warmup_relay_pad and
                # _warmup_engram_commit_ids compile those ops).
                if not self._relay_pad:
                    indices = torch.zeros((bs,), dtype=torch.int64).to(self.device)
                    # Decode relays [:bs] views of finalize_accept's outputs at each bucket
                    # the rank can run; extend relays a compact seq_lens upload.
                    relays = []
                    for width, padded_bs in itertools.product(
                        self.verify_widths(), self._decode_buckets_for(bs)
                    ):
                        accept = self._warmup_accept(padded_bs, width)
                        if self._fresh_relay_rows:
                            # _pack_decode_result's fresh rows (live_relay_rows at a
                            # padded bucket), built and relayed as serving does.
                            _, _, bonus_tokens, seq_lens = self._live_relay_rows(
                                accept,
                                SpecState(
                                    bonus_tokens=accept.bonus_tokens,
                                    seq_lens=accept.next_seq_lens,
                                    req_pool_indices=indices,
                                ),
                                bs,
                            )
                            relays.append(
                                (
                                    bonus_tokens,
                                    seq_lens,
                                    map_carry(
                                        self.make_dummy_carry(padded_bs),
                                        lambda t: t[:bs],
                                    ),
                                )
                            )
                            continue
                        relays.append(
                            (
                                accept.bonus_tokens[:bs],
                                accept.next_seq_lens[:bs],
                                map_carry(
                                    self.make_dummy_carry(padded_bs), lambda t: t[:bs]
                                ),
                            )
                        )
                    compact_rows = torch.zeros((bs,), dtype=torch.int64).to(self.device)
                    # Extend stashes a [:bs] view of its synced tokens: the cap rows
                    # under DP attention (_sync_target_tokens_at_cap). With the
                    # int32 map the store casts that view, so also warm the sampled
                    # bucket's rows (the TP8 layout syncs those) and int32 tokens.
                    token_rows = {cap}
                    if int32_map:
                        token_rows.add(self._pad_bs(bs))
                    extend_tokens = [compact_rows]
                    for dtype in dict.fromkeys((torch.int64, self._spec_int_dtype)):
                        for rows in sorted(token_rows):
                            extend_tokens.append(
                                torch.zeros((rows,), dtype=dtype, device=self.device)[
                                    :bs
                                ]
                            )
                    for bonus_tokens in extend_tokens:
                        relays.append(
                            (bonus_tokens, compact_rows, self.make_dummy_carry(bs))
                        )
                    # Extend publishes batch.seq_lens, a [:bs] view of the seq_lens the
                    # batch padding sized to a batch bucket: the store reads that view.
                    for padded_bs in sorted(
                        {self._pad_bs(bs), *self._decode_buckets_for(bs)}
                    ):
                        seq_lens = torch.zeros(
                            (padded_bs,), dtype=torch.int64, device=self.device
                        )[:bs]
                        relays.append(
                            (compact_rows, seq_lens, self.make_dummy_carry(bs))
                        )
                    for bonus_tokens, seq_lens, carry in relays:
                        future_map.publish(indices, seq_lens)
                        future_map.stash(
                            indices,
                            RelayPayload.from_draft_input(
                                self.state_to_spec_info(
                                    SpecState(
                                        bonus_tokens=bonus_tokens,
                                        seq_lens=seq_lens,
                                        req_pool_indices=indices,
                                        draft_carry=carry,
                                    )
                                )
                            ),
                        )
                        # The TPU EAGLE3 direct handoff defers the store to the next
                        # resolve, which flushes it for host-padded inputs.
                        flush_direct_handoff_tpu(future_map)
                    # resolve_seq_lens_cpu / _resolve_spec_extras gathers.
                    future_map.new_seq_lens_buf[indices].cpu()
                    future_map.output_tokens_buf[indices].cpu()
                    if future_map.need_topk:
                        for tensor in gather_spec_extras_func(
                            indices,
                            future_map.topk_p_buf,
                            future_map.topk_index_buf,
                            future_map.output_tokens_buf,
                            (
                                future_map.hidden_states_buf
                                if future_map.need_hidden_states
                                else None
                            ),
                        ):
                            if tensor is not None:
                                tensor.cpu()
                for width, padded_bs in itertools.product(
                    self.verify_widths(), self._decode_buckets_for(bs)
                ):
                    if padded_bs != bs and not self._fresh_relay_rows:
                        # _pack_decode_result's rows (live_relay_rows instead ran
                        # in the relay loop above, on finalize_accept's outputs).
                        _warm_op(
                            live_result_rows,
                            torch.zeros(
                                (padded_bs, width),
                                dtype=spec_int_dtype(),
                                device=self.device,
                            ),
                            torch.zeros(
                                (padded_bs,), dtype=torch.int32, device=self.device
                            ),
                            bs,
                        )
            if self._dp_attention:
                for width, padded_bs in itertools.product(
                    self.verify_widths(), self._b_bucketer().buckets
                ):
                    # _forward_idle_step's all-padding drafts.
                    torch.zeros(
                        (padded_bs, width - 1),
                        dtype=spec_int_dtype(),
                        device=self.device,
                    ).cpu()

    def _relay_warmup_map(self) -> relay_pad.PaddedSpecFutureMap:
        """A scratch padded map shaped like the served one; warmups write it only."""
        runner = self.target_worker.model_runner
        return relay_pad.PaddedSpecFutureMap(
            self.device,
            runner.spec_algorithm,
            runner.req_to_token_pool,
            scratch=relay_pad.scratch_rows(),
            serve=False,
        )

    def _warmup_relay_pad(self) -> None:
        """SGLANG_TPU_DSV41_RELAY_PAD's bucket-miss gather at every batch bucket and
        extend scatter at the extend cap (the decode step's is
        _warmup_engram_commit_ids'), compiled with serving's shapes and dtypes."""
        relay = self._relay_warmup_map()
        bufs = (relay.new_seq_lens_buf, relay.output_tokens_buf)
        cap = self._compile_policy()._extend_compile_cap()
        with torch.no_grad():
            for pbs in self._b_bucketer().buckets:
                # The read index in the relay's dtype (spec_int_dtype); int64
                # pool rows.
                _warm_op(
                    relay_pad.gather_bucket_rows,
                    *bufs,
                    torch.zeros((pbs,), dtype=relay.int_dtype).to(
                        self.device, non_blocking=True
                    ),
                    self._device_zeros(pbs),
                )
            # The write index, the extend's host seq lens and the synced tokens
            # cast at the cap (block extend), all in the relay's dtype.
            _warm_op(
                relay_pad.scatter_bucket_rows,
                *bufs,
                *(
                    torch.zeros((cap,), dtype=relay.int_dtype).to(
                        self.device, non_blocking=True
                    )
                    for _ in range(3)
                ),
            )

    def _warmup_linear_attn_commit(self) -> None:
        """_commit_linear_attn_states' eager ops at every batch bucket."""
        mamba_pool = self.target_worker.model_runner.req_to_token_pool.mamba_pool
        assert isinstance(mamba_pool, TpuMambaPool), type(mamba_pool)
        # Radix tracking snapshots boundary checkpoints after each verify.
        track_grid = (
            mamba_track_grid(get_schedule().page_size)
            if get_exec().mamba.enable_mamba_extra_buffer
            and not get_memory().disable_radix_cache
            else None
        )
        with torch.no_grad():
            for pbs in self._b_bucketer().buckets:
                # int32 like the GDN metadata slots; the null slot 0 is never written.
                slots = torch.zeros((pbs,), dtype=torch.int32, device=self.device)
                accept_lens = torch.zeros((pbs,), dtype=torch.int32, device=self.device)
                slots, steps = slots.clamp(min=0), accept_lens.to(torch.int64) - 1
                warmup_compiled_op(
                    committed_read_offsets,
                    mamba_pool.checkpoint_read_offsets,
                    slots,
                    steps,
                )
                mamba_pool.select_checkpoints(slots, steps)
                if track_grid is not None:
                    mamba_pool.warmup_snapshot_checkpoints(pbs, track_grid)

    def _warmup_sampling_info(
        self,
        padded_bs: int,
        vocab_size: int,
        *,
        greedy: bool,
        top_k: bool = False,
        top_p: bool = False,
        min_p: bool = False,
        params_on_cpu: bool = False,
    ) -> SamplingBatchInfo:
        top_k_value = 1 if greedy else 2 if top_k else TOP_K_ALL
        # Pinned like HostPaddedSamplingInfo's rows: a pageable H2D is its own
        # program and would fuse into the sampler's first op.
        pin = is_pin_memory_available(self.device)
        return HostPaddedSamplingInfo(
            temperatures=torch.ones((padded_bs, 1), pin_memory=pin),
            top_ps=torch.full((padded_bs,), 0.9 if top_p else 1.0, pin_memory=pin),
            top_ks=torch.full(
                (padded_bs,), top_k_value, dtype=torch.int32, pin_memory=pin
            ),
            min_ps=torch.full((padded_bs,), 0.1 if min_p else 0.0, pin_memory=pin),
            is_all_greedy=greedy,
            is_any_greedy=greedy,
            need_top_p_sampling=top_p,
            need_top_k_sampling=top_k_value != TOP_K_ALL,
            need_min_p_sampling=min_p,
            vocab_size=vocab_size,
            device=self.device,
            host_pad_bs=self._pad_bs,
            real_batch_size=padded_bs,
            # Serving's flag survives on_device(), so the sampler pads the params to the logits rows.
            sampling_params_on_cpu=params_on_cpu,
        )

    def _compile_policy(self) -> DecoderTpuCompilePolicy:
        compile_policy = self.target_worker.model_runner.compile_policy
        if not isinstance(compile_policy, DecoderTpuCompilePolicy):
            raise TypeError(
                f"TpuSpecWorker needs a DecoderTpuCompilePolicy, got {type(compile_policy)}."
            )
        return compile_policy

    def _b_bucketer(self) -> Bucketer:
        b_bucketer = self._compile_policy().b_bucketer
        assert b_bucketer is not None
        return b_bucketer

    @staticmethod
    def _bucket_view(
        batch: ScheduleBatch,
        *,
        bucket_state: SpecState,
        verify_input: TpuSpecVerifyInput,
        host_kv_rows: int | None,
        **overrides: Any,
    ) -> contextlib.AbstractContextManager[ScheduleBatch]:
        """batch with its row fields at the bucket, restored on exit, for code that reads them.

        init_new snapshots these; feeding the bucket rows leaves the shim nothing
        to pad. Padded rows hold pool row 0 and host KV length 0, inactive in RPA;
        host_kv_rows bounds the extra KV rows written past seq_lens; None skips
        host bounds for device-built attention metadata. overrides set (and
        restore) further batch fields.
        """
        padded_bs = bucket_state.seq_lens.shape[0]
        assert verify_input.req_pool_indices_cpu.shape[0] == padded_bs
        seq_lens_cpu, seq_lens_sum = (
            (None, None)
            if host_kv_rows is None
            else verify_input.padded_kv_lens_after_rows(host_kv_rows)
        )
        multimodal_inputs = batch.multimodal_inputs
        if multimodal_inputs is not None:
            # Spec M-RoPE positions read one entry per (bucket) row.
            multimodal_inputs = multimodal_inputs + [None] * (
                padded_bs - len(multimodal_inputs)
            )
        view_fields = {
            "multimodal_inputs": multimodal_inputs,
            "seq_lens": bucket_state.seq_lens,
            "seq_lens_cpu": seq_lens_cpu,
            "seq_lens_sum": seq_lens_sum,
            # Ignored by direct compile on TPU; None keeps the shim from padding it per bs.
            "orig_seq_lens": None,
            "req_pool_indices": bucket_state.req_pool_indices,
            "req_pool_indices_cpu": verify_input.req_pool_indices_cpu,
            **overrides,
        }
        return overridden_fields(batch, **view_fields)

    def _build_verify_batch(
        self,
        *,
        batch: ScheduleBatch,
        bucket_state: SpecState,
        verify_tokens: torch.Tensor,
        rows: VerifyRows,
        verify_input: TpuSpecVerifyInput,
        spec_info: SpecInput,
    ) -> ForwardBatch:
        """TARGET_VERIFY ForwardBatch already at the [pbs, N + 1] bucket; the shim pads nothing."""
        batch.out_cache_loc = rows.flat_cache_locs
        with self._bucket_view(
            batch,
            bucket_state=bucket_state,
            verify_input=verify_input,
            host_kv_rows=self.num_verify_rows,
        ) as view:
            return self._verify_forward_batch(
                view,
                spec_info,
                live_bs=verify_input.seq_lens_cpu.shape[0],
                rows_in_trace=getattr(self, "_rows_in_trace_step", False),
                # Host rows go to the metadata as host copies per verify.
                memo=self._verify_fb_memo if self._step_host_rows is None else None,
            )

    def _verify_forward_batch(
        self,
        view: ScheduleBatch,
        spec_info: SpecInput,
        *,
        live_bs: int,
        rows_in_trace: bool,
        memo: Any,
    ) -> ForwardBatch:
        """The verify's ForwardBatch from the bucket view: built, or a
        SGLANG_TPU_DSV41_VERIFY_FB_MEMO hit (``memo``, None: off)."""
        key = None
        if memo is not None and not view.forward_mode.is_idle():
            from sglang_tpu.models.deepseek_v41 import verify_fb_memo

            key = verify_fb_memo.memo_key(
                view,
                live_bs=live_bs,
                width=self.num_verify_rows,
                rows_in_trace=rows_in_trace,
            )
        if key is not None:
            TpuSpecWorker._set_verify_view_fields(view, spec_info)
            forward_batch = memo.reuse(
                backend=self.target_worker.model_runner.attn_backend,
                view=view,
                key=key,
            )
            if forward_batch is not None:
                if rows_in_trace:
                    forward_batch.tpu_rows_in_trace = True
                return forward_batch
        forward_batch = self._prepare_verify_forward_batch(view, spec_info)
        mode = forward_batch.forward_mode
        if mode.is_target_verify() or mode.is_idle():
            from sglang_tpu.models.deepseek_v41.fused_ep_op import (
                set_live_verify_rows,
            )

            # Fused EP routes only the live requests' verify rows; an idle DP
            # rank still runs the bucket in lockstep but routes none.
            set_live_verify_rows(forward_batch, live_bs * self.num_verify_rows)
        if key is not None:
            memo.record(
                forward_batch,
                backend=self.target_worker.model_runner.attn_backend,
                key=key,
            )
        if mode.is_target_verify() and rows_in_trace:
            # STEP_START_IN_DRAFT: the verify's rows in its own program.
            forward_batch.tpu_rows_in_trace = True
        return forward_batch

    @staticmethod
    def _set_verify_view_fields(batch: ScheduleBatch, spec_info: SpecInput) -> None:
        batch.input_ids = spec_info.draft_token
        batch.spec_info = spec_info
        batch.forward_mode = (
            ForwardMode.IDLE
            if batch.forward_mode.is_idle()
            else ForwardMode.TARGET_VERIFY
        )

    def _prepare_verify_forward_batch(
        self, batch: ScheduleBatch, spec_info: SpecInput
    ) -> ForwardBatch:
        # The window already owns the verify slots (batch.out_cache_loc), so this
        # never calls a verify input's prepare_for_verify, which may allocate.
        # Attention metadata is left to the runner, which pads to buckets first.
        TpuSpecWorker._set_verify_view_fields(batch, spec_info)
        if not batch.forward_mode.is_idle():
            prepare_mamba_track_for_verify(batch)
        forward_batch = ForwardBatch.init_new(
            batch,
            self.target_worker.model_runner,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            return_hidden_states_before_norm=False,
        )
        num_rows = batch.input_ids.shape[0]
        set_bucket_dp_metadata(
            forward_batch,
            runner=self.target_worker.model_runner,
            num_tokens=num_rows,
            bs=num_rows // self.num_verify_rows,
            mode=ForwardMode.TARGET_VERIFY,
        )
        graph_runner = self.target_worker.model_runner.decode_cuda_graph_runner
        if graph_runner and graph_runner.can_run_graph(forward_batch):
            graph_runner.load_batch(forward_batch)
        return forward_batch

    def _forward_target_verify(
        self,
        *,
        batch: ScheduleBatch,
        bucket_state: SpecState,
        verify_tokens: torch.Tensor,
        rows: VerifyRows,
        verify_input: TpuSpecVerifyInput,
        spec_info: SpecInput,
        logits_output_mode: LogitsOutputMode,
        host_rows: HostVerifyRows | None = None,
        lean_chain: bool = False,
    ) -> LogitsProcessorOutput:
        lean = self._lean_verify
        if lean is not None and host_rows is None and not lean_chain:
            # SGLANG_TPU_DSV41_LEAN_VERIFY: the chain below (lean_chain), or a
            # replay of its launch.
            from sglang_tpu.envs import host3_fast_enabled

            if host3_fast_enabled():
                return lean.forward(
                    batch=batch,
                    bucket_state=bucket_state,
                    verify_tokens=verify_tokens,
                    rows=rows,
                    verify_input=verify_input,
                    spec_info=spec_info,
                    logits_output_mode=logits_output_mode,
                    rows_in_trace=getattr(self, "_rows_in_trace_step", False),
                    chain=None,
                    chain_target=self._forward_target_verify,
                )
            return lean.forward(
                batch=batch,
                bucket_state=bucket_state,
                verify_tokens=verify_tokens,
                rows=rows,
                verify_input=verify_input,
                spec_info=spec_info,
                logits_output_mode=logits_output_mode,
                rows_in_trace=getattr(self, "_rows_in_trace_step", False),
                chain=functools.partial(
                    self._forward_target_verify,
                    batch=batch,
                    bucket_state=bucket_state,
                    verify_tokens=verify_tokens,
                    rows=rows,
                    verify_input=verify_input,
                    spec_info=spec_info,
                    logits_output_mode=logits_output_mode,
                    lean_chain=True,
                ),
            )
        verify_forward_batch = self._build_verify_batch(
            batch=batch,
            bucket_state=bucket_state,
            verify_tokens=verify_tokens,
            rows=rows,
            verify_input=verify_input,
            spec_info=spec_info,
        )
        verify_forward_batch.logits_output_mode = logits_output_mode
        record_host_rows(verify_forward_batch, host_rows)
        # Keep logits/hidden on the batch bucket so the compiled accept op needs no re-pad.
        assert verify_forward_batch.spec_info is not None
        verify_forward_batch.spec_info.keep_outputs_padded = True
        target_out = self.target_worker.forward_batch_generation(
            batch=None,
            forward_batch=verify_forward_batch,
            is_verify=True,
            # prepare_for_verify leaves TPU attention metadata to the runner.
            skip_attn_backend_init=False,
        )
        # Algorithm-specific verifiers own any supported logits adjustments.
        return target_out.logits_output

    @staticmethod
    def _live_result_rows(
        accept: AcceptResult, bs: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Flat [bs * (N + 1)] accept tokens and [bs] accept lengths for the scheduler."""
        if accept.accept_lens.shape[0] == bs:
            return accept.accept_tokens.reshape(-1), accept.accept_lens
        return live_result_rows(accept.accept_tokens, accept.accept_lens, bs)

    @staticmethod
    def _live_relay_rows(
        accept: AcceptResult, next_state: SpecState, bs: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """_live_result_rows plus the relayed [bs] bonus tokens and new seq lens,
        none of them a view (SGLANG_TPU_SPEC_FRESH_RELAY_ROWS): a full bucket
        passes its tensors as they are, a padded one cuts all four in one program."""
        if accept.accept_lens.shape[0] == bs:
            return (
                accept.accept_tokens.reshape(-1),
                accept.accept_lens,
                next_state.bonus_tokens,
                next_state.seq_lens,
            )
        return live_relay_rows(
            accept.accept_tokens,
            accept.accept_lens,
            next_state.bonus_tokens,
            next_state.seq_lens,
            bs,
        )

    def _pack_decode_result(
        self,
        *,
        bs: int,
        next_state: SpecState,
        logits_output: LogitsProcessorOutput,
        accept: AcceptResult,
    ) -> GenerationBatchResult:
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.envs import host3_fast_enabled, host_ceiling_cut_flag

        fast_pack = host_ceiling_cut_flag(
            tpu_envs.SGLANG_TPU_DSV41_HOST_CUT_SCHED_PACK
        ) or (
            host3_fast_enabled()
            and not tpu_envs.SGLANG_TPU_DSV41_HOST_CEILING_CUT.is_set()
            and not tpu_envs.SGLANG_TPU_DSV41_HOST_CUT_SCHED_PACK.is_set()
        )
        # The scheduler relays and accounts per live request, so cut the bucket rows here.
        if self._fresh_relay_rows:
            next_token_ids, accept_lens, bonus_tokens, new_seq_lens = (
                self._live_relay_rows(accept, next_state, bs)
            )
        elif fast_pack:
            next_token_ids, accept_lens = self._live_result_rows(accept, bs)
            bonus_tokens = (
                next_state.bonus_tokens
                if next_state.bonus_tokens.shape[0] == bs
                else next_state.bonus_tokens[:bs]
            )
            new_seq_lens = (
                next_state.seq_lens
                if next_state.seq_lens.shape[0] == bs
                else next_state.seq_lens[:bs]
            )
        else:
            next_token_ids, accept_lens = self._live_result_rows(accept, bs)
            bonus_tokens = next_state.bonus_tokens[:bs]
            new_seq_lens = next_state.seq_lens[:bs]
        if (
            not fast_pack
            or logits_output.next_token_logits is not None
            or logits_output.has_next_token_global_top_k
        ):
            logits_output.trim_next_token_outputs(bs * self.num_verify_rows)
        if fast_pack:
            req_pool = (
                next_state.req_pool_indices
                if next_state.req_pool_indices.shape[0] == bs
                else next_state.req_pool_indices[:bs]
            )
            carry = next_state.draft_carry
            if carry is not None:
                carry = map_carry(
                    carry, lambda t: t if t.shape[0] == bs else t[:bs]
                )
        else:
            req_pool = next_state.req_pool_indices[:bs]
            carry = map_carry(next_state.draft_carry, lambda t: t[:bs])
        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=next_token_ids,
            accept_lens=accept_lens,
            block_accept_lens=accept_lens,
            next_draft_input=self.state_to_spec_info(
                SpecState(
                    bonus_tokens=bonus_tokens,
                    seq_lens=new_seq_lens,
                    req_pool_indices=req_pool,
                    draft_carry=carry,
                )
            ),
            can_run_cuda_graph=False,
            speculative_num_draft_tokens=self.num_verify_rows,
            new_seq_lens=new_seq_lens,
        )

    def _idle_result(self) -> GenerationBatchResult:
        empty_tokens = torch.empty((0,), dtype=torch.int64, device=self.device)
        empty_state = SpecState(
            bonus_tokens=empty_tokens,
            seq_lens=empty_tokens,
            req_pool_indices=empty_tokens,
            draft_carry=self.make_dummy_carry(0),
        )
        return GenerationBatchResult(
            logits_output=None,
            next_token_ids=empty_tokens,
            accept_lens=torch.empty((0,), dtype=torch.int32, device=self.device),
            block_accept_lens=torch.empty((0,), dtype=torch.int32, device=self.device),
            next_draft_input=self.state_to_spec_info(empty_state),
            can_run_cuda_graph=False,
            speculative_num_draft_tokens=self.num_verify_rows,
            new_seq_lens=empty_tokens,
        )

    def _idle_extend_result(
        self, result: GenerationBatchResult
    ) -> GenerationBatchResult:
        if result.logits_output is not None:
            result.logits_output.hidden_states = None
        idle = self._idle_result()
        result.next_token_ids = idle.next_token_ids
        result.new_seq_lens = idle.new_seq_lens
        result.next_draft_input = idle.next_draft_input
        return result

    def _check_supported(
        self, *, batch: ScheduleBatch, pp_proxy_tensors: PPProxyTensors | None
    ) -> None:
        if pp_proxy_tensors is not None and not (
            batch.forward_mode.is_extend() or batch.is_extend_in_batch
        ):
            raise NotImplementedError("TpuSpecWorker under PP only extends.")
        if batch.has_grammar and not self.supports_grammar:
            raise NotImplementedError("TpuSpecWorker does not support grammar.")
        if batch.return_logprob and not self.supports_logprobs:
            raise NotImplementedError("TpuSpecWorker does not support logprobs.")
        sampling_info = batch.sampling_info
        if sampling_info is None:
            return
        # Their per-request device state is not bucket-padded, so filter/merge
        # would compile per batch-size pair.
        if (
            sampling_info.logit_bias is not None
            or (
                sampling_info.acc_additive_penalties is not None
                and not self.supports_additive_penalties
            )
            or sampling_info.acc_scaling_penalties is not None
            or (
                sampling_info.penalizer_orchestrator is not None
                and sampling_info.penalizer_orchestrator.is_required
            )
        ):
            raise NotImplementedError(
                "TpuSpecWorker does not support penalties or logit_bias."
            )
        # The sort-based target filter keeps different boundary ties than the
        # verify filter, so filtered sampling needs the sort-free path on both.
        from sglang_tpu.envs import host3_fast_enabled

        if not self._bsearch_filtering or not host3_fast_enabled():
            filters = host_input_memo.sampled_row_filters(
                sampling_info, _sampled_row_filters
            )
            if not self._bsearch_filtering and (
                filters["need_top_k"] or filters["need_top_p"] or filters["need_min_p"]
            ):
                raise NotImplementedError(
                    "TpuSpecWorker needs SGLANG_TPU_ENABLE_BSEARCH_SAMPLING for "
                    "top-k/top-p/min-p sampling."
                )
        # Processors expect len(sampling_info) live rows, not bucket rows.
        if sampling_info.has_custom_logit_processor:
            raise NotImplementedError(
                "TpuSpecWorker does not support custom logit processors."
            )
        # Seeded sampling reads live-bs positions against bucket-padded seeds.
        if sampling_info.sampling_seed is not None:
            raise NotImplementedError(
                "TpuSpecWorker does not support deterministic sampling."
            )


def _sampled_row_filters(sampling_info: SamplingBatchInfo) -> dict[str, bool]:
    """Which filters a sampled (top_k > 1) row restricts, from the host params.

    Core's need_*_sampling also counts greedy rows (top_k = 1); those take the
    greedy rule, so they must not switch the whole batch onto the filter.
    """
    top_ks, top_ps, min_ps = (
        sampling_info.top_ks,
        sampling_info.top_ps,
        sampling_info.min_ps,
    )
    sampled = top_ks > 1
    need_top_p = bool((sampled & (top_ps < 1.0)).any())
    need_min_p = bool((sampled & (min_ps > 0.0)).any())
    return {
        "need_top_k": bool((sampled & (top_ks < sampling_info.vocab_size)).any()),
        "need_top_p": need_top_p,
        "need_min_p": need_min_p,
        "target_candidates": not need_top_p
        and not need_min_p
        and bool((top_ks[sampled] <= TARGET_CANDIDATES).all()),
    }
