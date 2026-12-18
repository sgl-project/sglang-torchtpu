"""Block-parallel drafting (DFlash, DSpark) on the TpuSpecWorker interface.

draft:  one parallel draft forward of the block [r, m, ..., m] (m = mask token)
        over the draft context KV gives hidden h_1..h_gamma; the drafter turns
        them into d, q (TpuBlockDraftWorker.sample_drafts).
verify: shared TpuSpecWorker.verify over [r, d_1, ..., d_gamma].
commit: project target features of the committed rows into the draft context
        KV; root := bonus.
extend: target forward on new prompt tokens, inject every row's target feature
        into the draft context KV, root := first sampled token.
"""

from __future__ import annotations

import contextlib
import functools
import itertools
import logging
import sys
import time
from collections.abc import Callable
from typing import Any

import torch
from torch.utils._pytree import tree_flatten, tree_map

from sglang.srt.compilation.compiled_op import warmup_compiled_op
from sglang.srt.environ import envs as core_envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardMode,
    LogitsOutputMode,
    PPProxyTensors,
)
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_parallel,
    get_schedule,
    get_spec,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.draft_worker_common import make_draft_block_spec_info
from sglang.srt.speculative.ragged_verify import (
    RaggedVerifyMode,
    read_ragged_verify_mode,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite
from sglang_tpu.compilation import slot_metadata
from sglang_tpu.compilation.decoder_compile_policy import DecoderTpuCompilePolicy
from sglang_tpu.compilation.pending_call import PendingCall
from sglang_tpu.compilation.recompilation_checker import (
    snapshot_recompilation_baseline,
)
from sglang_tpu.experimental.speculative import (
    extend_host_cuts,
    int32_future_map,
    packed_result,
    relay_pad,
    spec_ops,
)
from sglang_tpu.experimental.speculative.base_spec_worker import (
    TpuSpecWorker,
    _warm_execute,
)
from sglang_tpu.experimental.speculative.block_draft_worker import (
    DraftLattice,
    DraftSampling,
    SampledDrafts,
    TpuBlockDraftWorker,
    fused_accept_outputs,
)
from sglang_tpu.experimental.speculative.block_info import HostPaddedBlockDraftInput
from sglang_tpu.experimental.speculative.dflash.dflash_draft_worker import (
    TpuDflashDraftWorker,
)
from sglang_tpu.experimental.speculative.draft_forward import forward_draft_rows
from sglang_tpu.experimental.speculative.dspark.dspark_draft_worker import (
    TpuDsparkDraftWorker,
)
from sglang_tpu.experimental.speculative.spec_ops import (
    TARGET_CANDIDATES,
    build_draft_block_inputs,
    draft_ring_rows,
    fused_accept_warm_args,
    select_step_rows_packed,
    select_verify_rows,
    select_verify_rows_packed,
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
)
from sglang_tpu.experimental.speculative.spec_utils import (
    check_int32_limits,
    eager_int32,
    pad_rows,
    padded_h2d,
    padded_h2d_with_column,
    prompt_positions,
    spec_int_dtype,
)
from sglang_tpu.sampler import distributed_top_k_candidate_width_for_model

_DRAFT_WORKER_CLS: dict[SpeculativeAlgorithm, type[TpuBlockDraftWorker]] = {
    SpeculativeAlgorithm.DFLASH: TpuDflashDraftWorker,
    SpeculativeAlgorithm.DSPARK: TpuDsparkDraftWorker,
}


logger = logging.getLogger(__name__)


def freeze_dsv41_compiled_rows() -> None:
    """The DSV4.1 compiled device-row op: no specialization after startup (a
    no-op unless the DSV4.1 attention backend is loaded)."""
    backend = sys.modules.get("sglang_tpu.models.deepseek_v41.attention_backend")
    if backend is not None:
        backend.freeze_compiled_rows()


def committed_verify_ids(
    bonus_tokens: torch.Tensor, accept_tokens: torch.Tensor
) -> torch.Tensor:
    """[pbs, N + 2] tokens whose first accept_lens columns are the committed verify rows.

    The verify window is [r, d_1..d_N]; the committed prefix is r and the correct
    drafts, which accept_tokens holds first (then the new bonus, -1 padded).
    """
    return torch.cat([bonus_tokens.view(-1, 1), accept_tokens.clamp_min(0)], dim=1)


def _compiled_tail_engram_owner(hasher, enabled=None):
    """The DSV4.1 device-owned Engram history that commit() feeds through the
    compiled commit inputs (SGLANG_TPU_SPEC_COMPILED_TAIL), else None. enabled is
    the flag as the worker cached it at init; None reads the env (old callers)."""
    if hasher is None:
        return None
    if enabled is None:
        from sglang_tpu.envs import envs as tpu_envs

        enabled = tpu_envs.SGLANG_TPU_SPEC_COMPILED_TAIL.get()
    if not enabled:
        return None
    from sglang_tpu.models.deepseek_v41.engram_host import device_history

    return device_history(hasher)


def _relay_step(
    hasher,
    relay: relay_pad.PaddedSpecFutureMap,
    *,
    prev_bonus_tokens: torch.Tensor,
    accept: AcceptResult,
    req_pool_indices: torch.Tensor,
    index: torch.Tensor,
) -> tuple:
    """(history owner, compiled op, tensor args) of relay pad's decode step for a
    verify's accept: the device history's commit, then the relay of the accept's
    bucket rows."""
    from sglang_tpu.models.deepseek_v41.engram_host import (
        _MM_PAD_SHIFT_VALUE,
        device_history,
    )

    owner = device_history(hasher)
    op = relay_pad.decode_relay_op(owner.commit_op, _MM_PAD_SHIFT_VALUE)
    args = (
        owner.history,
        prev_bonus_tokens,
        accept.accept_tokens,
        req_pool_indices,
        accept.accept_lens,
        relay.new_seq_lens_buf,
        relay.output_tokens_buf,
        index,
        accept.next_seq_lens,
        accept.bonus_tokens,
    )
    return owner, op, args


def _held_relay_step(
    hasher,
    *,
    prev_bonus_tokens: torch.Tensor,
    accept: AcceptResult,
    req_pool_indices: torch.Tensor,
    index: torch.Tensor,
) -> tuple:
    """(history owner, commit, mm_pad_shift, args) of _relay_step's relay for
    PaddedSpecFutureMap.defer_decode_step (RELAY_AT_STEP_START): its arguments
    but the history and the buffers, which are read when it runs."""
    from sglang_tpu.models.deepseek_v41.engram_host import (
        _MM_PAD_SHIFT_VALUE,
        device_history,
    )

    owner = device_history(hasher)
    args = (
        prev_bonus_tokens,
        accept.accept_tokens,
        req_pool_indices,
        accept.accept_lens,
        index,
        accept.next_seq_lens,
        accept.bonus_tokens,
    )
    return owner, owner.commit_op, _MM_PAD_SHIFT_VALUE, args


def _share_held_relay(relay, held: tuple, step_args: tuple) -> tuple:
    """(relay args, shares, commit, mm_pad_shift) of the held relay ``held``
    beside ``step_args``: its inputs with the step-start's tensors shared out
    (relay_pad.share_step_args)."""
    owner, commit, mm_pad_shift, args = held
    relay_args, shares = relay_pad.share_step_args(
        relay.relay_inputs(owner, args), step_args
    )
    return relay_args, shares, commit, mm_pad_shift


def _relay_step_key(commit, mm_pad_shift: int, op_args: tuple) -> tuple:
    """relay_step_rows_op(commit, mm_pad_shift)'s specialization as compiled_op
    keys it: the op (one per commit and shift: the commit callable itself, as
    relay_step_rows_op's cache keys it), then every leaf's shape, dtype and
    device (non-tensors by value). The structure is fixed but for the ring (None
    or a tuple of ints) and shares, both seen in the leaves."""
    leaves, _ = tree_flatten(op_args)
    return (
        commit,
        int(mm_pad_shift),
        len(leaves),
        tuple(
            (tuple(v.shape), v.dtype, str(v.device))
            if isinstance(v, torch.Tensor)
            else (type(v).__name__, v)
            for v in leaves
        ),
    )


def _busy_decode(batch: ScheduleBatch) -> bool:
    """forward_batch_generation takes _forward_decode (a busy decode step)."""
    return (
        getattr(batch, "mixed_verify", None) is None
        and not (batch.forward_mode.is_extend() or batch.is_extend_in_batch)
        and not batch.forward_mode.is_idle()
    )


def _check_eager_int32_support(
    spec_algorithm, *, relay_pad: bool, sampled_drafts: bool
) -> None:
    """Refuse SGLANG_TPU_DSV41_EAGER_INT32_INPUTS where the worker's int32 rows
    would meet an int64 consumer."""
    if not eager_int32():
        return
    if not spec_algorithm.is_dspark():
        # Only DSpark's draft producers (greedy_markov_drafts) emit int32.
        raise NotImplementedError(
            "SGLANG_TPU_DSV41_EAGER_INT32_INPUTS supports DSpark only, not "
            f"{spec_algorithm}"
        )
    if not relay_pad:
        if not int32_future_map.serves():
            # The scheduler's FutureMap keeps int64 buffers: each decode's
            # publish / stash would cast the int32 rows back, an eager launch.
            raise NotImplementedError(
                "SGLANG_TPU_DSV41_EAGER_INT32_INPUTS needs SGLANG_TPU_DSV41_RELAY_PAD"
            )
        if get_schedule().disable_overlap_schedule:
            # Without overlap the draft input carries its rows, not the map.
            raise NotImplementedError(
                "SGLANG_TPU_DSV41_INT32_FUTURE_MAP needs overlap scheduling"
            )
        if core_envs.SGLANG_OPT_DSV41_DSPARK_POST_FOLD.get():
            raise NotImplementedError(
                "SGLANG_TPU_DSV41_INT32_FUTURE_MAP cannot adopt the int64 "
                "static-verify relay (SGLANG_OPT_DSV41_DSPARK_POST_FOLD)"
            )
    if sampled_drafts:
        # Only the greedy draft graph emits int32 drafts; the eager sampled
        # chain keeps the sampler's int64.
        raise NotImplementedError(
            "SGLANG_TPU_DSV41_EAGER_INT32_INPUTS needs greedy drafts (DP attention)"
        )


def _host_seq_lens(batch: ScheduleBatch) -> torch.Tensor | None:
    """The extend's seq lens on the host: the tensor itself, or its host mirror
    when it matches (shape, and sum when the batch records one); else None."""
    seq_lens, mirror = batch.seq_lens, batch.seq_lens_cpu
    host = seq_lens if seq_lens.device.type == "cpu" else mirror
    if (
        not isinstance(host, torch.Tensor)
        or host.device.type != "cpu"
        or host.shape != seq_lens.shape
        or (batch.seq_lens_sum is not None and int(host.sum()) != batch.seq_lens_sum)
    ):
        return None
    return host


_EXTEND_RELAY_FALLBACK_LOGGED = False


def _log_extend_relay_fallback() -> None:
    global _EXTEND_RELAY_FALLBACK_LOGGED
    if not _EXTEND_RELAY_FALLBACK_LOGGED:
        _EXTEND_RELAY_FALLBACK_LOGGED = True
        logger.warning(
            "SGLANG_TPU_DSV41_RELAY_PAD: an extend without a host seq-lens mirror "
            "relays its live rows (one program per request count)"
        )


def _materialize_warm_args(args) -> None:
    """Launch every still-deferred program behind a warmup's TPU tensors and
    join, before direct_compile's precompile traverses them. Precompile aborts
    on a deferred argument (torch_tpu traversal.cc BuildGraphKey "Check failed:
    maybe_deferred_op != nullptr" / "has deferred argument ...": a warmup
    crash under SGLANG_TPU_EAGER_MODE=DEFER_AND_FUSE). Warmup
    only; a no-op off TPU."""
    from sglang_tpu import fused_eager

    leaves = [
        x
        for x in tree_flatten(args)[0]
        if isinstance(x, torch.Tensor) and x.device.type == "tpu"
    ]
    if leaves:
        fused_eager.submit(leaves)
        torch.accelerator.synchronize()


def _warm_op(op: Callable, *args: Any, **kwargs: Any) -> None:
    """warmup_compiled_op, then one execute when the step-op warmups execute
    (base_spec_worker._warm_execute)."""
    warmup_compiled_op(op, *args, **kwargs)
    _warm_execute(op, *args, **kwargs)


@contextlib.contextmanager
def _undeferred():
    """Eager ops in the block run at once (DEFER_NEVER): warm args built here are
    buffers, never deferred programs. A host without TorchTPU: unchanged."""
    try:
        from torch_tpu._internal import execution_mode
    except ImportError:
        yield
        return
    with execution_mode.set_eager_mode(execution_mode.EagerMode.DEFER_NEVER):
        yield


class TpuBlockSpecWorker(TpuSpecWorker):
    # step, the idle step and commit's SWA re-select take select_verify_rows_packed.
    # Not inherited (_verify_input_pack_decision): a subclass opts in itself.
    _supports_verify_input_pack = True
    # SGLANG_TPU_DSV41_PACKED_RESULT_D2H: commit's draft KV writer packs the
    # result. Not inherited (packed_result_d2h_decision): a subclass opts in itself.
    _supports_packed_result_d2h = True
    # SGLANG_TPU_DSV41_STEP_START_ROWS: step, the idle step builder, draft and
    # commit take select_step_rows_packed's outputs. Not inherited
    # (_step_start_rows_decision): a subclass opts in itself.
    _supports_step_start_rows = True
    _supports_eager_int32 = True
    # SGLANG_TPU_DSV41_RELAY_AT_STEP_START: commit holds the relay for the next
    # busy step's step-start op. Not inherited (_relay_at_step_start_decision).
    _supports_relay_at_step_start = True
    # SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS: the step-start op also computes the
    # draft / verify row fields. Not inherited (_step_start_row_fields_decision).
    _supports_step_start_row_fields = True
    # SGLANG_TPU_DSV41_STEP_START_IN_DRAFT: the busy step-start op runs
    # inside the draft program. Not inherited (_step_start_in_draft_decision).
    _supports_step_start_in_draft = True
    # SGLANG_TPU_DSV41_ACCEPT_IN_WRITER: commit realises a PendingAccept in its
    # draft KV writer. Not inherited (_accept_in_writer_decision).
    _supports_accept_in_writer = True
    # SGLANG_TPU_DSV41_STEP_START_CARRY_MEMO (with STEP_START_IN_DRAFT): the step's
    # carry is a draft_step_start.StepCarry, split once. Decided in __init__.
    _carry_memo = False
    # SGLANG_TPU_DSV41_COMMIT_IN_VERIFY: a busy step's verify and commit's fused
    # accept writer run as one program. Not inherited (_commit_in_verify_decision).
    _supports_commit_in_verify = True
    _commit_in_verify = False
    # The buckets SGLANG_TPU_DSV41_COMMIT_IN_VERIFY_BUCKETS selects (its warmup).
    _commit_in_verify_buckets: frozenset = frozenset()
    # SGLANG_TPU_DSV41_COMMIT_IN_VERIFY_SKIP_UNSELECTED (decided in __init__).
    _commit_in_verify_skip_unselected = False
    # Standalone SGLANG_TPU_DSV41_LEAN_DRAFT=1|check (decided after warmups).
    _lean_draft = False

    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        nccl_port: int,
        target_worker: TpModelWorker,
    ) -> None:
        # The scheduler passes these to every spec worker; the draft reuses the target's.
        del server_args, gpu_id, nccl_port
        if read_ragged_verify_mode() is not RaggedVerifyMode.STATIC:
            raise NotImplementedError(
                "TpuBlockSpecWorker only supports SGLANG_RAGGED_VERIFY_MODE=static."
            )
        target_runner = target_worker.model_runner
        self._spec_algorithm = target_runner.spec_algorithm
        draft_worker = _DRAFT_WORKER_CLS[self._spec_algorithm](target_runner)
        super().__init__(target_worker, draft_worker, draft_worker.num_drafts)
        # prepare_for_decode gathers the verify window and KV reserve at this width.
        if get_spec().speculative_num_draft_tokens != self.num_verify_rows:
            raise ValueError(
                f"speculative_num_draft_tokens={get_spec().speculative_num_draft_tokens} "
                f"must equal gamma + 1 = {self.num_verify_rows}."
            )
        self._block_draft_worker = draft_worker
        _check_eager_int32_support(
            self._spec_algorithm,
            relay_pad=self._relay_pad,
            sampled_drafts=self._sampled_drafts,
        )
        # The base __init__ decided self._packed_result_d2h (from _spec_algorithm,
        # set above). The draft's precompile (init_cuda_graphs) then warms the
        # verify KV append with commit's pack_tokens, the only form serving calls.
        draft_worker.pack_result_d2h = self._packed_result_d2h
        # SGLANG_TPU_DSV41_ACCEPT_IN_WRITER, fixed per process (after the packed
        # result decision it needs); _fused_accept_variant_of decides per step.
        self._accept_in_writer = _accept_in_writer_decision(self)
        # SGLANG_TPU_SPEC_COMPILED_TAIL is fixed for the process: read once here,
        # not in every commit() (off-path inertness).
        from sglang_tpu.envs import envs as tpu_envs

        self._compiled_tail_flag = bool(tpu_envs.SGLANG_TPU_SPEC_COMPILED_TAIL.get())
        self._draft_runner = draft_worker.model_runner
        self._init_draft_verify_tokens()
        self._mask_token_id = draft_worker.mask_token_id
        self._draft_block_width = draft_worker.block_width
        self._draft_block_spec_info = make_draft_block_spec_info(
            draft_token_num=self._draft_block_width, device=self.device
        )
        # Fixed for the process and alike on every rank: env flags and the
        # worker type only (after the base decided _verify_input_pack).
        self._step_start_rows = _step_start_rows_decision(self)
        # SGLANG_TPU_DSV41_RELAY_AT_STEP_START, fixed per process, and the
        # merged op's warm set (frozen once init_cuda_graphs' warmups ran).
        self._relay_at_step_start = _relay_at_step_start_decision(self)
        self._relay_step_warm: set = set()
        self._relay_step_frozen = False
        # SGLANG_TPU_DSV41_MIXED_RELAY_AT_STEP_START, fixed per process (after
        # the decision it refines).
        self._mixed_relay_at_step_start = _mixed_relay_at_step_start_decision(self)
        # STEP_START_IN_DRAFT: the carry forms (step-start part) compiled at startup.
        self._step_start_in_draft_warm: set = set()
        # SGLANG_TPU_DSV41_DRAFT_FB_MEMO: the carried draft forward's batch memo
        # (process configuration; used only when a step carries its start).
        self._draft_fb_memo = _new_draft_fb_memo()
        self._step_start_in_draft_frozen = False
        # SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS, fixed per process, and its
        # merged op's warm set (frozen with the above).
        self._step_start_row_fields = _step_start_row_fields_decision(self)
        # SGLANG_TPU_DSV41_STEP_START_IN_DRAFT, fixed per process (after the two
        # decisions it requires).
        self._step_start_in_draft = _step_start_in_draft_decision(self)
        # SGLANG_TPU_DSV41_WRITER_IN_TAIL, fixed per process (needs the fused-accept
        # writer, no relay pad, no STEP_START_IN_DRAFT: after that decision): the target verify policy builds a tail+writer
        # program; per step, verify() decides which busy steps take it.
        self._writer_in_tail = _writer_in_tail_decision(self)
        # The warmed forms; empty (no carry) until _warmup_tail_writer fills it.
        self._tail_writer_warm_set: frozenset = frozenset()
        if self._writer_in_tail:
            from sglang_tpu.models.deepseek_v41 import tail_writer

            tail_writer.attach(
                self.target_worker.model_runner, self._block_draft_worker
            )
        self._carry_memo = _step_start_carry_memo_decision(self)
        # SGLANG_TPU_DSV41_COMMIT_IN_VERIFY's static conditions (fixed per process,
        # alike on every rank); _init_step_start_ring adds the draft ring rows
        # and _warmup_commit_in_verify decides the rest.
        self._commit_in_verify = _commit_in_verify_decision(self)
        self._commit_in_verify_skip_unselected = (
            self._commit_in_verify and _commit_in_verify_skip_unselected_flag()
        )
        self._step_fields_warm: set = set()
        self._step_fields_frozen = False
        # Whether the step-start op also returns commit's draft ring rows: the
        # draft pool exists only from init_cuda_graphs (_init_step_start_ring).
        self._step_start_ring = False

    def _tail_writer_carry(
        self,
        bucket: BucketState,
        draft_result: DraftResult,
        rows: VerifyRows,
        verify_input: TpuSpecVerifyInput,
        batch=None,
    ):
        """SGLANG_TPU_DSV41_WRITER_IN_TAIL: (TailWriterCarry, TailWriterAccept or
        None) for this busy step's verify, or None (the plain tail and the
        separate writer). Built before the verify launch from what the writer
        would read after it: the accept plan (_pending_accept's inputs without the
        verify output, the simulated sampler drawn once, as it draws), the
        writer's rows (_writer_rows).

        One DP rank: the step's own fused variant (_fused_accept_variant_of on
        the requested logits form); rank-check steps keep the separate writer.
        Attention DP: the program must be the same on every rank (the target
        program carries the MoE / head collectives), so it is decided from what
        all ranks share (_dp_tail_writer_variant). A rank whose own step does not
        fuse to that variant (a sampled batch, a rank-check step) still runs it,
        with every row padding (TailWriterAccept None: nothing committed), then
        its own accept and the separate writer as without the flag."""
        from sglang_tpu.models.deepseek_v41 import tail_writer

        if not tail_writer.ready(self.target_worker.model_runner):
            return None
        pbs = int(draft_result.draft_tokens.shape[0])
        own = self._fused_accept_variant_of(
            padded_bs=pbs,
            has_top_k=(
                self._verify_logits_output_mode(bucket, draft_result, batch)
                is LogitsOutputMode.DISTRIBUTED_TOP_K
            ),
            greedy=bucket.temperatures is None or bucket.top_ks is None,
        )
        fuses = own is not None and not self._rank_check_due()
        if _attn_dp_size() > 1:
            variant = self._dp_tail_writer_variant(pbs, batch)
            commits = fuses and own == variant
        else:
            variant, commits = (own if fuses else None), fuses
        return self._build_tail_writer_carry(
            variant, pbs, bucket, draft_result, rows, verify_input, commits=commits
        )

    def _idle_tail_writer_carry(
        self, idle_bucket, draft_result, rows, verify_input, batch=None
    ):
        """An idle DP rank's carry (WRITER_IN_TAIL, attention DP): the program its
        peers run at this shared bucket (_dp_tail_writer_variant), committing
        nothing (every row is padding: the accept commits no token, the KV write
        skips every row). No host RNG draw (an idle rank never draws)."""
        if not getattr(self, "_writer_in_tail", False) or _attn_dp_size() <= 1:
            return None
        from sglang_tpu.models.deepseek_v41 import tail_writer

        if not tail_writer.ready(self.target_worker.model_runner):
            return None
        pbs = int(draft_result.draft_tokens.shape[0])
        variant = self._dp_tail_writer_variant(pbs, batch)
        return self._build_tail_writer_carry(
            variant, pbs, idle_bucket, draft_result, rows, verify_input, commits=False
        )

    def _dp_tail_writer_variant(self, pbs: int, batch) -> str | None:
        """Attention DP: the one tail+writer variant every rank launches at bucket
        ``pbs`` this step, or None (every rank: the plain tail). From shared state
        only: the bucket, the logits form (DP attention negotiates no top-k width
        but the simulated top-1, so every rank asks for the same one), the
        simulated accept, and the MLP sync's gathered is_tpu_sampled_in_batch (a
        served step fuses only when no rank samples; a rank missing the column
        reads True, never assuming its peers greedy)."""
        sampled_anywhere = bool(getattr(batch, "is_tpu_sampled_in_batch", True))
        if self._simulate_acc_len <= 0 and sampled_anywhere:
            return None
        # Without VERIFY_TOP1_PRODUCTION a width-1 verify reads the top-1 for any batch.
        production = getattr(self, "_top1_production", True)
        return self._fused_accept_variant_of(
            padded_bs=pbs,
            has_top_k=self._verify_top_k_width == 1
            and (not sampled_anywhere or not production),
            greedy=True,
        )

    def _build_tail_writer_carry(
        self, variant, pbs, bucket, draft_result, rows, verify_input, *, commits
    ):
        """The carry of ``variant`` for this verify (None: no variant or a form not
        warmed). ``commits``: the step's own accept (the simulated sampler drawn,
        the bucket's live rows); else every row padding and the bucket's cached
        zero-draw forced tensor (no host RNG draw)."""
        from sglang_tpu.models.deepseek_v41 import tail_writer

        if variant is None:
            return None
        state = bucket.state
        if not self._tail_writer_warm(variant, pbs):
            return None
        forced = ()
        if variant.startswith("sim_dev_"):
            # SIM_ACCEPT_ON_DEVICE: the writer draws each request's length from
            # these parameters (as _pending_accept passes them); no host draw.
            forced = (self._sim_draw_params,)
        elif variant.startswith("sim_"):
            forced = (
                self._simulated_accept(pbs)[0]
                if commits
                else self._simulated_correct[(pbs, 0)],
            )
        live = (
            bucket.live_mask if commits else self._tail_writer_no_rows(bucket.live_mask)
        )
        writer_rows = self._writer_rows(rows, state, verify_input)
        carry = tail_writer.TailWriterCarry(
            variant=variant,
            accept_rest=(
                draft_result.draft_tokens,
                *forced,
                draft_result.num_verify_drafts,
                state.seq_lens,
                live,
            ),
            positions=writer_rows.flat_positions,
            cache_loc=writer_rows.flat_cache_locs,
            cache_loc_2d=writer_rows.cache_locs,
        )
        if not commits:
            return carry, None
        return carry, tail_writer.TailWriterAccept(variant=variant, live_mask=live)

    def _tail_writer_no_rows(self, live_mask: torch.Tensor) -> torch.Tensor:
        """An all-False live mask shaped like ``live_mask``, cached per bucket
        (filled at warmup): a no-commit carry's rows, without an eager op per step."""
        cache = self.__dict__.setdefault("_tail_writer_no_rows_cache", {})
        key = (tuple(live_mask.shape), live_mask.dtype, live_mask.device)
        rows = cache.get(key)
        if rows is None:
            rows = cache[key] = torch.zeros(
                live_mask.shape, dtype=live_mask.dtype, device=live_mask.device
            )
        return rows

    def _tail_writer_warm(self, variant: str, pbs: int) -> bool:
        """Whether this (variant, bucket) tail+writer program was
        warmed: after warmup the set is frozen, so a form outside it takes the
        separate writer (logged once) instead of compiling while serving."""
        warm = getattr(self, "_tail_writer_warm_set", frozenset())
        key = (variant, pbs)
        if key in warm:
            return True
        if key not in _WRITER_IN_TAIL_COLD_LOGGED:
            _WRITER_IN_TAIL_COLD_LOGGED.add(key)
            logger.warning(
                "[dsv41] site=writer_in_tail cold_form=%s: not warmed, separate writer",
                key,
            )
        return False

    def _writer_in_tail_result(self, logits_output: LogitsProcessorOutput, accept):
        """commit()'s writer outputs for a WRITER_IN_TAIL step, from the verify
        output: (kv_fence_tail, the realised accept), as _write_draft_kv_accept
        unpacks the writer program's."""
        from sglang_tpu.models.deepseek_v41 import tail_writer

        out = tail_writer.writer_of(logits_output)
        if out is None:
            raise RuntimeError("WRITER_IN_TAIL: the verify returned no writer outputs")
        assert len(out) == 9, len(out)
        return out[0], AcceptResult(*out[1:8], accept.live_mask, out[8])

    def _writer_rows(
        self, rows: VerifyRows, state: SpecState, verify_input: TpuSpecVerifyInput
    ) -> VerifyRows:
        """The draft KV writer's rows for this step's verify ``rows``: the device
        ring rows, or the SWA candidates' re-pack. Shared by commit() and the
        WRITER_IN_TAIL carry (built before the verify launch), so both paths write
        the same rows."""
        if _device_draft_ring_rows(self._block_draft_worker):
            ring = self._step_ring_rows(rows)
            rows = (
                ring
                if ring is not None
                else _device_ring_rows(rows, state.req_pool_indices)
            )
            swa_candidates = None
        else:
            swa_candidates = self._draft_swa_candidates(verify_input)
        if swa_candidates is not None and self._verify_input_pack:
            # The device committed base rides in the packed upload: re-pack it
            # from its host copy with the SWA window (still one upload). An idle
            # step packs its 0-row window and 0 lengths: all padding, as before.
            rows = select_verify_rows_packed(
                padded_h2d_with_column(
                    swa_candidates,
                    verify_input.committed_lens_cpu,
                    rows.cache_locs.shape[0],
                    self.device,
                    dtype=self._spec_int_dtype,
                ),
                state.seq_lens,
                self.num_verify_rows,
            )
        elif swa_candidates is not None:
            rows = select_verify_rows(
                padded_h2d(
                    swa_candidates,
                    rows.cache_locs.shape[0],
                    self.device,
                    self._spec_int_dtype,
                ),
                verify_input.committed_lens,
                state.seq_lens,
                self.num_verify_rows,
            )
        return rows

    def _commit_draft_kv(
        self,
        *,
        state: SpecState,
        rows: VerifyRows,
        logits_output: LogitsProcessorOutput,
        accept: AcceptResult,
    ) -> tuple:
        """commit()'s draft KV writer launch: (kv_fence_tail, the accept after it,
        the accept the writer realised from a PendingAccept or None)."""
        target_hidden = logits_output.hidden_states
        # Padded rows commit 0 tokens, so the writer skips them.
        realised = None
        with self._block_draft_worker.draft_context():
            if isinstance(accept, PendingAccept):
                # SGLANG_TPU_DSV41_ACCEPT_IN_WRITER: the writer computes the accept
                # first, in its program; everything below reads the realised one.
                kv_fence_tail, realised = self._fused_accept_writer_outputs(
                    target_hidden=target_hidden, rows=rows, accept=accept
                )
                accept = realised
            else:
                kv_fence_tail = self._block_draft_worker.write_draft_kv(
                    target_hidden=target_hidden,
                    positions=rows.flat_positions,
                    cache_loc=rows.flat_cache_locs,
                    cache_loc_2d=rows.cache_locs,
                    commit_lens=accept.accept_lens,
                    # The tail is then the packed result (packed_result.py); idle
                    # steps pass them too, so the writer keeps one form per bucket.
                    **(
                        {"pack_tokens": accept.accept_tokens}
                        if self._packed_result_d2h
                        else {}
                    ),
                )
        return kv_fence_tail, accept, realised

    def forward_batch_generation(self, batch: ScheduleBatch, *args, **kwargs):
        if self._relay_pad:
            # This step's relay marks supersede the earlier steps' (relay_pad).
            relay_pad.begin_step()
        if getattr(self, "_mixed_relay_at_step_start", False):
            # A step that raised before its step-start op must not leave its
            # MIXED tracking to the next (busy) step's counters.
            self.__dict__.pop("_mixed_relay_track", None)
        if getattr(self, "_relay_at_step_start", False) and not _busy_decode(batch):
            # Only a busy step's step-start op takes the held relay (with
            # MIXED_RELAY_AT_STEP_START: a MIXED rank's verify half's too).
            if not (
                getattr(self, "_mixed_relay_at_step_start", False)
                and self._mixed_keeps_held(batch)
            ):
                relay_pad.land_held()
        return super().forward_batch_generation(batch, *args, **kwargs)

    def _mixed_keeps_held(self, batch: ScheduleBatch) -> bool:
        """MIXED_RELAY_AT_STEP_START: whether this step leaves the held relay
        for its verify half's step-start op (_forward_mixed -> _forward_decode ->
        _select_busy_step_start_rows): a MIXED step on a rank with a verify part
        (mixed_parts, from the plan every rank agrees on; a verify-only rank's
        batch is that part). An idle-verify MIXED rank runs no busy step-start
        op: it lands as before. Counts the step (_count_mixed_relay)."""
        self.__dict__.pop("_mixed_relay_track", None)
        if getattr(batch, "mixed_verify", None) is None:
            return False
        from sglang.srt.speculative.mixed_verify import mixed_parts

        held = relay_pad.held_relay() is not None
        if mixed_parts(batch)[1] is None:
            _count_mixed_relay("eager" if held else "none")
            return False
        if held:
            # Classified where the verify half's step start takes (or misses) it.
            self._mixed_relay_track = True
        else:
            _count_mixed_relay("none")
        return True

    def init_cuda_graphs(self) -> None:
        self._check_int32_limits()
        # Before the base warmups, which warm the step-start op's ring form.
        self._init_step_start_ring()
        super().init_cuda_graphs()
        # Under PP (pp_size > 1), TpuBlockSpecWorker only runs on the last stage
        # of a non-decode (PD prefill) server, which projects extend draft KV and
        # never drafts or samples speculative blocks. Scope this skip strictly to
        # pp_size > 1 and disaggregation_mode != "decode" so PP prefill avoids
        # single-stage decode compilations and unsharded-lm_head draft-sampling
        # HBM spikes on the last stage, while keeping all pp_size == 1 (TP /
        # monolithic) and decode paths completely unchanged.
        is_pp_non_decode = (
            get_parallel().pp_size > 1 and get_disagg().disaggregation_mode != "decode"
        )
        if not is_pp_non_decode:
            self._warmup_draft_block_inputs()
            self._warmup_device_draft_ring_rows()
            if self._sampled_drafts:
                self._warmup_draft_sampling()
        self._warmup_extend_draft_inputs()
        self._warmup_folded_drop_draft_kv()
        if not is_pp_non_decode:
            self._warmup_engram_commit_ids()
        if not is_pp_non_decode and getattr(self, "_step_start_row_fields", False):
            # After the draft / verify precompile, whose row op calls recorded
            # the layouts this warms.
            self._warmup_step_start_row_fields()
        if not is_pp_non_decode and self._accept_in_writer:
            # After the base warmups built the simulated tensors and the verify caps.
            self._warmup_fused_accept_writer()
        if not is_pp_non_decode and getattr(self, "_writer_in_tail", False):
            # After the fused writer's warmup.
            self._warmup_tail_writer()
        if not is_pp_non_decode and getattr(self, "_step_start_in_draft", False):
            # After the draft / verify precompile (the layouts its forms take).
            self._warmup_step_start_in_draft()
        if not is_pp_non_decode and self._commit_in_verify:
            # After the verify forms and the fused accept writer forms it fuses.
            self._warmup_commit_in_verify()
        if not is_pp_non_decode:
            # After COMMIT_IN_VERIFY decided the buckets it fuses.
            self._lean_verify = self._lean_verify_decision()
            self._lean_draft = self._lean_draft_decision()
        # The base snapshot ran before these block-draft warmups.
        self._snapshot_block_warmups()
        # Startup compilation (target verify + draft block) is complete: DSV4.1's
        # compiled device rows serve only the keys compiled so far.
        # RELAY_AT_STEP_START: the warmups never hold a relay; land any before
        # the freezes below, so serving starts clean.
        if getattr(self, "_relay_at_step_start", False):
            relay_pad.land_held()
        freeze_dsv41_compiled_rows()
        # RELAY_AT_STEP_START serves only the merged specializations warmed above.
        self._relay_step_frozen = True
        # STEP_START_IN_DRAFT likewise serves only the carry forms warmed above.
        self._step_start_in_draft_frozen = True
        self._step_fields_frozen = True

    def _snapshot_block_warmups(self) -> None:
        """The recompilation baseline after the block-draft warmups. Relay pad's
        and STEP_START_ROW_FIELDS' compiled-op warmups compile asynchronously:
        wait for them first, or the baseline would precede their compiles."""
        if self._relay_pad or getattr(self, "_step_fields_warmed", False):
            self._snapshot_warm_baseline()
        else:
            snapshot_recompilation_baseline()

    def draft(
        self,
        batch: ScheduleBatch,
        bucket: BucketState,
        rows: VerifyRows,
        verify_input: TpuSpecVerifyInput,
    ) -> DraftResult:
        del batch
        state = bucket.state
        bs = state.seq_lens.shape[0]
        block_hidden, graph_draft_tokens, draft_lattice, graph_verify_tokens = (
            self._forward_draft_block(
                state=state,
                live_mask=bucket.live_mask,
                rows=rows,
                verify_input=verify_input,
            )
        )
        # No confidence budget yet: every bucket verifies all gamma drafts.
        num_verify_drafts = self._all_drafts[bs]
        temperatures, top_ks = bucket.temperatures, bucket.top_ks
        if temperatures is None or top_ks is None or not self._sampled_drafts:
            # The draft graph already drafted greedily (sample_draft_tokens_tpu).
            draft_tokens = self._sync_greedy_drafts(graph_draft_tokens)
            return DraftResult(
                draft_tokens=draft_tokens,
                draft_logits=None,
                num_verify_drafts=num_verify_drafts,
                verify_tokens=self._greedy_verify_tokens(
                    graph_verify_tokens, state.bonus_tokens, draft_tokens
                ),
            )
        sampled = self._sample_draft_block(
            block_hidden,
            state.bonus_tokens,
            draft_lattice,
            temperatures,
            top_ks,
            target_candidates=bucket.target_candidates,
        )
        return DraftResult(
            draft_tokens=sampled.draft_tokens,
            draft_logits=sampled.draft_logits,
            num_verify_drafts=num_verify_drafts,
            verify_tokens=sampled.verify_tokens,
            draft_candidates=sampled.draft_candidates,
        )

    def _sample_draft_block(
        self,
        block_hidden: torch.Tensor,
        bonus_tokens: torch.Tensor,
        draft_lattice: DraftLattice | None,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor,
        *,
        target_candidates: bool,
    ) -> SampledDrafts:
        """Sampled [pbs, gamma] drafts and their logits from the [pbs, width, H] block."""
        sampling = DraftSampling(
            temperatures=temperatures,
            top_ks=top_ks,
            sync=functools.partial(
                self._tp_sync.sync, SpecTpSyncSite.SPEC_DRAFT_SAMPLE
            ),
            rng_step=self._rng_step,
            target_candidates=target_candidates,
        )
        with self._block_draft_worker.draft_context():
            return self._block_draft_worker.sample_drafts(
                block_hidden=block_hidden,
                bonus_tokens=bonus_tokens,
                draft_lattice=draft_lattice,
                sampler=sampling,
            )

    def _sync_greedy_drafts(self, draft_tokens: torch.Tensor) -> torch.Tensor:
        return self._tp_sync.sync(SpecTpSyncSite.SPEC_DRAFT_GREEDY, draft_tokens)

    def _init_draft_verify_tokens(self) -> None:
        """Read SGLANG_TPU_DSV41_DRAFT_EMITS_VERIFY_TOKENS once, before the draft
        warmup (init_cuda_graphs): on, mark the draft model so its traced block
        forward returns the verify tokens; off, nothing is imported or marked."""
        from sglang_tpu.envs import envs as tpu_envs

        self._draft_verify_tokens_flag = bool(
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_EMITS_VERIFY_TOKENS.get()
        )
        if self._draft_verify_tokens_flag:
            from sglang_tpu.models.deepseek_v41 import draft_verify_tokens

            draft_verify_tokens.mark(self._draft_runner.model)

    def _emits_verify_tokens(self) -> bool:
        """The flag as _init_draft_verify_tokens read it (the draft model's mark)."""
        return getattr(self, "_draft_verify_tokens_flag", False)

    def _greedy_verify_tokens(
        self,
        graph_verify_tokens: torch.Tensor | None,
        bonus_tokens: torch.Tensor,
        draft_tokens: torch.Tensor,
    ) -> torch.Tensor | None:
        """The draft program's verify tokens for the greedy drafts, or None:
        verify() then builds them (build_verify_tokens). Every rank takes the same
        branch: it depends on the flag, the draft program and the sync sites only."""
        if not self._emits_verify_tokens():
            return None
        from sglang_tpu.models.deepseek_v41 import draft_verify_tokens

        return draft_verify_tokens.pick(
            graph_verify_tokens,
            bonus_tokens=bonus_tokens,
            draft_tokens=draft_tokens,
            greedy_synced=self._tp_sync.enabled(SpecTpSyncSite.SPEC_DRAFT_GREEDY),
        )

    def commit(
        self,
        batch: ScheduleBatch,
        state: SpecState,
        rows: VerifyRows,
        verify_input: TpuSpecVerifyInput,
        logits_output: LogitsProcessorOutput,
        accept: AcceptResult,
    ) -> CommitResult:
        """``accept`` may also be a PendingAccept (SGLANG_TPU_DSV41_ACCEPT_IN_WRITER,
        as in TpuSpecWorker.commit): the draft-KV writer then computes it."""
        target_hidden = logits_output.hidden_states
        assert target_hidden is not None
        assert target_hidden.shape[0] == rows.cache_locs.numel(), (
            "verify hidden must keep the batch bucket rows"
        )
        if getattr(self, "_writer_in_tail", False) and isinstance(
            accept, _tail_writer_accept_cls()
        ):
            # SGLANG_TPU_DSV41_WRITER_IN_TAIL: the verify program ran the writer;
            # like a PendingAccept, the accept was realised in a program.
            kv_fence_tail, accept = self._writer_in_tail_result(logits_output, accept)
            realised = accept
        else:
            rows = self._writer_rows(rows, state, verify_input)
            kv_fence_tail, accept, realised = self._commit_draft_kv(
                state=state,
                rows=rows,
                logits_output=logits_output,
                accept=accept,
            )
        # As core DSparkWorkerV2: a verify forward commits nothing to the target's
        # per-request Engram history.
        ngram = self.target_worker.model_runner.ngram_embedding_manager
        owner = _compiled_tail_engram_owner(
            ngram.engram_hasher, getattr(self, "_compiled_tail_flag", None)
        )
        if self._relay_pad:
            # The Engram commit and the FutureMap relay as one compiled op. An idle
            # DP rank (no live rows) relays nothing and commits only padded rows,
            # which write the history's pad row alone: it skips both.
            if verify_input.seq_lens_cpu.shape[0] > 0:
                relay = relay_pad.served_map()
                index = self._relay_rows(batch, state.seq_lens.shape[0], verify_input)
                if getattr(self, "_relay_at_step_start", False):
                    # Held for the next busy step's step-start op; any earlier
                    # reader of the buffers or the history lands it first.
                    relay.defer_decode_step(
                        *_held_relay_step(
                            ngram.engram_hasher,
                            prev_bonus_tokens=state.bonus_tokens,
                            accept=accept,
                            req_pool_indices=state.req_pool_indices,
                            index=index,
                        )
                    )
                else:
                    relay.decode_step(
                        *_relay_step(
                            ngram.engram_hasher,
                            relay,
                            prev_bonus_tokens=state.bonus_tokens,
                            accept=accept,
                            req_pool_indices=state.req_pool_indices,
                            index=index,
                        )
                    )
        elif owner is not None:
            # The device-owned history is all the deferred-commit hook would touch.
            owner.commit_accepted(
                bonus_tokens=state.bonus_tokens,
                accept_tokens=accept.accept_tokens,
                req_pool_indices=state.req_pool_indices,
                commit_lens=accept.accept_lens,
            )
        elif ngram.engram_hasher is not None:
            ngram.update_after_verify(
                verify_ids_2d=committed_verify_ids(
                    state.bonus_tokens, accept.accept_tokens
                ),
                req_pool_indices=state.req_pool_indices,
                commit_lens=accept.accept_lens,
            )
        # Verify rows past the new seq_lens become dead target KV; freeing them is the allocator's job.
        next_state = SpecState(
            bonus_tokens=accept.bonus_tokens,
            seq_lens=accept.next_seq_lens,
            req_pool_indices=state.req_pool_indices,
        )
        if realised is not None:
            return CommitResult(
                state=next_state, kv_fence_tail=kv_fence_tail, accept=realised
            )
        return CommitResult(state=next_state, kv_fence_tail=kv_fence_tail)

    def _step_ring_rows(self, rows: VerifyRows) -> VerifyRows | None:
        """commit's draft ring rows built with ``rows`` at step start
        (select_step_rows_packed), or None."""
        start = self._step_start
        if start is not None and start.ring_rows is not None and start.rows is rows:
            return start.ring_rows
        return None

    def _write_fused_accept_draft_kv(
        self, *, target_hidden: torch.Tensor, rows: VerifyRows, accept: PendingAccept
    ) -> tuple[torch.Tensor, AcceptResult]:
        """commit's draft KV writer with the accept fused in (ACCEPT_IN_WRITER), on
        its draft ring ``rows``; the caller enters the draft context."""
        return self._block_draft_worker.write_draft_kv(
            target_hidden=target_hidden,
            positions=rows.flat_positions,
            cache_loc=rows.flat_cache_locs,
            cache_loc_2d=rows.cache_locs,
            accept_plan=accept,
        )

    def _fused_accept_writer_outputs(
        self, *, target_hidden: torch.Tensor, rows: VerifyRows, accept: PendingAccept
    ) -> tuple[torch.Tensor, AcceptResult]:
        """commit's fused accept writer; under COMMIT_IN_VERIFY, after this step's
        fused launch, that program's writer outputs instead (checked to be this
        call's: commit_in_verify.take)."""
        if self._commit_in_verify:
            from sglang_tpu.models.deepseek_v41 import commit_in_verify

            out = commit_in_verify.take(
                target_hidden=target_hidden, rows=rows, accept=accept
            )
            if out is not None:
                return fused_accept_outputs(out, accept.live_mask)
        return self._write_fused_accept_draft_kv(
            target_hidden=target_hidden, rows=rows, accept=accept
        )

    def _lean_verify_decision(self):
        """SGLANG_TPU_DSV41_LEAN_VERIFY: the worker's lean_verify.LeanVerify, or
        None. Fixed per process and alike on every rank: the flags, the target
        program, the runner's optional components and all decode buckets
        (including buckets COMMIT_IN_VERIFY fuses)."""
        from sglang_tpu.models.deepseek_v41 import lean_verify

        mode = lean_verify.mode()
        if not mode:
            return None
        runner = self.target_worker.model_runner
        program = _direct_program(self._compile_policy())
        buckets = frozenset(self._bucket_sizes())
        if self._verify_fb_memo is None:
            why = "verify_fb_memo_off"
        elif program is None:
            why = "no_direct_program"
        elif self._dp_attention:
            why = "dp_attention"
        elif not buckets:
            why = "no_bucket"
        else:
            why = lean_verify.runner_refusal(runner, runner.model)
        if why is not None:
            lean_verify.log_decision(False, why)
            return None
        table_sources = lean_verify.table_sources_enabled()
        suffix = " table_sources=True" if table_sources else ""
        lean_verify.log_decision(
            True,
            f"verify_fb_memo buckets={sorted(buckets)} check={mode == 'check'}{suffix}",
        )
        return lean_verify.LeanVerify(
            program=program,
            memo=self._verify_fb_memo,
            runner=runner,
            buckets=buckets,
            width=self.num_verify_rows,
            check=mode == "check",
            table_sources=table_sources,
        )

    def _lean_draft_decision(self) -> bool:
        """Whether carried draft steps enter standalone lean_draft replay
        (SGLANG_TPU_DSV41_LEAN_DRAFT=1|check)."""
        from sglang_tpu.models.deepseek_v41 import lean_draft

        if not lean_draft.standalone_lean_mode():
            return False
        if not self._step_start_in_draft:
            used, why = False, "step_start_in_draft_off"
        elif self._draft_fb_memo is None:
            used, why = False, "draft_fb_memo_off"
        elif lean_draft.draft_program() is None:
            used, why = False, "no_direct_program"
        elif self._dp_attention:
            used, why = False, "dp_attention"
        else:
            used, why = True, "draft_fb_memo"
        lean_draft.log_standalone_lean_decision(used, why)
        return used

    def _commit_in_verify_window(
        self,
        bucket: BucketState,
        rows: VerifyRows,
        draft_result: DraftResult,
        batch: ScheduleBatch | None = None,
    ):
        """SGLANG_TPU_DSV41_COMMIT_IN_VERIFY: a busy step whose accept fuses into
        commit's writer runs the verify and that writer as one program
        (commit_in_verify.window); any other step as before."""
        if not self._commit_in_verify:
            return super()._commit_in_verify_window(
                bucket, rows, draft_result, batch=batch
            )
        if (
            self._commit_in_verify_skip_unselected
            and bucket.state.seq_lens.shape[0] not in self._commit_in_verify_buckets
        ):
            # SGLANG_TPU_DSV41_COMMIT_IN_VERIFY_SKIP_UNSELECTED: no window, only
            # its count (commit_in_verify.window's selected=False).
            from sglang_tpu.models.deepseek_v41 import commit_in_verify

            commit_in_verify.count_unselected()
            return super()._commit_in_verify_window(
                bucket, rows, draft_result, batch=batch
            )
        return self._commit_in_verify_scope(bucket, rows, draft_result, batch=batch)

    @contextlib.contextmanager
    def _commit_in_verify_scope(
        self,
        bucket: BucketState,
        rows: VerifyRows,
        draft_result: DraftResult,
        batch: ScheduleBatch | None = None,
    ):
        from sglang_tpu.models.deepseek_v41 import commit_in_verify

        padded_bs = bucket.state.seq_lens.shape[0]
        label = f"bs{padded_bs}"
        if padded_bs not in self._commit_in_verify_buckets:
            with commit_in_verify.window(label, stand_ins=None, selected=False):
                yield
            return
        variant = self._fused_accept_variant_of(
            padded_bs=padded_bs,
            has_top_k=self._verify_logits_output_mode(bucket, draft_result, batch)
            is LogitsOutputMode.DISTRIBUTED_TOP_K,
            greedy=bucket.temperatures is None or bucket.top_ks is None,
        )
        ring = self._step_ring_rows(rows)
        stand_ins = None
        # Every condition below is shared by the TP group (bucket, batch kind,
        # static config, the verify count, the forms every rank kept).
        if variant is None:
            why = "accept_unfused"
        elif _host_drawn(variant):
            why = "host_draw"
        elif self._rank_check_due():
            why = "rank_check"
        elif ring is None:
            why = "ring_rows"
        else:
            stand_ins = commit_in_verify.stand_ins(variant, padded_bs)
            why = "form_unwarmed" if stand_ins is None else None
        with commit_in_verify.window(label, stand_ins=stand_ins, why=why) as win:
            if win is not None:
                self._plan_commit_writer(
                    win, bucket, ring, draft_result, variant, stand_ins
                )
            yield

    def _plan_commit_writer(
        self, win, bucket, ring, draft_result, variant, stand_ins
    ) -> None:
        """COMMIT_IN_VERIFY's planning pass: commit's own writer path over the
        stand-ins of the verify outputs it reads; the window keeps its compiled
        call (not launched) and ends the pass (commit_in_verify.Planned)."""
        from sglang_tpu.models.deepseek_v41 import commit_in_verify

        hidden, target, _ = stand_ins
        accept = self._pending_accept_on(variant, bucket, draft_result, target)
        win.begin_plan(rows=ring, accept=accept)
        use_memo = commit_in_verify.plan_memo_enabled()
        padded_bs = int(bucket.state.seq_lens.shape[0])
        if use_memo and win.try_memo_plan(variant, padded_bs):
            return
        try:
            with self._block_draft_worker.draft_context():
                self._write_fused_accept_draft_kv(
                    target_hidden=hidden, rows=ring, accept=accept
                )
        except commit_in_verify.Planned:
            if use_memo:
                win.record_plan_memo(variant, padded_bs)

    def _warmup_commit_in_verify(self) -> None:
        """SGLANG_TPU_DSV41_COMMIT_IN_VERIFY: per selected bucket and fused accept
        variant, compile the verify + writer program, run it once and check it
        bitwise against the separate programs (commit_in_verify.recorder). A form
        that fails on any TP rank is dropped on every rank; no form left turns
        the flag off (and uninstalls the router)."""
        from sglang_tpu.models.deepseek_v41 import commit_in_verify

        target_policy = self._compile_policy()
        draft_policy = self._block_draft_worker._compile_policy()
        target = _direct_program(target_policy)
        writer = draft_policy.kv_appender_program
        if target is None or writer is None:
            why = "no_direct_program"
        else:
            why = commit_in_verify.check_pair(target, writer)
        failed: set[str] = set()
        if why is None:
            commit_in_verify.register_program(target, role="target")
            commit_in_verify.register_program(
                writer, role="writer", scope=self._block_draft_worker.draft_context
            )
            commit_in_verify.install_router()
            self._commit_in_verify_buckets = frozenset(
                commit_in_verify.selected_buckets(self._bucket_sizes())
            )
            for variant, padded_bs in self._fused_accept_warm_set():
                if padded_bs not in self._commit_in_verify_buckets or _host_drawn(
                    variant
                ):
                    continue
                name = f"bs{padded_bs}/{variant}"
                if not self._warmup_commit_in_verify_form(
                    name, variant, padded_bs, target_policy
                ):
                    failed.add(name)
            failed |= self._commit_in_verify_failed_elsewhere(failed)
            commit_in_verify.forget(failed)
            if not commit_in_verify.warmed_names():
                why = "no_form_warmed"
                commit_in_verify.reset()
        self._commit_in_verify = why is None
        commit_in_verify.log_decision(
            self._commit_in_verify,
            why
            or f"forms={sorted(commit_in_verify.warmed_names())} dropped={sorted(failed)}",
        )

    def _warmup_commit_in_verify_form(
        self, name: str, variant: str, padded_bs: int, target_policy
    ) -> bool:
        """One fused form: the separate verify (probe), the separate writer on its
        outputs (as commit calls it, live rows so it writes), then the verify
        again, which compiles the fused program at its own call. False (logged)
        when it fails."""
        from sglang_tpu.models.deepseek_v41 import commit_in_verify

        field = commit_in_verify.target_field(variant)
        mode = (
            LogitsOutputMode.DISTRIBUTED_TOP_K
            if variant.endswith("_top_k")
            else LogitsOutputMode.FULL_VOCAB
        )

        def verify_warmup():
            return _wait(
                target_policy._run_one(
                    num_tokens=padded_bs * target_policy.draft_token_num,
                    bs=padded_bs,
                    mode=ForwardMode.TARGET_VERIFY,
                    logits_output_mode=mode,
                    capture_hidden_mode=CaptureHiddenMode.FULL,
                    spec_info=target_policy.make_verify_spec_info(),
                    batch_attrs=(
                        {"tpu_rows_in_trace": True}
                        if getattr(self, "_step_start_in_draft", False)
                        else None
                    ),
                )
            )

        start = time.perf_counter()
        try:
            with (
                _undeferred(),
                torch.no_grad(),
                commit_in_verify.recorder(name, field) as rec,
            ):
                verify_warmup()
                if rec.probe is None or rec.probe.out is None:
                    raise RuntimeError("the verify warmup reached no direct program")
                accept = self._commit_in_verify_warm_accept(
                    variant, padded_bs, getattr(rec.probe.out, field)
                )
                ring = self._commit_in_verify_warm_rows(padded_bs)
                _materialize_warm_args((accept, ring))
                with self._block_draft_worker.draft_context():
                    self._write_fused_accept_draft_kv(
                        target_hidden=getattr(
                            rec.probe.out, commit_in_verify.HIDDEN_FIELD
                        ),
                        rows=ring,
                        accept=accept,
                    )
                if rec.writer is None:
                    raise RuntimeError("the writer warmup reached no direct program")
                verify_warmup()
                rec.register(variant, padded_bs)
        except Exception as error:  # noqa: BLE001 - a failed form keeps the separate programs
            logger.warning(
                "[dsv41] site=commit_in_verify_warm form=%s used=False why=%s: %s",
                name,
                type(error).__name__,
                error,
            )
            return False
        logger.info(
            "[dsv41] site=commit_in_verify_warm form=%s used=True selfcheck=bitwise "
            "compile_s=%.1f total_s=%.1f wired=%s",
            name,
            rec.compile_s,
            time.perf_counter() - start,
            rec.wires_str(),
        )
        return True

    def _commit_in_verify_warm_accept(
        self, variant: str, padded_bs: int, target: torch.Tensor
    ) -> PendingAccept:
        """The fused accept's warm inputs (the writer warmup's) on ``target``, with
        every row live so the warmup writer commits rows and reads the hidden
        states it is checked on."""
        inputs = self._fused_accept_warm_inputs(variant, padded_bs)
        warm_target = inputs[0]
        if target.shape != warm_target.shape or target.dtype != warm_target.dtype:
            raise RuntimeError(
                f"the verify's {variant} target is {tuple(target.shape)} "
                f"{target.dtype}, the writer warmed {tuple(warm_target.shape)} "
                f"{warm_target.dtype}"
            )
        live_mask = torch.ones_like(inputs[-1])
        return PendingAccept(variant=variant, inputs=(target, *inputs[1:-1], live_mask))

    def _commit_in_verify_warm_rows(self, padded_bs: int) -> VerifyRows:
        """commit's draft ring rows at a bucket, as the writer warmup builds them
        (_verify_append_warm_rows)."""
        warm = self._block_draft_worker._compile_policy()._verify_append_warm_rows(
            padded_bs
        )
        return VerifyRows(
            positions=warm["positions"].view(padded_bs, -1),
            cache_locs=warm["cache_loc_2d"],
            flat_positions=warm["positions"],
            flat_cache_locs=warm["cache_loc"],
        )

    def _commit_in_verify_failed_elsewhere(self, failed: set[str]) -> set[str]:
        """The forms that failed on any rank of the TP group (all of them agree
        on the forms they keep: a fused and a separate launch must not meet)."""
        group = getattr(self, "_tp_group", None)
        if group is None or group.world_size <= 1:
            return set()
        gathered: list = [None] * group.world_size
        torch.distributed.all_gather_object(
            gathered, sorted(failed), group=group.cpu_group
        )
        return {name for names in gathered for name in names}

    def _warmup_device_draft_ring_rows(self) -> None:
        # getattr: init_cuda_graphs calls this on every worker, including doubles
        # without a draft worker; the flag-off path must not touch it.
        if not _device_draft_ring_rows(getattr(self, "_block_draft_worker", None)):
            return
        with torch.no_grad():
            for width, padded_bs in itertools.product(
                self.verify_widths(), self._bucket_sizes()
            ):
                # Four separate buffers, as serving's select_verify_rows gives
                # (no aliasing between the leaves).
                def zeros(*shape):
                    return torch.zeros(
                        shape, dtype=spec_int_dtype(), device=self.device
                    )

                rows = VerifyRows(
                    positions=zeros(padded_bs, width),
                    cache_locs=zeros(padded_bs, width),
                    flat_positions=zeros(padded_bs * width),
                    flat_cache_locs=zeros(padded_bs * width),
                )
                slots = torch.zeros((padded_bs,), dtype=torch.int64, device=self.device)
                _warm_op(draft_ring_rows, rows, slots, *_ring_constants())

    def _check_int32_limits(self) -> None:
        """EAGER_INT32_INPUTS: the largest value each int32 tensor holds fits
        (KV slots: the pool plus its reserved page; positions / seq lens: the
        context plus the window; token ids: the vocab). The KV pool exists only
        from init_cuda_graphs."""
        if self._spec_int_dtype != torch.int32:
            return
        runner = self.target_worker.model_runner
        check_int32_limits(
            kv_pool_tokens=runner.max_total_num_tokens + get_schedule().page_size,
            context_len_plus_window=runner.model_config.context_len
            + 2 * self.num_verify_rows,
            vocab_size=runner.model_config.vocab_size,
        )

    def _init_step_start_ring(self) -> None:
        """Decide (and log) whether the step-start op returns the draft ring rows:
        SPEC_DEVICE_DRAFT_RING_ROWS with a per-request draft ring, read once the
        draft KV pool exists (the scheduler allocates it after __init__). The
        COMMIT_IN_VERIFY condition on those rows is decided here for that reason."""
        if not self._step_start_rows:
            return
        self._step_start_ring = _device_draft_ring_rows(self._block_draft_worker)
        _log_step_start_rows(True, f"block_worker ring_rows={self._step_start_ring}")
        self._commit_in_verify = _commit_in_verify_ring_decision(self)

    def _step_start_args(
        self,
        verify_window_packed: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        bonus_tokens: torch.Tensor,
        live_mask: torch.Tensor,
        req_pool_indices: torch.Tensor,
        width: int | None = None,
    ) -> tuple:
        """select_step_rows_packed's positional arguments."""
        ring = self._step_start_ring
        return (
            verify_window_packed,
            seq_lens,
            self.num_verify_rows if width is None else width,
            bonus_tokens,
            live_mask,
            self._mask_token_id,
            self._draft_block_width,
            req_pool_indices if ring else None,
            _ring_constants() if ring else None,
        )

    def _select_step_start_rows(
        self,
        verify_window_packed: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        bonus_tokens: torch.Tensor,
        live_mask: torch.Tensor,
        req_pool_indices: torch.Tensor,
    ) -> StepStartRows:
        ring = self._step_start_ring
        return select_step_rows_packed(
            verify_window_packed,
            seq_lens,
            self.num_verify_rows,
            bonus_tokens,
            live_mask,
            self._mask_token_id,
            self._draft_block_width,
            req_pool_indices if ring else None,
            _ring_constants() if ring else None,
        )

    def _before_step_without_step_start(self) -> None:
        # RELAY_AT_STEP_START: no step-start op takes the held relay this step.
        if getattr(self, "_relay_at_step_start", False):
            if getattr(self, "_mixed_relay_at_step_start", False) and self.__dict__.pop(
                "_mixed_relay_track", False
            ):
                held = relay_pad.held_relay() is not None
                _count_mixed_relay("fallback" if held else "early")
            relay_pad.land_held()

    def _select_busy_step_start_rows(
        self,
        verify_window_packed: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        bonus_tokens: torch.Tensor,
        live_mask: torch.Tensor,
        req_pool_indices: torch.Tensor,
    ) -> StepStartRows:
        """The busy step's step-start op, with RELAY_AT_STEP_START's held relay
        (relay_step_rows_op) and / or STEP_START_ROW_FIELDS' draft and verify
        row fields (step_start_fields_op) in the same program."""
        if getattr(self, "_mixed_relay_at_step_start", False) and self.__dict__.pop(
            "_mixed_relay_track", False
        ):
            # A MIXED verify half that kept the held relay at the step's entry.
            return self._mixed_verify_step_start_rows(
                verify_window_packed,
                seq_lens,
                bonus_tokens=bonus_tokens,
                live_mask=live_mask,
                req_pool_indices=req_pool_indices,
            )
        if getattr(self, "_step_start_in_draft", False):
            # STEP_START_IN_DRAFT: no program here; the draft program runs it.
            deferred = self._deferred_step_start(
                verify_window_packed,
                seq_lens,
                bonus_tokens=bonus_tokens,
                live_mask=live_mask,
                req_pool_indices=req_pool_indices,
            )
            key = _carry_step_key(deferred.carry)
            if not self._step_start_in_draft_frozen:
                return deferred
            if key in self._step_start_in_draft_warm:
                _count_step_start_in_draft(True, deferred.relay is not None)
                return deferred
            # A carry form not compiled at startup (e.g. another held relay's
            # commit op or shares): this step takes the separate step-start op,
            # warmed as with the flag off. Host values only, so rank-identical.
            _log_step_start_in_draft_unwarmed(key)
            _count_step_start_in_draft(False, deferred.relay is not None)
        relay_flag = getattr(self, "_relay_at_step_start", False)
        fields_flag = getattr(self, "_step_start_row_fields", False)
        if not relay_flag and not fields_flag:
            return self._select_step_start_rows(
                verify_window_packed,
                seq_lens,
                bonus_tokens=bonus_tokens,
                live_mask=live_mask,
                req_pool_indices=req_pool_indices,
            )
        kwargs = dict(
            bonus_tokens=bonus_tokens,
            live_mask=live_mask,
            req_pool_indices=req_pool_indices,
        )
        relay = relay_pad.served_map() if relay_flag else None
        held = None if relay is None else relay.held()
        fields = (
            self._predicted_step_row_fields(seq_lens.shape[0]) if fields_flag else None
        )
        if held is None and fields is None:
            return self._select_step_start_rows(
                verify_window_packed, seq_lens, **kwargs
            )
        step_args = self._step_start_args(verify_window_packed, seq_lens, **kwargs)
        # Before any path (merged or apart): no host tensor reaches an op, and a
        # held relay stays held if one is offered.
        step_tensors = [t for t in step_args if isinstance(t, torch.Tensor)]
        if relay is not None:
            relay.require_device(*step_tensors)
        else:
            _require_device(self.device, step_tensors)
        if fields is not None:
            start = self._step_start_with_fields(relay, held, step_args, fields)
            if start is not None:
                return start
        if held is None:
            return self._select_step_start_rows(
                verify_window_packed, seq_lens, **kwargs
            )
        relay_args, shares, commit, mm_pad_shift = _share_held_relay(
            relay, held, step_args
        )
        op_args = (relay_args, shares, step_args)
        key = _relay_step_key(commit, mm_pad_shift, op_args)
        if self._relay_step_frozen and key not in self._relay_step_warm:
            # Not compiled at startup: the relay and the step-start op apart.
            _log_relay_at_step_start(False, f"unwarmed shares={shares}")
            self._relay_step_fell_back = True  # MIXED_RELAY_AT_STEP_START's count
            relay.land_held()
            return self._select_step_start_rows(
                verify_window_packed, seq_lens, **kwargs
            )
        op = relay_pad.relay_step_rows_op(commit, mm_pad_shift)
        start = relay.step_start_with_held(op, op_args)
        if not self._relay_step_frozen:
            self._relay_step_warm.add(key)
        _log_relay_at_step_start(True, f"step_start shares={shares}")
        return start

    def _mixed_verify_step_start_rows(self, verify_window_packed, seq_lens, **kwargs):
        """MIXED_RELAY_AT_STEP_START: the verify half's busy step-start op
        (_select_busy_step_start_rows), counted: ``merged`` (the op took the
        held relay), ``fallback`` (an unwarmed key: landed on its own, then the
        plain op) or ``early`` (a reader since the step's entry landed it)."""
        if relay_pad.held_relay() is None:
            _count_mixed_relay("early")
            return self._select_busy_step_start_rows(
                verify_window_packed, seq_lens, **kwargs
            )
        self._relay_step_fell_back = False
        start = self._select_busy_step_start_rows(
            verify_window_packed, seq_lens, **kwargs
        )
        _count_mixed_relay("fallback" if self._relay_step_fell_back else "merged")
        return start

    def _deferred_step_start(
        self,
        verify_window_packed: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        bonus_tokens: torch.Tensor,
        live_mask: torch.Tensor,
        req_pool_indices: torch.Tensor,
    ) -> DeferredStepStart:
        """STEP_START_IN_DRAFT: the step-start op's inputs for the draft program
        (the held relay's, deduplicated against the step-start's, if one is held;
        left held until the draft launch has taken them). Its ``rows`` is None:
        step() takes the rows from the draft program's outputs."""
        step_args = self._step_start_args(
            verify_window_packed,
            seq_lens,
            bonus_tokens=bonus_tokens,
            live_mask=live_mask,
            req_pool_indices=req_pool_indices,
        )
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.envs import host3_fast_enabled, host_ceiling_cut_flag

        slot_carry_cut = host3_fast_enabled() or host_ceiling_cut_flag(
            tpu_envs.SGLANG_TPU_DSV41_HOST_CUT_SLOT_CARRY
        )
        use_step_carry = self._carry_memo or slot_carry_cut
        carry = _carry_tuple
        if use_step_carry:
            # SGLANG_TPU_DSV41_STEP_START_CARRY_MEMO / Cut #2: the same tuple, split once.
            from sglang_tpu.models.deepseek_v41 import draft_step_start

            carry = draft_step_start.step_carry
        if not slot_carry_cut:
            _require_device(
                self.device, [t for t in step_args if isinstance(t, torch.Tensor)]
            )
        relay = relay_pad.served_map() if self._relay_at_step_start else None
        held = None if relay is None else relay.held()
        if held is None:
            built = carry(None, None, "", step_args)
            if slot_carry_cut:
                _require_device(self.device, built.base.step_tensors)
            return DeferredStepStart(built, relay=None)
        relay_args, shares, commit, mm_pad_shift = _share_held_relay(
            relay, held, step_args
        )
        if slot_carry_cut:
            built = carry(relay_args, (commit, mm_pad_shift), shares, step_args)
            _require_device(self.device, built.base.step_tensors)
            relay.require_device(*built.base.relay_tensors)
            return DeferredStepStart(built, relay=relay)
        relay.require_device(
            *(
                t
                for t in torch.utils._pytree.tree_leaves(relay_args)
                if isinstance(t, torch.Tensor)
            )
        )
        return DeferredStepStart(
            carry(relay_args, (commit, mm_pad_shift), shares, step_args), relay=relay
        )

    def _warmup_step_start_in_draft(self) -> None:
        """STEP_START_IN_DRAFT: compile, per bucket, the carried draft program
        (without and, with RELAY_AT_STEP_START, with a held relay, in serving's
        argument forms) and the verify program building its rows in its trace
        (every served logits mode), and keep each bucket's draft placeholders.
        Compiled, not run (the policies' warmup calls)."""
        draft_policy = self._block_draft_worker._compile_policy()
        target_policy = self._compile_policy()
        width = self._draft_block_width
        warmed = 0
        pending: list = []
        with _undeferred():
            for padded_bs in self._bucket_sizes():
                plain = self._plain_step_start_warm_args(padded_bs)
                template = spec_ops.select_step_rows_packed.__wrapped__(*plain)
                self._remember_draft_placeholders(padded_bs, width, template)
                carries = [(None, None, "", plain)]
                if getattr(self, "_relay_at_step_start", False):
                    held, step_args = self._held_step_start_warm_args(padded_bs)
                    relay_args, shares, commit, mm_pad_shift = _share_held_relay(
                        self._relay_warmup_map(), held, step_args
                    )
                    carries.append(
                        (relay_args, (commit, mm_pad_shift), shares, step_args)
                    )
                for carry in carries:
                    _materialize_warm_args(carry)
                    self._step_start_in_draft_warm.add(_carry_step_key(carry))
                    pending.append(
                        draft_policy._run_one(
                            num_tokens=padded_bs * width,
                            bs=padded_bs,
                            mode=ForwardMode.TARGET_VERIFY,
                            capture_hidden_mode=CaptureHiddenMode.NULL,
                            spec_info=make_draft_block_spec_info(
                                draft_token_num=width, device=self.device
                            ),
                            attn_backend=self._draft_runner.attn_backend,
                            batch_attrs={"tpu_step_start": carry},
                        )
                    )
                    warmed += 1
                for mode in target_policy.target_verify_logits_output_modes():
                    pending.append(
                        target_policy._run_one(
                            num_tokens=padded_bs * target_policy.draft_token_num,
                            bs=padded_bs,
                            mode=ForwardMode.TARGET_VERIFY,
                            logits_output_mode=mode,
                            capture_hidden_mode=CaptureHiddenMode.FULL,
                            spec_info=target_policy.make_verify_spec_info(),
                            batch_attrs={"tpu_rows_in_trace": True},
                        )
                    )
                    warmed += 1
        for call in pending:
            if isinstance(call, PendingCall):
                call.wait()
        _log_step_start_in_draft_warm(warmed)

    def _draft_block_placeholders(self, padded_bs: int, width: int):
        """STEP_START_IN_DRAFT: per-bucket DraftBlockInputs of the step-start op's
        output forms (zeros, allocated once at warmup): the carried draft batch's
        fields, which its program replaces with the in-graph step-start's."""
        cache = self.__dict__.setdefault("_draft_placeholders", {})
        inputs = cache.get((padded_bs, width))
        if inputs is None:
            raise RuntimeError(
                f"STEP_START_IN_DRAFT: no draft placeholders for bucket {padded_bs} "
                "(not warmed at startup)"
            )
        return inputs

    def _remember_draft_placeholders(self, padded_bs: int, width: int, start) -> None:
        """Keep zeros of a step-start op output's draft inputs as this bucket's
        placeholders (shape, dtype and device only)."""
        cache = self.__dict__.setdefault("_draft_placeholders", {})
        if (padded_bs, width) not in cache:
            cache[(padded_bs, width)] = tree_map(torch.zeros_like, start.draft_inputs)

    def _land_draft_step_start(self, logits_output) -> None:
        """STEP_START_IN_DRAFT, after the carried draft launch: the step-start
        outputs the draft program returned become this step's (self._step_start:
        the rows verify and commit take), and a relay it ran is taken from the
        held slot exactly once, its history and buffers rebound from the outputs
        (as relay_pad.step_start_with_held does)."""
        from sglang_tpu.models.deepseek_v41 import draft_verify_tokens

        deferred = self._step_start
        out = draft_verify_tokens.step_start_of(logits_output)
        if out is None:
            raise RuntimeError(
                "STEP_START_IN_DRAFT: the carried draft returned no step-start outputs"
            )
        relayed, start = out
        if (relayed is None) != (deferred.relay is None):
            raise RuntimeError(
                "STEP_START_IN_DRAFT: relay outputs do not match the carry"
            )
        if relayed is not None:
            if deferred.relay.held() is None:
                # Something landed the held relay between the step start and the
                # draft launch: the draft ran it again on its pre-landing inputs.
                raise RuntimeError(
                    "STEP_START_IN_DRAFT: the carried relay was landed before the "
                    "draft launch"
                )
            owner = deferred.relay._take_held().history_owner
            history, seq_buf, tok_buf = relayed
            owner.history = history
            deferred.relay.new_seq_lens_buf = seq_buf
            deferred.relay.output_tokens_buf = tok_buf
        self._step_start = start

    def _predicted_step_row_fields(self, padded_bs: int) -> tuple | None:
        """STEP_START_ROW_FIELDS: ((buffers, layout) of the draft forward, the
        same of the verify forward) as each backend last served them at this
        bucket, or None if either has none (a fresh layout)."""
        backend = sys.modules.get(_DSV41_BACKEND)
        if backend is None:
            return None
        draft = backend.predict_row_fields(
            self._draft_runner.attn_backend, padded_bs * self._draft_block_width
        )
        if draft is None:
            return None
        verify = backend.predict_row_fields(
            self.target_worker.model_runner.attn_backend,
            padded_bs * self.num_verify_rows,
        )
        return None if verify is None else (draft, verify)

    def _step_start_fields_args(self, relay, held, step_args, fields) -> tuple:
        """(op, key, op_args) of step_start_fields_op for this step."""
        backend = sys.modules[_DSV41_BACKEND]
        if held is not None:
            relay_args, shares, commit, mm_pad_shift = _share_held_relay(
                relay, held, step_args
            )
            relay_fn = relay_pad.decode_relay_op(commit, mm_pad_shift).__wrapped__
        else:
            relay_args, shares, relay_fn = None, "", None
        op_args = (relay_args, shares, step_args, *fields)
        op = spec_ops.step_start_fields_op(relay_fn, backend._row_fields_tensors)
        return op, _relay_step_key(relay_fn, 0, op_args), op_args

    def _step_start_with_fields(self, relay, held, step_args, fields):
        """STEP_START_ROW_FIELDS: the step-start op (with the held relay, if
        any) also computes both forwards' row fields and offers them to the
        backends; None (the caller runs the op without them) for a
        specialization warmup did not compile."""
        op, key, op_args = self._step_start_fields_args(relay, held, step_args, fields)
        if self._step_fields_frozen and key not in self._step_fields_warm:
            _log_step_start_row_fields(False, "unwarmed")
            return None
        _require_device(
            self.device,
            [t for t in tree_flatten(op_args)[0] if isinstance(t, torch.Tensor)],
        )
        if held is not None:
            start, draft_out, verify_out = relay.step_start_with_held(op, op_args)
        else:
            _, start, draft_out, verify_out = op(*op_args)
        if not self._step_fields_frozen:
            self._step_fields_warm.add(key)
        backend = sys.modules[_DSV41_BACKEND]
        (draft_buffers, draft_layout), (verify_buffers, verify_layout) = fields
        block, rows = start.draft_inputs, start.rows
        backend.offer_row_fields(
            self._draft_runner.attn_backend,
            block.positions,
            block.cache_locs,
            draft_buffers,
            draft_layout,
            draft_out,
        )
        backend.offer_row_fields(
            self.target_worker.model_runner.attn_backend,
            rows.flat_positions,
            rows.flat_cache_locs,
            verify_buffers,
            verify_layout,
            verify_out,
        )
        _log_step_start_row_fields(True, f"step_start relay={held is not None}")
        return start

    def _warmup_step_start_row_fields(self) -> None:
        """STEP_START_ROW_FIELDS: compile step_start_fields_op per bucket for
        every draft x verify row-field form the backends served at startup (their
        precompile), without and (RELAY_AT_STEP_START) with the held relay, in
        serving's forms; record the keys. Compiled, not run."""
        backend = sys.modules.get(_DSV41_BACKEND)
        with _undeferred():
            warmed = self._warmup_step_start_row_fields_body(backend)
        self._step_fields_warmed = warmed > 0
        _log_step_start_row_fields(warmed > 0, f"warmed={warmed}")

    def _warmup_step_start_row_fields_body(self, backend) -> int:
        warmed = 0
        for padded_bs in self._bucket_sizes() if backend is not None else ():
            draft_forms = backend.row_fields_forms(
                self._draft_runner.attn_backend, padded_bs * self._draft_block_width
            )
            verify_forms = backend.row_fields_forms(
                self.target_worker.model_runner.attn_backend,
                padded_bs * self.num_verify_rows,
            )
            for draft_form, verify_form in itertools.product(draft_forms, verify_forms):
                fields = tuple(
                    (
                        tuple(
                            torch.zeros(shape, dtype=dtype, device=device)
                            for shape, dtype, device in buffer_forms
                        ),
                        layout,
                    )
                    for buffer_forms, layout in (draft_form, verify_form)
                )
                forms = [(None, self._plain_step_start_warm_args(padded_bs))]
                if getattr(self, "_relay_at_step_start", False):
                    held, step_args = self._held_step_start_warm_args(padded_bs)
                    forms.append((held, step_args))
                for held, step_args in forms:
                    op, key, op_args = self._step_start_fields_args(
                        self._relay_warmup_map() if held is not None else None,
                        held,
                        step_args,
                        fields,
                    )
                    _materialize_warm_args(op_args)
                    _warm_op(op, *op_args)
                    self._step_fields_warm.add(key)
                    warmed += 1
        return warmed

    def _plain_step_start_warm_args(self, padded_bs: int) -> tuple:
        """select_step_rows_packed's arguments as a step with no held relay
        passes them (separate buffers)."""

        def zeros(*shape, dtype=None):
            dtype = spec_int_dtype() if dtype is None else dtype
            return torch.zeros(shape, dtype=dtype, device=self.device)

        return self._step_start_args(
            zeros(padded_bs, 2 * self.verify_window_rows + 1),
            zeros(padded_bs),
            bonus_tokens=zeros(padded_bs),
            live_mask=torch.ones((padded_bs,), dtype=torch.bool, device=self.device),
            req_pool_indices=zeros(padded_bs, dtype=torch.int64),
        )

    def _held_step_start_warm_args(self, padded_bs: int, width: int | None = None):
        """(held relay tuple, step-start args) of a steady busy step: its carried
        seq lens, bonus tokens and pool rows are the held step's own accept
        outputs and rows (shared by identity)."""
        ngram = self.target_worker.model_runner.ngram_embedding_manager
        relay = self._relay_warmup_map()
        accept = self._warmup_accept(padded_bs, self.num_verify_rows)
        rows = self._device_zeros(padded_bs)
        held = _held_relay_step(
            ngram.engram_hasher,
            prev_bonus_tokens=self._device_int_zeros(padded_bs),
            accept=accept,
            req_pool_indices=rows,
            index=relay.write_index(torch.ones((1,), dtype=torch.int64), padded_bs),
        )
        step_args = self._step_start_args(
            torch.zeros(
                (padded_bs, 2 * self.verify_window_rows + 1),
                dtype=spec_int_dtype(),
                device=self.device,
            ),
            accept.next_seq_lens,
            bonus_tokens=accept.bonus_tokens,
            live_mask=torch.ones((padded_bs,), dtype=torch.bool, device=self.device),
            req_pool_indices=rows,
            width=width,
        )
        return held, step_args

    def _warmup_step_start_rows(self, padded_bs: int, width: int) -> None:
        # The busy step's and the idle builder's forms: window, lengths and bonus
        # in the carried dtype (spec_int_dtype), int64 pool rows (separate
        # buffers), a bool live mask.
        def zeros(*shape, dtype=None):
            dtype = spec_int_dtype() if dtype is None else dtype
            return torch.zeros(shape, dtype=dtype, device=self.device)

        ring = self._step_start_ring
        _warm_op(
            select_step_rows_packed,
            zeros(padded_bs, 2 * self.verify_window_rows + 1),
            zeros(padded_bs),
            width,
            zeros(padded_bs),
            torch.ones((padded_bs,), dtype=torch.bool, device=self.device),
            self._mask_token_id,
            self._draft_block_width,
            zeros(padded_bs, dtype=torch.int64) if ring else None,
            _ring_constants() if ring else None,
        )
        if getattr(self, "_relay_at_step_start", False):
            self._warmup_relay_step_start(padded_bs, width)

    def _warmup_relay_step_start(self, padded_bs: int, width: int) -> None:
        """RELAY_AT_STEP_START: compile the held relay + step-start op at
        padded_bs x width in a steady busy step's form (its carried seq lens,
        bonus tokens and pool rows are the held step's own accept outputs and
        rows, shared by identity) and record its key; serving takes only
        recorded keys. Compiled, not run."""
        relay = self._relay_warmup_map()
        held, step_args = self._held_step_start_warm_args(padded_bs, width)
        relay_args, shares, commit, mm_pad_shift = _share_held_relay(
            relay, held, step_args
        )
        op_args = (relay_args, shares, step_args)
        _materialize_warm_args(op_args)
        _warm_op(relay_pad.relay_step_rows_op(commit, mm_pad_shift), *op_args)
        self._relay_step_warm.add(_relay_step_key(commit, mm_pad_shift, op_args))

    def _warmup_fused_accept_writer(self) -> None:
        """SGLANG_TPU_DSV41_ACCEPT_IN_WRITER: the draft KV writer's fused-accept
        forms, exactly the predicate's warm set (_fused_accept_warm_set). The
        packed writer form stays warmed (draft precompile) for idle steps and
        the accepts that do not fuse. Warm args as serving's
        (spec_ops.fused_accept_warm_args, the worker's own forced-correct and
        verify-cap tensors), built undeferred and materialised before the
        precompile (_materialize_warm_args)."""
        if get_disagg().disaggregation_mode == "prefill":
            return  # a PD prefill server never verifies
        forms = self._fused_accept_warm_set()
        if not forms:
            # Enabled, but no accept this server runs fuses (e.g. fixed-token
            # simulation, or SIM_ACCEPT_COMPILED off): serving keeps the op.
            logger.info("[dsv41] site=accept_in_writer warmed=0 forms=[]")
            return
        with torch.no_grad(), _undeferred():
            with self._block_draft_worker.draft_context():
                # Built per form inside the precompile loop, so only one bucket's
                # warm logits ([pbs * W, vocab] float32) is live at a time.
                self._block_draft_worker._compile_policy().precompile_draft_append_kv_fused_accept(
                    forms,
                    self._fused_accept_warm_inputs,
                    materialize=_materialize_warm_args,
                )
        logger.info(
            "[dsv41] site=accept_in_writer warmed=%d forms=%s",
            len(forms),
            forms,
        )

    def _warmup_tail_writer(self) -> None:
        """SGLANG_TPU_DSV41_WRITER_IN_TAIL: the target verify's tail+writer forms,
        one per (variant, bucket) of the fused writer's warm set
        (_fused_accept_warm_set): a TARGET_VERIFY warmup (the policy's _run_one,
        as its precompile runs it) with a pending carry built from the fused
        writer's own warm inputs (fused_accept_warm_args, the draft policy's
        verify warm rows). Then the set is frozen (_tail_writer_warm): a form
        outside it takes the separate writer instead of compiling while serving."""
        from sglang_tpu.compilation.warmup_queue import current_warmup_queue
        from sglang_tpu.models.deepseek_v41 import tail_writer

        target_runner = self.target_worker.model_runner
        if get_disagg().disaggregation_mode == "prefill" or not tail_writer.ready(
            target_runner
        ):
            self._tail_writer_warm_set = frozenset()
            logger.info("[dsv41] site=writer_in_tail warmed=0 (no tail+writer program)")
            return
        forms = self._fused_accept_warm_set()
        policy = target_runner.compile_policy
        draft_policy = self._block_draft_worker._compile_policy()
        # The tail+writer program was built before the draft policy installed: what
        # it baked of the draft must be what that policy registers now.
        baked_extras, baked_pool = target_runner._tail_writer_draft_baked
        missing = set(draft_policy.get_model_extra_tensor_attrs()) - baked_extras
        if missing or draft_policy.get_direct_compile_kv_pool() is not baked_pool:
            raise RuntimeError(
                "WRITER_IN_TAIL: the tail+writer program's draft tensors differ from "
                f"the draft policy's (extra attrs missing: {sorted(missing)}, pool "
                f"same: {draft_policy.get_direct_compile_kv_pool() is baked_pool})"
            )
        warmed = set()
        with torch.no_grad(), _undeferred():
            for variant, pbs in forms:
                # The draw parameters for sim_dev_* forms, as serving's carry.
                accept = self._fused_accept_warm_inputs(variant, pbs)
                rows = draft_policy._verify_append_warm_rows(pbs)
                # Serving's carry always has 2-D rows (VerifyRows.cache_locs).
                assert rows["cache_loc_2d"] is not None, "warm rows lack 2-D cache locs"
                carry = tail_writer.TailWriterCarry(
                    variant=variant,
                    accept_rest=tuple(accept[1:]),  # the verify output is the target
                    positions=rows["positions"],
                    cache_loc=rows["cache_loc"],
                    cache_loc_2d=rows["cache_loc_2d"],
                )
                mode = (
                    LogitsOutputMode.DISTRIBUTED_TOP_K
                    if variant.endswith("_top_k")
                    else LogitsOutputMode.FULL_VOCAB
                )
                tail_writer.set_pending(carry)
                try:
                    pending = policy._run_one(
                        num_tokens=pbs * policy.draft_token_num,
                        bs=pbs,
                        mode=ForwardMode.TARGET_VERIFY,
                        logits_output_mode=mode,
                        capture_hidden_mode=CaptureHiddenMode.FULL,
                        spec_info=policy.make_verify_spec_info(),
                    )
                    if pending is not None:
                        # Joined with the global warmups (after the shared SPMD
                        # compile), or at once without a warmup scope.
                        queue = current_warmup_queue()
                        if queue is None:
                            pending.wait()
                        else:
                            queue.calls.append(pending)
                finally:
                    tail_writer.take_pending()
                warmed.add((variant, pbs))
                # The no-commit carry's all-padding live mask for this bucket, built
                # here so no idle / non-committing step runs an eager op at serving
                # time (a zeros_like would otherwise compile on idle DP ranks).
                self._tail_writer_no_rows(
                    torch.zeros((pbs,), dtype=torch.bool, device=self.device)
                )
        self._tail_writer_warm_set = frozenset(warmed)
        logger.info(
            "[dsv41] site=writer_in_tail warmed=%d forms=%s",
            len(warmed),
            sorted(warmed, key=lambda f: (f[1], f[0])),
        )

    def _fused_accept_warm_inputs(
        self, variant: str, pbs: int
    ) -> tuple[torch.Tensor, ...]:
        """A fused accept form's warm inputs, as serving's (fused_accept_warm_args
        with the worker's forced-correct, draw-parameter and verify-cap tensors)."""
        return fused_accept_warm_args(
            variant,
            pbs=pbs,
            width=self.num_verify_rows,
            vocab_size=self.target_worker.model_runner.model_config.vocab_size,
            device=self.device,
            forced_correct=(
                self._sim_draw_params
                if variant.startswith("sim_dev_")
                else self._simulated_correct.get((pbs, 0))
            ),
            num_verify_drafts=self._all_drafts[pbs],
            top_k_width=self._top_k_ids_width(),
        )

    def _draft_swa_candidates(
        self, verify_input: TpuSpecVerifyInput
    ) -> torch.Tensor | None:
        """Host [bs, 2 * capacity] int64 draft SWA slots of the verify candidate
        window, or None when the draft writes the target's slots."""
        # The window starts at the host committed base; select_verify_rows picks the
        # active rows on device, where seq_lens may lead the host by one commit.
        ring_pool = self._block_draft_worker.swa_ring_pool
        if ring_pool is not None:
            bs = verify_input.seq_lens_cpu.shape[0]
            offsets = torch.arange(2 * self.verify_window_rows, dtype=torch.int64)
            return ring_pool.swa_ring_rows(
                slots=verify_input.req_pool_indices_cpu[:bs, None],
                positions=verify_input.seq_lens_cpu.to(torch.int64)[:, None] + offsets,
            )
        full_to_swa = self._block_draft_worker.full_to_swa
        if full_to_swa is None:
            return None
        return full_to_swa[verify_input.verify_cache_candidates_cpu].to(torch.int64)

    def extend(
        self, batch: ScheduleBatch, *, pp_proxy_tensors: PPProxyTensors | None
    ) -> GenerationBatchResult:
        if getattr(self, "_relay_at_step_start", False):
            # A MIXED step's prompt half (SGLANG_TPU_DSV41_RELAY_PAD_MIXED): its
            # verify half may have held its relay (the Engram commit and both
            # scatters), and this extend reads the history and stores the relay
            # buffers, so it lands first. A plain extend holds nothing here
            # (forward_batch_generation landed any): a no-op.
            relay_pad.land_held()
        # SGLANG_TPU_DSV41_SHARED_EXTEND_POSITIONS:
        # the target forward (only) offers its positions to the draft-KV write.
        # SGLANG_TPU_DSV41_MID_PROMPT_SAMPLE_SKIP: a mid-prompt chunk's sample.
        with (
            self.target_draws(),
            extend_host_cuts.mid_prompt_extend(batch),
            extend_host_cuts.extend_positions_window(),
        ):
            result = self.target_worker.forward_batch_generation(
                batch,
                capture_hidden_mode=CaptureHiddenMode.FULL,
                pp_proxy_tensors=pp_proxy_tensors,
            )
        relayed = False
        relayed_seq_lens = None
        if self._relay_pad:
            tp_draws = getattr(self, "_tp_target_draws", False)
            digest = getattr(self, "_extend_digest", None)
            synced = self._sync_target_tokens_at_cap(result.next_token_ids)
            if batch.reqs:
                # The carried dtype at the cap (int64, int32 with
                # EAGER_INT32_INPUTS): the relay and the bonus tokens then never
                # cast the tokens at the live request count. An idle extend
                # relays nothing: no cast (its launches stay flag off's).
                synced = synced.to(self._spec_int_dtype)
                if tp_draws:
                    # TP-deterministic draws (the TP8 layout): the draw tail,
                    # fold, pad and cast end here as one program, as
                    # _warm_tp_extend_draw warms them.
                    self._submit_tp_extend(synced, digest)
                # The cap tokens' relay: one compiled op (scatter_bucket_rows).
                relayed_seq_lens = self._relay_extend(batch, synced)
                relayed = relayed_seq_lens is not None
            result.next_token_ids = synced[: result.next_token_ids.shape[0]]
        else:
            result.next_token_ids = self.sync_target_tokens(result.next_token_ids)
        # Sampling ran at the batch bucket; the scheduler takes live rows.
        extend_tail = synced if self._relay_pad else result.next_token_ids
        result.next_token_ids = result.next_token_ids[: batch.seq_lens.shape[0]]
        logits_output = result.logits_output
        target_hidden = logits_output.hidden_states
        if target_hidden is None:
            raise RuntimeError("Block-draft extend requires target hidden capture.")
        assert logits_output.hidden_states_token_indices is None
        # SGLANG_TPU_DSV41_FOLDED_ROWS_IN_WRITER: a folded replay extend's row
        # index (hooks.drop_tpu_dsv41_folded_rows), forwarded only when set.
        row_index = getattr(logits_output, "hidden_states_row_index", None)
        extra = {} if row_index is None else {"row_index": row_index}
        kv_fence_tail = self._maybe_skip_extend_draft_kv(batch, extend_tail)
        if kv_fence_tail is None:
            kv_fence_tail = self._write_extend_draft_kv(batch, target_hidden, **extra)
        logits_output.hidden_states = None
        if row_index is not None:
            logits_output.hidden_states_row_index = None
        if not batch.reqs:
            return self._idle_extend_result(result)
        result = self._extend_result(
            batch,
            result,
            kv_fence_tail,
            # The relay's int32 lengths are the ones the scheduler publishes, so
            # its store skips them (an int64 batch.seq_lens would be cast first).
            relayed_seq_lens=(
                relayed_seq_lens if self._spec_int_dtype == torch.int32 else None
            ),
        )
        if relayed:
            relay_pad.served_map().mark_written(
                live_seq_lens=result.new_seq_lens,
                live_bonus=result.next_draft_input.bonus_tokens,
            )
        return result

    def _relay_extend(
        self, batch: ScheduleBatch, synced: torch.Tensor
    ) -> torch.Tensor | None:
        """Relay pad: scatter the extend's relay at the extend cap rows (the synced
        tokens as sampled, the seq lens from their host mirror: the values the
        scheduler uploaded) in one compiled op. Returns the live rows of the
        uploaded seq lens, or None for a batch without consistent host rows: it
        keeps the live relay."""
        rows = synced.shape[0]
        host = _host_seq_lens(batch)
        rpi = batch.req_pool_indices_cpu
        if (
            host is None
            or not isinstance(rpi, torch.Tensor)
            or rpi.device.type != "cpu"
            or rpi.shape[0] < host.shape[0]
            or rows != self._compile_policy()._extend_compile_cap()
            or host.shape[0] > rows
        ):
            _log_extend_relay_fallback()
            return None
        live_rows = host.shape[0]
        relay = relay_pad.served_map()
        padded_seq_lens = torch.zeros((rows,), dtype=self._spec_int_dtype)
        padded_seq_lens[:live_rows] = host
        seq_lens = padded_seq_lens.to(self.device, non_blocking=True)
        relay.scatter_bucket(relay.write_index(rpi[:live_rows], rows), seq_lens, synced)
        return seq_lens[:live_rows]

    def _write_extend_draft_kv(
        self,
        batch: ScheduleBatch,
        target_hidden: torch.Tensor,
        *,
        row_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Inject an extend's [token bucket, F] target hidden into the draft
        context KV; returns the kv_fence_tail. ``batch`` without requests: all
        rows are padding (a DP rank without prompts). ``row_index``
        (SGLANG_TPU_DSV41_FOLDED_ROWS_IN_WRITER): the rows of ``target_hidden``
        to write, in order; the compiled writer gathers them."""
        # finalize keeps HOST_PADDED hidden at the token bucket; pad the host rows to
        # match and upload once. Padded rows write slot 0, like the target forward.
        padded_rows = target_hidden.shape[0]
        shared = None
        share_host = False
        if not batch.reqs:
            # A DP-attention rank without prompts (DP padding relabels its batch)
            # still issues the draft KV write; all its rows are padding.
            extend_host_cuts.drop_extend_positions()
            compile_policy = self.target_worker.model_runner.compile_policy
            assert isinstance(compile_policy, DecoderTpuCompilePolicy)
            positions_cpu = torch.zeros((padded_rows,), dtype=torch.int64)
            # The writer was warmed with the allocator's dtype; idle batches carry int64.
            cache_loc_cpu = torch.zeros(
                (padded_rows,), dtype=compile_policy.live_cache_loc_dtype()
            )
        else:
            shared = (
                extend_host_cuts.take_extend_positions(batch, padded_rows, self.device)
                if extend_host_cuts.positions_cuts_on()
                else None
            )
            share_host = (
                shared is not None and extend_host_cuts.shared_extend_positions_on()
            )
            if share_host:
                # The live rows of the forward's uploaded host positions: the
                # values prompt_positions builds (extend_host_cuts).
                positions_cpu = shared.host[: sum(batch.extend_lens)]
            else:
                positions_cpu = prompt_positions(
                    prefix_lens=batch.prefix_lens, extend_lens=batch.extend_lens
                )
            cache_loc_cpu = batch.out_cache_loc
            assert cache_loc_cpu.device.type == "cpu", cache_loc_cpu.device
            ring_pool = self._block_draft_worker.swa_ring_pool
            full_to_swa = self._block_draft_worker.full_to_swa
            if ring_pool is not None:
                assert not self.ships_pd_hidden, "PD does not serve a draft SWA ring"
                from sglang_tpu.envs import extend_host_fast_enabled

                fast_skip = None
                if extend_host_fast_enabled():
                    fast_skip = self._try_skip_all_extend_ring_rows(
                        batch, positions_cpu, ring_pool=ring_pool
                    )
                if fast_skip is not None:
                    cache_loc_cpu = fast_skip
                else:
                    cache_loc_cpu = _extend_ring_rows(
                        ring_pool=ring_pool, batch=batch, positions=positions_cpu
                    )
                    cache_loc_cpu = self._skip_rows_below_decoder_replay(
                        batch, positions_cpu, cache_loc_cpu
                    ).to(batch.out_cache_loc.dtype)
            elif full_to_swa is not None and not self.ships_pd_hidden:
                cache_loc_cpu = full_to_swa[cache_loc_cpu].to(cache_loc_cpu.dtype)
        # The forward's padded host positions when shared: pad_rows of the
        # live rows gives the same values.
        positions = (
            shared.host if share_host else pad_rows(positions_cpu, padded_rows)
        ).to(self.device, non_blocking=True)
        if shared is not None:
            extend_host_cuts.note_positions_used(host=share_host)
        cache_loc = pad_rows(cache_loc_cpu, padded_rows).to(
            self.device, non_blocking=True
        )
        # Must inject before returning: the scheduler may update radix afterward,
        # invalidating out_cache_loc.
        if self.ships_pd_hidden:
            if row_index is not None:
                # The PD path ships gathered rows (the hook's flag-off gather).
                target_hidden = target_hidden[row_index]
            # The decode projects these rows into its draft KV.
            return self.write_pd_hidden(batch, target_hidden)
        extra = {} if row_index is None else {"row_index": row_index}
        with self._block_draft_worker.draft_context():
            return self._block_draft_worker.write_draft_kv(
                target_hidden=target_hidden,
                positions=positions,
                cache_loc=cache_loc,
                **extra,
            )

    def _extend_result(
        self,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
        kv_fence_tail: torch.Tensor,
        *,
        relayed_seq_lens: torch.Tensor | None = None,
    ) -> GenerationBatchResult:
        """An extend's result: root := the sampled token, after the draft KV write."""
        next_state = SpecState(
            bonus_tokens=result.next_token_ids,
            seq_lens=batch.seq_lens if relayed_seq_lens is None else relayed_seq_lens,
            req_pool_indices=batch.req_pool_indices,
        )
        result.new_seq_lens = next_state.seq_lens
        next_draft_input = self.state_to_spec_info(next_state)
        next_draft_input.kv_fence_tail = kv_fence_tail
        result.next_draft_input = next_draft_input
        return result

    def _maybe_skip_extend_draft_kv(
        self,
        batch: ScheduleBatch,
        extend_tail: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """SGLANG_TPU_DSV41_DRAFT_EXTEND_KV_SKIP_OLD: skip launching the draft
        KV writer when every extend row is outside the per-request draft SWA
        ring window (``scheduled_decoder_plan`` keeps 0 rows, or an idle extend
        has no requests). Every record would be ``-1`` or ``0 < page_size``, so
        the writer writes zero bytes to the draft ring. Preserves host
        ``swa_valid_from`` resets for newly placed requests and returns a small
        base tensor produced after the target forward as ``kv_fence_tail``."""
        from sglang_tpu.envs import envs as tpu_envs

        if (
            not tpu_envs.SGLANG_TPU_DSV41_DRAFT_EXTEND_KV_SKIP_OLD.get()
            or self.ships_pd_hidden
            or extend_tail is None
            or batch.forward_mode != ForwardMode.EXTEND
            or getattr(self, "_dp_attention", False)
        ):
            return None
        # Audit Fix 4: guard against Attention DP > 1 so DP ranks with differing
        # batch.reqs / plan.num_rows can never diverge across any draft-KV collective.
        try:
            if get_parallel().attn_dp_size != 1:
                return None
        except (ValueError, RuntimeError):
            pass
        ring_pool = self._block_draft_worker.swa_ring_pool
        if ring_pool is None:
            return None
        if batch.reqs:
            backend = self.target_worker.model_runner.attn_backend
            if not getattr(backend, "decoder_replay", False):
                return None
            from sglang_tpu.models.deepseek_v41.decoder_replay import (
                DECODER_REPLAY_WINDOW,
                scheduled_decoder_plan,
            )

            draft_swa_window = getattr(ring_pool, "sliding_window_size", None)
            if draft_swa_window is None:
                draft_runner = getattr(self, "_draft_runner", None)
                draft_backend = getattr(draft_runner, "attn_backend", None)
                draft_swa_window = getattr(draft_backend, "sliding_window_size", None)
            if draft_swa_window is not None:
                assert DECODER_REPLAY_WINDOW >= int(draft_swa_window), (
                    f"DECODER_REPLAY_WINDOW ({DECODER_REPLAY_WINDOW}) < "
                    f"draft_swa_window ({draft_swa_window})"
                )

            plan = scheduled_decoder_plan(batch, folds=False)
            if plan.num_rows != 0:
                return None
            _apply_encoder_swa_reset(ring_pool, batch)
        extend_host_cuts.drop_extend_positions()
        tail = extend_tail
        if tail._base is not None and tail._base.numel() <= 64:
            tail = tail._base
        if not _DRAFT_EXTEND_KV_SKIP_LOGGED:
            _DRAFT_EXTEND_KV_SKIP_LOGGED.add(True)
            logger.info("[dsv41] site=draft_extend_kv_skip_old used=True")
        return tail

    def _try_skip_all_extend_ring_rows(
        self, batch: ScheduleBatch, positions: torch.Tensor, *, ring_pool=None
    ) -> torch.Tensor | None:
        """Fast path under SGLANG_TPU_DSV41_EXTEND_HOST_FAST: when every extend
        row falls below its decoder replay start (mid-prompt chunk under prompt
        rule), apply any ``encoder_swa_reset`` on ``ring_pool``, skip
        ``_extend_ring_rows`` and return ``-1`` directly (bitwise)."""
        backend = self.target_worker.model_runner.attn_backend
        if (
            not getattr(backend, "decoder_replay", False)
            or batch.forward_mode != ForwardMode.EXTEND
        ):
            return None
        from sglang_tpu.models.deepseek_v41.decoder_replay import (
            scheduled_decoder_plan,
        )

        plan = scheduled_decoder_plan(batch, folds=False)
        if plan.num_rows == 0:
            if ring_pool is None:
                draft_worker = getattr(self, "_block_draft_worker", None)
                ring_pool = getattr(draft_worker, "swa_ring_pool", None)
            _apply_encoder_swa_reset(ring_pool, batch)
            return torch.full(
                (positions.shape[0],), -1, dtype=batch.out_cache_loc.dtype
            )
        return None

    def _skip_rows_below_decoder_replay(
        self, batch: ScheduleBatch, positions: torch.Tensor, ring_rows: torch.Tensor
    ) -> torch.Tensor:
        """Under decoder SWA bounded replay the aux rows below each request's
        replay start hold no values (the target decoder skipped them); they are
        never in a draft window, and are not written to the ring either."""
        backend = self.target_worker.model_runner.attn_backend
        if (
            not getattr(backend, "decoder_replay", False)
            or batch.forward_mode != ForwardMode.EXTEND
        ):
            return ring_rows
        from sglang_tpu.envs import extend_host_fast_enabled
        from sglang_tpu.models.deepseek_v41.decoder_replay import (
            scheduled_decoder_plan,
        )

        # The plan of the unfolded batch: its rows are the ones the draft sees.
        plan = scheduled_decoder_plan(batch, folds=False)
        if extend_host_fast_enabled() and len(plan.replay_starts) == 1:
            return torch.where(positions >= plan.replay_starts[0], ring_rows, -1)
        starts = torch.repeat_interleave(
            torch.tensor(plan.replay_starts, dtype=torch.int64),
            torch.tensor(batch.extend_lens, dtype=torch.int64),
        )
        return torch.where(positions >= starts, ring_rows, -1)

    def verify_top_k_width(self) -> int | None:
        # Negotiates on every TP rank here, at init, never inside a compiled verify.
        width = distributed_top_k_candidate_width_for_model(
            self._target_worker.model_runner.model
        )
        if width == 1:
            # The vocab-parallel FP8 head's top-1 for eligible greedy verifies.
            return width
        if width is not None and width != TARGET_CANDIDATES:
            raise ValueError(
                f"distributed top-k width {width} != TARGET_CANDIDATES {TARGET_CANDIDATES}"
            )
        return width

    def extend_draft_from_hidden(
        self,
        batch: ScheduleBatch,
        *,
        target_hidden: torch.Tensor,
        cache_loc: torch.Tensor,
        bonus_tokens: torch.Tensor,
    ) -> None:
        del bonus_tokens
        if (
            self._block_draft_worker.full_to_swa is not None
            or self._block_draft_worker.swa_ring_pool is not None
        ):
            raise NotImplementedError(
                "PD decode-side draft prefill does not support a hybrid-SWA draft."
            )
        positions = pad_rows(
            prompt_positions(
                prefix_lens=batch.prefix_lens, extend_lens=batch.extend_lens
            ),
            target_hidden.shape[0],
        ).to(self.device, non_blocking=True)
        with self._block_draft_worker.draft_context():
            self._block_draft_worker.write_draft_kv(
                target_hidden=target_hidden, positions=positions, cache_loc=cache_loc
            )

    def make_verify_input(
        self, *, batch: ScheduleBatch, verify_tokens: torch.Tensor, rows: VerifyRows
    ) -> DFlashVerifyInput:
        return DFlashVerifyInput(
            draft_token=verify_tokens,
            positions=rows.flat_positions,
            draft_token_num=self.num_verify_rows,
            custom_mask=None,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            live_seq_lens_cpu=batch.seq_lens_cpu,
        )

    def state_to_spec_info(self, state: SpecState) -> HostPaddedBlockDraftInput:
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.envs import host_ceiling_cut_flag

        if (
            host_ceiling_cut_flag(tpu_envs.SGLANG_TPU_DSV41_HOST_CUT_SCHED_PACK)
            and getattr(self, "_spec_int_dtype", None) == torch.int32
            and state.bonus_tokens.dtype == torch.int32
        ) or eager_int32():
            # The carried int32 rows as they are: a cast here would be an eager
            # program at the live request count. The FutureMap's stores cast to
            # its buffers' dtype; the relay pad's buffers are int32 too.
            return HostPaddedBlockDraftInput(
                bonus_tokens=state.bonus_tokens, new_seq_lens=state.seq_lens
            )
        return HostPaddedBlockDraftInput(
            bonus_tokens=state.bonus_tokens.to(torch.int64),
            new_seq_lens=state.seq_lens.to(torch.int64),
        )

    def get_spec_state(self, batch: ScheduleBatch) -> SpecState:
        draft_input = batch.spec_info
        if not isinstance(draft_input, HostPaddedBlockDraftInput):
            raise TypeError(
                f"Expected HostPaddedBlockDraftInput, got {type(draft_input)}."
            )
        return SpecState(
            bonus_tokens=draft_input.bonus_tokens,
            seq_lens=batch.seq_lens,
            req_pool_indices=batch.req_pool_indices,
        )

    def _forward_draft_block(
        self,
        *,
        state: SpecState,
        live_mask: torch.Tensor,
        rows: VerifyRows,
        verify_input: TpuSpecVerifyInput,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor,
        DraftLattice | None,
        torch.Tensor | None,
    ]:
        """The block's [pbs, width, H] draft hidden, greedy [pbs, gamma] drafts,
        lattice and the verify tokens the draft program returned (or None)."""
        padded_bs = state.seq_lens.shape[0]
        width = self._draft_block_width
        start = self._step_start
        carried = isinstance(start, DeferredStepStart)
        if carried:
            # STEP_START_IN_DRAFT: the draft program builds its inputs itself;
            # the batch holds same-form placeholders (draft_step_start).
            inputs = self._draft_block_placeholders(padded_bs, width)
        elif start is not None and start.rows is rows:
            # Built with these rows at step start (select_step_rows_packed).
            inputs = start.draft_inputs
        else:
            inputs = build_draft_block_inputs(
                state.bonus_tokens,
                rows,
                state.seq_lens,
                live_mask,
                self._mask_token_id,
                width,
            )
        # Before the read below, which waits for the whole previous verify: the
        # slot tables of this step's draft and verify need no device value.
        kv_len_bound = self._slot_kv_len_bound(verify_input)
        # Back to back, nothing writes req_to_token between the two prepares.
        with slot_metadata.shared_validation():
            for runner in (self._draft_runner, self.target_worker.model_runner):
                slot_metadata.prepare(
                    runner.attn_backend,
                    verify_input.req_pool_indices_cpu,
                    kv_len_bound=kv_len_bound,
                )
        # Read here, after the inputs are queued: the read waits for the previous verify.
        host_rows = (
            None
            if self._step_host_rows is None
            else self._step_host_rows.draft_rows(width)
        )
        # Writes the block's draft KV into the same slots target verify uses next.
        lean = (
            self._lean_draft_step(
                state=state, verify_input=verify_input, carry=start.carry, inputs=inputs
            )
            if carried and host_rows is None and self._lean_draft
            else None
        )
        if lean is not None and lean.out is not None:
            # Standalone SGLANG_TPU_DSV41_LEAN_DRAFT: memo hit skipped the draft
            # host chain and launched the draft executable directly.
            logits_output = lean.out
            logits_output.own_customized_info()
        else:
            with (
                lean.capture_scope() if lean is not None else contextlib.nullcontext()
            ), self._block_draft_worker.draft_context():
                logits_output = forward_draft_rows(
                    draft_runner=self._draft_runner,
                    spec_algorithm=self._spec_algorithm,
                    inputs=inputs,
                    req_pool_indices=state.req_pool_indices,
                    verify_input=verify_input,
                    offset=0,
                    width=width,
                    spec_info=self._draft_block_spec_info,
                    capture_hidden_mode=CaptureHiddenMode.NULL,
                    host_rows=host_rows,
                    **(
                        {"step_start_carry": start.carry, "fb_memo": self._draft_fb_memo}
                        if carried
                        else {}
                    ),
                )
            if lean is not None:
                lean.record(logits_output)
        if carried:
            self._land_draft_step_start(logits_output)
        # SGLANG_TPU_DSV41_RESULT_READ_ON_MAIN: the previous result's read, now that
        # its commit has long been launched and this step's draft is queued.
        packed_result.issue_pending_reads()
        hidden = logits_output.hidden_states
        draft_tokens = logits_output.next_draft_tokens
        if draft_tokens is None or (hidden is None and self._sampled_drafts):
            raise RuntimeError("Draft forward returned no hidden or draft tokens.")
        verify_tokens = None
        if self._emits_verify_tokens():
            from sglang_tpu.models.deepseek_v41 import draft_verify_tokens

            verify_tokens = draft_verify_tokens.emitted(logits_output)
        return (
            None if hidden is None else hidden.view(padded_bs, width, -1),
            draft_tokens,
            logits_output.next_draft_lattice,
            verify_tokens,
        )

    def _lean_draft_step(self, *, state, verify_input, carry, inputs):
        """Standalone LEAN_DRAFT: replay this carried step's draft from a
        memo-hit record, else capture & record after the chain."""
        from sglang_tpu.models.deepseek_v41 import lean_draft

        width = self._draft_block_width
        fb_key = (
            state.req_pool_indices.shape[0],
            verify_input.seq_lens_cpu.shape[0],
            width,
            0,
            self._spec_algorithm,
            CaptureHiddenMode.NULL,
            False,
            tuple(verify_input.req_pool_indices_cpu.tolist()),
        )
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.envs import host3_fast_enabled, host_ceiling_cut_flag
        from sglang_tpu.experimental.speculative import host_input_memo
        from sglang_tpu.models.deepseek_v41 import draft_step_start

        host3 = host3_fast_enabled()
        if (
            host3
            or host_ceiling_cut_flag(tpu_envs.SGLANG_TPU_DSV41_HOST_CUT_SLOT_CARRY)
        ) and isinstance(carry, draft_step_start.StepCarry):
            base = carry.base
            sources = [
                state.req_pool_indices,
                *base.relay_tensors,
                *base.step_tensors,
            ]
        else:
            relay_args, _, _, step_args = carry
            sources = [state.req_pool_indices]
            sources.extend(
                t
                for t in torch.utils._pytree.tree_leaves((relay_args, step_args))
                if isinstance(t, torch.Tensor)
            )
        longest_kv = (
            host_input_memo.max_kv_len_after_rows(
                verify_input, width, int(verify_input.req_pool_indices_cpu.shape[0])
            )
            if host3
            else None
        )
        return lean_draft.lean_draft(
            key=(fb_key, _carry_step_key(carry)),
            sources=sources,
            backend=self._draft_runner.attn_backend,
            fb_memo=self._draft_fb_memo,
            fb_key=fb_key,
            inputs=inputs,
            spec_info=self._draft_block_spec_info,
            kv_lens_cpu=lambda: verify_input.padded_kv_lens_after_rows(width)[0],
            longest_kv=longest_kv,
            policy=self._draft_runner.compile_policy,
            label=f"bs{int(state.req_pool_indices.shape[0])}",
        )

    def _bucket_sizes(self) -> tuple[int, ...]:
        compile_policy = self.target_worker.model_runner.compile_policy
        assert isinstance(compile_policy, DecoderTpuCompilePolicy)
        assert compile_policy.b_bucketer is not None
        return tuple(compile_policy.b_bucketer.buckets)

    def _warmup_draft_block_inputs(self) -> None:
        # Width and mask token come from the draft config, so the shared spec-op grid cannot warm it.
        it = spec_int_dtype()
        with torch.no_grad():
            for width, padded_bs in itertools.product(
                self.verify_widths(), self._bucket_sizes()
            ):
                block_shape = (padded_bs, width)
                warmup_compiled_op(
                    build_draft_block_inputs,
                    torch.zeros((padded_bs,), dtype=it, device=self.device),
                    VerifyRows(
                        positions=torch.zeros(
                            block_shape, dtype=it, device=self.device
                        ),
                        cache_locs=torch.zeros(
                            block_shape, dtype=it, device=self.device
                        ),
                        flat_positions=torch.zeros(
                            (padded_bs * width,),
                            dtype=it,
                            device=self.device,
                        ),
                        flat_cache_locs=torch.zeros(
                            (padded_bs * width,),
                            dtype=it,
                            device=self.device,
                        ),
                    ),
                    torch.zeros((padded_bs,), dtype=it, device=self.device),
                    torch.ones((padded_bs,), dtype=torch.bool, device=self.device),
                    self._mask_token_id,
                    self._draft_block_width,
                )

    def _warmup_draft_sampling(self) -> None:
        """The eager sampled-draft chain, plus step's verify-token cat and logits cast."""
        hidden_size = self._draft_runner.model_config.hidden_size
        with torch.no_grad():
            for padded_bs in self._bucket_sizes():
                # Materialized like the draft graph's flat hidden output.
                block_hidden = (
                    torch.zeros(
                        (padded_bs * self._draft_block_width, hidden_size),
                        dtype=self._draft_runner.dtype,
                    )
                    .to(self.device)
                    .view(padded_bs, self._draft_block_width, -1)
                )
                bonus_tokens = torch.zeros(
                    (padded_bs,), dtype=spec_int_dtype(), device=self.device
                )
                draft_lattice = self._block_draft_worker.warmup_draft_lattice(
                    block_hidden=block_hidden, bonus_tokens=bonus_tokens
                )
                temperatures = torch.ones((padded_bs,), dtype=torch.float32).to(
                    self.device
                )
                top_ks = torch.ones((padded_bs,), dtype=torch.int32).to(self.device)
                for target_candidates in (False, True):
                    sampled = self._sample_draft_block(
                        block_hidden,
                        bonus_tokens,
                        draft_lattice,
                        temperatures,
                        top_ks,
                        target_candidates=target_candidates,
                    )
                    torch.cat(
                        [bonus_tokens[:, None], sampled.draft_tokens], dim=1
                    ).cpu()
                    if sampled.draft_logits is not None:
                        sampled.draft_logits.float().cpu()
                        self._warmup_sampled_accept(
                            padded_bs, sampled.draft_tokens, sampled.draft_logits
                        )
                    if sampled.draft_candidates is not None:
                        self._warmup_candidates_accept(
                            padded_bs, sampled.draft_tokens, sampled.draft_candidates
                        )

    def _warmup_extend_draft_inputs(self) -> None:
        """extend's draft positions / cache_loc uploads at every token bucket."""
        compile_policy = self.target_worker.model_runner.compile_policy
        assert isinstance(compile_policy, DecoderTpuCompilePolicy)
        assert compile_policy.t_bucketer is not None
        with torch.no_grad():
            for tokens in compile_policy.t_bucketer.buckets:
                for dtype in (torch.int64, torch.int32):
                    torch.zeros((tokens,), dtype=dtype).to(
                        self.device, non_blocking=True
                    ).cpu()

    def _warmup_engram_commit_ids(self) -> None:
        """commit's Engram verify ids (committed_verify_ids over finalize_accept
        outputs) at every decode batch bucket, and the history commit they feed:
        their host copy for the deferred host commit, or the device-owned
        history's commit op (zero commit lengths write its pad row only)."""
        ngram = self.target_worker.model_runner.ngram_embedding_manager
        if ngram is None or ngram.engram_hasher is None:
            return
        from sglang_tpu.models.deepseek_v41.engram_host import device_history

        owner = device_history(ngram.engram_hasher)
        compiled_owner = _compiled_tail_engram_owner(
            ngram.engram_hasher, getattr(self, "_compiled_tail_flag", None)
        )
        relay = self._relay_warmup_map() if self._relay_pad else None
        with torch.no_grad():
            for padded_bs in self._bucket_sizes():
                accept = self._warmup_accept(padded_bs, self.num_verify_rows)
                if self._relay_pad:
                    self._warmup_relay_step(ngram, accept, padded_bs, relay)
                    continue
                if compiled_owner is not None:
                    compiled_owner.commit_accepted(
                        bonus_tokens=accept.bonus_tokens,
                        accept_tokens=accept.accept_tokens,
                        req_pool_indices=torch.zeros(
                            padded_bs, dtype=torch.int64, device=self.device
                        ),
                        commit_lens=torch.zeros_like(accept.accept_lens),
                    )
                    continue
                verify_ids = committed_verify_ids(
                    accept.bonus_tokens, accept.accept_tokens
                )
                if owner is None:
                    verify_ids.cpu()
                    accept.accept_lens.cpu()
                    continue
                owner.commit_verify(
                    verify_ids_2d=verify_ids,
                    req_pool_indices=torch.zeros(
                        padded_bs, dtype=torch.int64, device=self.device
                    ),
                    commit_lens=torch.zeros_like(accept.accept_lens),
                )

    def _warmup_relay_step(
        self, ngram, accept, padded_bs: int, relay: relay_pad.PaddedSpecFutureMap
    ) -> None:
        """Relay pad: compile the decode step's relay (decode_relay_op's) at
        padded_bs with serving's inputs: the accept's outputs, a distinct
        previous-token buffer (serving commits the step's own bonus tokens) and
        the uploaded pool and scatter rows. Compiled, not run."""
        _, op, args = _relay_step(
            ngram.engram_hasher,
            relay,
            prev_bonus_tokens=self._device_int_zeros(padded_bs),
            accept=accept,
            req_pool_indices=self._device_zeros(padded_bs),
            index=relay.write_index(torch.ones((1,), dtype=torch.int64), padded_bs),
        )
        _warm_op(op, *args)

    def _warmup_folded_drop_draft_kv(self) -> None:
        """A folded encoder-replay extend hands the draft KV writer hidden rows
        gathered by a host-built index (the V4.1 folded-row drop) instead of the
        target's own output. Warm that gather feeding the writer at every extend
        token bucket, as serving runs it, so a server's first replay batch does
        not compile it. SGLANG_TPU_DSV41_FOLDED_ROWS_IN_WRITER: warm the writer
        taking the index (row_index) instead, then turn the hook's deferral on."""
        runner = self.target_worker.model_runner
        if (
            not get_exec().features.enable_encoder_swa_bounded_replay
            or not getattr(runner.attn_backend, "folds_encoder_swa_replay", False)
            or self.ships_pd_hidden
        ):
            return
        compile_policy = runner.compile_policy
        assert isinstance(compile_policy, DecoderTpuCompilePolicy)
        assert compile_policy.t_bucketer is not None
        hidden_size = (
            self._block_draft_worker._compile_policy().dflash_target_hidden_size
        )
        loc_dtype = compile_policy.live_cache_loc_dtype()
        from sglang_tpu.envs import envs as tpu_envs

        # SGLANG_TPU_DSV41_FOLDED_ROWS_IN_WRITER, read once per process: warm the
        # writer's row-index form instead of the gather feeding it.
        in_writer = tpu_envs.SGLANG_TPU_DSV41_FOLDED_ROWS_IN_WRITER.get()
        with torch.no_grad():
            for tokens in compile_policy.t_bucketer.buckets:
                hidden = torch.zeros(
                    (tokens, hidden_size), dtype=runner.dtype, device=self.device
                )
                # As drop_tpu_dsv41_folded_rows: a host index of the hidden's rows.
                index = torch.full((tokens,), tokens - 1, dtype=torch.int64)
                index = index.to(self.device, non_blocking=True)
                if in_writer:
                    target_hidden, extra = hidden, {"row_index": index}
                else:
                    target_hidden, extra = hidden[index], {}
                positions = torch.zeros((tokens,), dtype=torch.int64).to(
                    self.device, non_blocking=True
                )
                # Padding rows write slot 0, as in extend.
                cache_loc = torch.zeros((tokens,), dtype=loc_dtype).to(
                    self.device, non_blocking=True
                )
                with self._block_draft_worker.draft_context():
                    self._block_draft_worker.write_draft_kv(
                        target_hidden=target_hidden,
                        positions=positions,
                        cache_loc=cache_loc,
                        **extra,
                    )
        if in_writer:
            from sglang_tpu.models.deepseek_v41 import hooks as dsv41_hooks

            dsv41_hooks.enable_folded_rows_in_writer()
            logger.info("[dsv41] site=folded_rows_in_writer used=True")

    # FIXME(junyanxu): metrics_reporter calls this on every DSPARK decode log;
    # report the block-accept estimate once the confidence budget is ported.
    def block_accept_estimate_log_suffix(self) -> str | None:
        return None

    # FIXME(junyanxu): internal_state calls this on any DSPARK worker for server info;
    # return the info records once the confidence budget is ported.
    def dump_info_records(self) -> dict | None:
        return None


_RING_ROWS_LOGGED: set = set()
_STEP_START_ROWS_LOGGED: set = set()
_DRAFT_EXTEND_KV_SKIP_LOGGED: set = set()


def _step_start_rows_decision(worker) -> bool:
    """SGLANG_TPU_DSV41_STEP_START_ROWS for this worker, fixed per process: only
    a class that declares support in its own body and packs the verify input
    (the op splits the packed window); the flag is read first (flag off logs
    nothing) and each outcome is logged once."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_STEP_START_ROWS.get():
        return False
    if not vars(type(worker)).get("_supports_step_start_rows", False):
        used, why = False, f"unsupported_worker={type(worker).__name__}"
    elif not worker._verify_input_pack:
        used, why = False, "verify_input_pack_off"
    else:
        # Logged with the ring decision (_init_step_start_ring).
        return True
    _log_step_start_rows(used, why)
    return used


def _new_draft_fb_memo():
    """SGLANG_TPU_DSV41_DRAFT_FB_MEMO's memo, or None (flag off: no import)."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_DRAFT_FB_MEMO.get():
        return None
    from sglang_tpu.models.deepseek_v41 import draft_fb_memo

    return draft_fb_memo.new_memo()


_RELAY_AT_STEP_START_LOGGED: set = set()


def _relay_at_step_start_decision(worker) -> bool:
    """SGLANG_TPU_DSV41_RELAY_AT_STEP_START for this worker, fixed per process: a
    class declaring support in its own body, with RELAY_PAD (the relay it holds)
    and STEP_START_ROWS (the op that takes it); the flag is read first (flag off
    logs nothing) and each outcome is logged once."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_RELAY_AT_STEP_START.get():
        return False
    if not vars(type(worker)).get("_supports_relay_at_step_start", False):
        used, why = False, f"unsupported_worker={type(worker).__name__}"
    elif not worker._relay_pad:
        used, why = False, "relay_pad_off"
    elif not worker._step_start_rows:
        used, why = False, "step_start_rows_off"
    else:
        used, why = True, "block_worker"
    _log_relay_at_step_start(used, why)
    return used


def _mixed_relay_at_step_start_decision(worker) -> bool:
    """SGLANG_TPU_DSV41_MIXED_RELAY_AT_STEP_START for this worker, fixed per
    process: a refinement of RELAY_AT_STEP_START (ignored, logged once, without
    it). The flag is read first (flag off logs nothing)."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_MIXED_RELAY_AT_STEP_START.get():
        return False
    used = bool(getattr(worker, "_relay_at_step_start", False))
    _log_relay_at_step_start(
        used, "mixed_verify" if used else "mixed_needs_relay_at_step_start"
    )
    return used


# MIXED_RELAY_AT_STEP_START: per MIXED step of this rank, what became of the
# relay held at its entry (merged: the verify half's step-start op took it;
# fallback: an unwarmed key or no step-start op landed it on its own; eager: an
# idle-verify rank landed it at the entry; early: a reader landed it between
# the entry and the step start; none: nothing held).
_MIXED_RELAY_COUNTS = dict.fromkeys(("merged", "fallback", "eager", "early", "none"), 0)


def _count_mixed_relay(outcome: str) -> None:
    """Count one MIXED step's outcome; log on the first step."""
    counts = _MIXED_RELAY_COUNTS
    counts[outcome] += 1
    total = sum(counts.values())
    if total == 1:
        logger.info(
            "[dsv41] site=mixed_relay_at_step_start mixed=%d %s",
            total,
            " ".join(f"{k}={v}" for k, v in counts.items()),
        )


def mixed_relay_counts() -> dict:
    """A copy of the MIXED_RELAY_AT_STEP_START counters."""
    return dict(_MIXED_RELAY_COUNTS)


def _log_relay_at_step_start(used: bool, why: str) -> None:
    """[dsv41] site=relay_at_step_start, once per (used, why)."""
    if (used, why) not in _RELAY_AT_STEP_START_LOGGED:
        _RELAY_AT_STEP_START_LOGGED.add((used, why))
        logger.info("[dsv41] site=relay_at_step_start used=%s why=%s", used, why)


def _backend_carries_tail_writer() -> bool:
    from sglang_tpu.models.deepseek_v41 import attention_backend

    return bool(attention_backend.TAIL_WRITER_FIELDS_ON)


def _tail_writer_accept_cls():
    from sglang_tpu.models.deepseek_v41.tail_writer import TailWriterAccept

    return TailWriterAccept


_WRITER_IN_TAIL_LOGGED: set = set()
_WRITER_IN_TAIL_COLD_LOGGED: set = set()


def _writer_in_tail_decision(worker) -> bool:
    """SGLANG_TPU_DSV41_WRITER_IN_TAIL for this worker, fixed per process: on only
    with the fused-accept writer (ACCEPT_IN_WRITER engaged), the DSV4.1 direct
    tracer's split cut (the tail is the program the writer joins), no relay pad
    (its relay marks are keyed on the writer's own outputs) and no
    STEP_START_IN_DRAFT (decided before this). Logged once."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_WRITER_IN_TAIL.get():
        return False
    if not getattr(worker, "_accept_in_writer", False):
        used, why = False, "no_accept_in_writer"
    elif getattr(worker, "_relay_pad", False):
        used, why = False, "relay_pad"
    elif not tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT.get():
        used, why = False, "no_split_cut"
    elif not _backend_carries_tail_writer():
        # The metadata field is fixed when attention_backend is imported: the flag
        # set later would bake the carry's tensors into every program as constants.
        used, why = False, "backend_imported_flag_off"
    elif getattr(worker, "_relay_at_step_start", False):
        # Needs the relay pad today (refused above); pinned here because a held
        # relay's pending history write would land between carry and commit.
        used, why = False, "relay_at_step_start"
    elif getattr(worker, "_step_start_in_draft", False):
        # Its verify forms carry batch attributes (tpu_rows_in_trace) the
        # tail+writer warmup does not set: serving's keys would miss the warm set.
        used, why = False, "step_start_in_draft"
    else:
        used, why = True, ""
    if (used, why) not in _WRITER_IN_TAIL_LOGGED:
        _WRITER_IN_TAIL_LOGGED.add((used, why))
        logger.info(
            "[dsv41] site=writer_in_tail_decision used=%s%s",
            used,
            f" why={why}" if why else "",
        )
    return used


_ACCEPT_IN_WRITER_LOGGED: set = set()


def _accept_in_writer_decision(worker) -> bool:
    """SGLANG_TPU_DSV41_ACCEPT_IN_WRITER for this worker, fixed per process: a
    class declaring support in its own body, with PACKED_RESULT_D2H (the writer
    then already returns the packed result) and no linear attention (it reads
    the accept before commit's writer); the flag is read first (flag off logs
    nothing), each outcome logged once. Per step, _fused_accept_variant_of
    decides which accepts fuse. With the TP rank check on (interval > 0, more
    than one TP rank) it stays on and gates per step: a rank-check step runs
    the standalone accept, which the digest reads before commit
    (TpuSpecWorker._rank_check_due); the log line then says tp8_per_step=True."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_ACCEPT_IN_WRITER.get():
        return False
    if not vars(type(worker)).get("_supports_accept_in_writer", False):
        used, why = False, f"unsupported_worker={type(worker).__name__}"
    elif not worker._packed_result_d2h:
        used, why = False, "packed_result_d2h_off"
    elif worker._target_has_linear_attn:
        used, why = False, "linear_attn"
    elif worker._rank_check_runs() and worker._rank_check_interval == 1:
        # Every step checks, so every step would take the unfused accept: the
        # fused writers would only cost warmup and HBM.
        used, why = False, "rank_check_every_step"
    elif worker._rank_check_runs():
        used, why = True, "block_worker tp8_per_step=True"
    else:
        used, why = True, "block_worker"
    if (used, why) not in _ACCEPT_IN_WRITER_LOGGED:
        _ACCEPT_IN_WRITER_LOGGED.add((used, why))
        logger.info("[dsv41] site=accept_in_writer used=%s why=%s", used, why)
    return used


_DSV41_BACKEND = "sglang_tpu.models.deepseek_v41.attention_backend"
_STEP_START_ROW_FIELDS_LOGGED: set = set()


def _step_start_row_fields_decision(worker) -> bool:
    """SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS for this worker, fixed per process:
    a class declaring support in its own body, with STEP_START_ROWS (the op that
    computes them, replacing the compiled row op's); the flag is read first (flag off logs nothing), each outcome logged once."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS.get():
        return False
    if not vars(type(worker)).get("_supports_step_start_row_fields", False):
        used, why = False, f"unsupported_worker={type(worker).__name__}"
    elif not worker._step_start_rows:
        used, why = False, "step_start_rows_off"
    else:
        used, why = True, "block_worker"
    _log_step_start_row_fields(used, why)
    return used


class DeferredStepStart:
    """STEP_START_IN_DRAFT: a busy step's step-start, deferred to the draft
    program. ``carry`` = (relay args or None, (commit, mm_pad_shift) or None,
    shares, step-start args), the attention backend's tpu_step_start; ``relay``
    = the served relay map holding the relay it carries, or None. ``rows`` is
    None until the draft program returns them."""

    __slots__ = ("carry", "relay")
    rows = None

    def __init__(self, carry: tuple, *, relay):
        self.carry = carry
        self.relay = relay


_STEP_START_IN_DRAFT_LOGGED: set = set()


def _step_start_in_draft_decision(worker) -> bool:
    """SGLANG_TPU_DSV41_STEP_START_IN_DRAFT for this worker, fixed per process and
    rank-identical (flags and the tracer only): the class declares support in its
    own body; STEP_START_ROWS and STEP_START_ROW_FIELDS are on (the bodies it
    folds); SPEC_DEVICE_ROWS is on (the forwards build their rows from device
    positions / slots, which become in-graph values); the direct tracer compiles
    the draft. The flag is read first (flag
    off logs nothing); each outcome is logged once."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_STEP_START_IN_DRAFT.get():
        return False
    if not vars(type(worker)).get("_supports_step_start_in_draft", False):
        used, why = False, f"unsupported_worker={type(worker).__name__}"
    elif not worker._step_start_rows:
        used, why = False, "step_start_rows_off"
    elif not getattr(worker, "_step_start_row_fields", False):
        used, why = False, "step_start_row_fields_off"
    elif not tpu_envs.SGLANG_TPU_SPEC_DEVICE_ROWS.get():
        used, why = False, "spec_device_rows_off"
    elif _compile_tracer() != "direct":
        used, why = False, f"tracer={_compile_tracer()}"
    elif _attn_dp_size() != 1:
        # Under attention DP the embedding runs outside the graph on the batch's
        # input ids, which are placeholders here (the draft program builds them).
        used, why = False, f"attn_dp_size={_attn_dp_size()}"
    elif not _backend_carries_step_start():
        # The metadata fields are fixed when attention_backend is imported: the
        # flag set later would drop the carry from every program's inputs.
        used, why = False, "backend_imported_flag_off"
    elif _window_build(worker):
        # A request-window forward that does not attend the slot rings takes the
        # traced window build, which a carried draft cannot (and must not fall
        # back per step around its collectives).
        used, why = False, "request_window_without_verify_swa_ring"
    else:
        used, why = True, "block_worker"
    if (used, why) not in _STEP_START_IN_DRAFT_LOGGED:
        _STEP_START_IN_DRAFT_LOGGED.add((used, why))
        logger.info("[dsv41] site=step_start_in_draft used=%s why=%s", used, why)
    return used


def _carry_tuple(relay_args, relay_key, shares: str, step_args: tuple) -> tuple:
    return (relay_args, relay_key, shares, step_args)


def _step_start_carry_memo_decision(worker) -> bool:
    """SGLANG_TPU_DSV41_STEP_START_CARRY_MEMO for this worker, fixed per process:
    only where the step carries its start into the draft. Logged once per
    outcome (flag off logs nothing)."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_STEP_START_CARRY_MEMO.get():
        return False
    used = bool(getattr(worker, "_step_start_in_draft", False))
    why = "step_start_in_draft" if used else "step_start_in_draft_off"
    if (used, why) not in _STEP_START_IN_DRAFT_LOGGED:
        _STEP_START_IN_DRAFT_LOGGED.add((used, why))
        logger.info("[dsv41] site=step_start_carry_memo used=%s why=%s", used, why)
    return used


def _carry_step_key(carry: tuple) -> tuple:
    """The step-start part of a carry's draft specialization key (relay op, pad
    shift, shares, static argument values and tensor signatures): known at the step
    start, before the draft forward adds its row-field buffers and layout."""
    from sglang_tpu.models.deepseek_v41 import draft_step_start

    if isinstance(carry, draft_step_start.StepCarry):
        # SGLANG_TPU_DSV41_STEP_START_CARRY_MEMO: the carry split at step start.
        return draft_step_start.key(carry.base)
    relay_args, relay_key, shares, step_args = carry
    return draft_step_start.key(
        draft_step_start.StepStartCarry(
            relay_args=relay_args,
            relay_key=relay_key,
            shares=shares,
            step_args=step_args,
            draft_buffers=(),
            draft_layout="",
        )
    )


_STEP_START_IN_DRAFT_UNWARMED: set = set()


def _log_step_start_in_draft_unwarmed(key: tuple) -> None:
    if key not in _STEP_START_IN_DRAFT_UNWARMED:
        _STEP_START_IN_DRAFT_UNWARMED.add(key)
        logger.warning(
            "[dsv41] site=step_start_in_draft used=False reason=unwarmed key=%s "
            "(this form takes the separate step-start op)",
            key,
        )


def _backend_carries_step_start() -> bool:
    from sglang_tpu.models.deepseek_v41 import attention_backend

    return bool(getattr(attention_backend, "STEP_START_FIELDS_ON", False))


def _window_build(worker) -> bool:
    """Whether the draft-block / verify forwards (TARGET_VERIFY) can take the
    request-window row build: a request window without VERIFY_SWA_RING. Static
    (the pools and a flag), so rank-identical."""
    from sglang_tpu.envs import envs as tpu_envs

    if tpu_envs.SGLANG_TPU_DSV41_VERIFY_SWA_RING.get():
        return False
    runners = (worker._draft_runner, worker.target_worker.model_runner)
    return any(
        getattr(r.attn_backend, "request_window", None) is not None for r in runners
    )


# Serving steps (after the startup freeze): [carried, carried with a held relay,
# apart (unwarmed form)].
_STEP_START_IN_DRAFT_COUNTS = [0, 0, 0]
_STEP_START_IN_DRAFT_LOG_EVERY = 4096


def _count_step_start_in_draft(carried: bool, held: bool) -> None:
    """Per busy step: the step-start ran inside the draft program (carried) or
    as its own program (apart). Logged at the first serving step and every
    _STEP_START_IN_DRAFT_LOG_EVERY steps after (host counters only)."""
    counts = _STEP_START_IN_DRAFT_COUNTS
    if carried:
        counts[0] += 1
        counts[1] += held
    else:
        counts[2] += 1
    total = counts[0] + counts[2]
    if total == 1 or total % _STEP_START_IN_DRAFT_LOG_EVERY == 0:
        logger.info(
            "[dsv41] site=step_start_in_draft served steps=%d carried=%d "
            "carried_held=%d apart=%d",
            total,
            counts[0],
            counts[1],
            counts[2],
        )


def _log_step_start_in_draft_warm(warmed: int) -> None:
    logger.info("[dsv41] site=step_start_in_draft used=True why=warmed=%d", warmed)


def _attn_dp_size() -> int:
    from sglang.srt.runtime_context import get_parallel

    return int(get_parallel().attn_dp_size)


def _compile_tracer() -> str:
    """The tracer compiling the forwards: 'direct' only with torch compile on (as
    attention_backend's direct-trace check reads it)."""
    from sglang.srt.runtime_context import get_exec

    graph = get_exec().graph
    if not graph.enable_torch_compile:
        return "eager"
    return str(graph.tpu_compile_tracer)


def _log_step_start_row_fields(used: bool, why: str) -> None:
    if (used, why) not in _STEP_START_ROW_FIELDS_LOGGED:
        _STEP_START_ROW_FIELDS_LOGGED.add((used, why))
        logger.info("[dsv41] site=step_start_row_fields used=%s why=%s", used, why)


def _require_device(device, tensors) -> None:
    """Every compiled-op input on ``device`` (a host tensor would compile its
    own program at serve time)."""
    want = torch.device(device)
    for tensor in tensors:
        got = tensor.device
        if got.type != want.type or (
            got.index is not None and want.index is not None and got.index != want.index
        ):
            raise ValueError(
                f"a host tensor reached a step-start compiled op ({got}, worker "
                f"on {want}); upload it first"
            )


def _log_step_start_rows(used: bool, why: str) -> None:
    if (used, why) not in _STEP_START_ROWS_LOGGED:
        _STEP_START_ROWS_LOGGED.add((used, why))
        logger.info("[dsv41] site=step_start_rows used=%s why=%s", used, why)


def _commit_in_verify_skip_unselected_flag() -> bool:
    from sglang_tpu.models.deepseek_v41 import commit_in_verify

    return commit_in_verify.skip_unselected()


def _commit_in_verify_decision(worker) -> bool:
    """SGLANG_TPU_DSV41_COMMIT_IN_VERIFY's static conditions for this worker at
    __init__, fixed per process and rank-identical: the flag (read first; off
    logs nothing), the class's own opt-in, ACCEPT_IN_WRITER (the writer computes
    the accept, so nothing reads the verify's outputs between it and the
    writer), the step-start rows, no DP attention (an idle rank's separate
    verify would meet a busy rank's fused one) and no linear attention. The
    draft ring rows are decided once the draft pool exists
    (_commit_in_verify_ring_decision); the warmup decides the rest
    (commit_in_verify.log_decision)."""
    from sglang_tpu.models.deepseek_v41 import commit_in_verify

    if not commit_in_verify.mode():
        return False
    if not vars(type(worker)).get("_supports_commit_in_verify", False):
        why = f"unsupported_worker={type(worker).__name__}"
    elif not worker._accept_in_writer:
        why = "accept_in_writer_off"
    elif not worker._step_start_rows:
        why = "step_start_rows_off"
    elif worker._dp_attention:
        why = "dp_attention"
    elif worker._target_has_linear_attn:
        why = "linear_attention"
    else:
        return True
    commit_in_verify.log_decision(False, why)
    return False


def _commit_in_verify_ring_decision(worker) -> bool:
    """COMMIT_IN_VERIFY's condition on the draft pool, from _init_step_start_ring:
    the step-start op returns commit's draft ring rows, so the writer's rows
    exist before the verify. Not decidable in __init__: the scheduler allocates
    the draft pool after it."""
    from sglang_tpu.models.deepseek_v41 import commit_in_verify

    if not worker._commit_in_verify or worker._step_start_ring:
        return worker._commit_in_verify
    commit_in_verify.log_decision(False, "device_draft_ring_rows_off")
    return False


def _host_drawn(variant: str) -> bool:
    """A fused accept variant whose inputs the host draws per call (sim_: the
    simulated sampler): planning the writer would draw twice."""
    return variant.startswith("sim_") and not variant.startswith("sim_dev_")


def _direct_program(target_policy) -> Any:
    """The target forward's direct-compiled function; only the DSV4.1 policy
    keeps one (None for others, or under its Engram split cut)."""
    from sglang_tpu.models.deepseek_v41.compile_policy import (
        DeepseekV4DecoderTpuCompilePolicy,
    )

    if not isinstance(target_policy, DeepseekV4DecoderTpuCompilePolicy):
        return None
    return target_policy.direct_program


def _wait(result):
    """A warmup call's result, joined if it was deferred."""
    return result.wait() if isinstance(result, PendingCall) else result


def _device_draft_ring_rows(draft_worker) -> bool:
    """SGLANG_TPU_SPEC_DEVICE_DRAFT_RING_ROWS with a per-request draft SWA ring;
    the flag is read first (workers and doubles without a ring are unaffected),
    logged once per setting."""
    from sglang_tpu.envs import envs as tpu_envs

    used = bool(
        tpu_envs.SGLANG_TPU_SPEC_DEVICE_DRAFT_RING_ROWS.get()
        and getattr(draft_worker, "swa_ring_pool", None) is not None
    )
    if used not in _RING_ROWS_LOGGED:
        _RING_ROWS_LOGGED.add(used)
        logger.info("[spec] site=device_draft_ring_rows used=%s", used)
    return used


def _ring_constants() -> tuple[int, int, int]:
    from sglang_tpu.models.deepseek_v41 import request_window

    return (
        request_window.RESERVED_PAGES,
        request_window.RING_PAGES,
        request_window.SWA_PAGE_TOKENS,
    )


def _device_ring_rows(rows: VerifyRows, req_pool_indices: torch.Tensor) -> VerifyRows:
    return draft_ring_rows(rows, req_pool_indices, *_ring_constants())


def _apply_encoder_swa_reset(ring_pool, batch: ScheduleBatch) -> None:
    """Restart the draft SWA ring of each newly placed request at its cached
    prefix: replayed rows' hidden states never reach the draft, so the ring
    holds nothing below ``prefix_lens[i]``."""
    if ring_pool is None or batch.encoder_swa_reset is None:
        return
    placed = [i for i, reset in enumerate(batch.encoder_swa_reset) if reset]
    if placed:
        ring_pool.set_swa_valid_from(
            batch.req_pool_indices_cpu[placed],
            torch.tensor([batch.prefix_lens[i] for i in placed], dtype=torch.int64),
        )


def _extend_ring_rows(*, ring_pool, batch: ScheduleBatch, positions: torch.Tensor):
    """[T] int64 draft ring rows of an extend's tokens. Restarts the ring of each
    newly placed request at its cached prefix: the replayed rows' hidden states
    never reach the draft, so the ring holds nothing below it."""
    _apply_encoder_swa_reset(ring_pool, batch)
    lens = torch.tensor(batch.extend_lens, dtype=torch.int64)
    slots = torch.repeat_interleave(batch.req_pool_indices_cpu.to(torch.int64), lens)
    ends = torch.repeat_interleave(
        torch.tensor(batch.prefix_lens, dtype=torch.int64) + lens, lens
    )
    return ring_pool.swa_ring_rows(slots=slots, positions=positions, ends=ends)
