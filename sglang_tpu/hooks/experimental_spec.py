"""Narrow hook adapters for the experimental host-padded spec path.

Why: filter/merge and H2D staging must be intercepted before device operations,
not repaired afterward. All non-experimental calls delegate unchanged.
Grammar prefill sampling normalizes logits and sampling state to live rows at
ModelRunner.sample, after the target has chosen its physical output extent.
kimi_spec_defaults: core refuses speculation for Kimi hybrid (KDA) targets on
TPU and otherwise pins GPU verify/draft backends; the experimental worker
serves DSPARK and DFLASH on the TPU KDA checkpoint verify, so it skips both.
materialize_future_map (applied by TpuSchedulerExtension.create_future_map): the
live FutureMap's lazy torch.empty buffers would fuse into their first store,
compiling at whatever shape the first batch has.
budget_pd_hidden_pool: the KV budget does not know the PD hidden pool built after
it (SGLANG_TPU_PD_DECODE_DRAFT_PREFILL); add its bytes per token to the default
configurator's cell size and reject the configurators it does not size.
reject_overlong_pd_draft_prompt: the decode's draft prompt pass takes a whole
prompt in one extend bucket; abort a longer one at admission, before its KV transfer.
Upstream seam issue: not filed (local prototype). Before proposing upstream,
replace these hooks with agreed factories/overrides for the extracted operations.
Remove when: the experiment is removed or those upstream seams are available.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import torch

from sglang.srt.managers.overlap_utils import FutureMap
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_disagg, get_spec
from sglang.srt.speculative.spec_info import SpecInput, SpeculativeAlgorithm
from sglang_tpu._logging import get_logger
from sglang_tpu.compilation.recompilation_checker import recompilation_point
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental import (
    experimental_spec_enabled,
    get_host_batch_padder,
    is_experimental_chain,
    is_experimental_spec,
    is_experimental_spec_worker,
    uses_host_batch,
)
from sglang_tpu.experimental.sampling.sampling_batch_info import is_host_padded
from sglang_tpu.experimental.speculative.draft_info import HostPaddedDraftInput

logger = get_logger(__name__)


def initialize_host_batch(result, *args, **kwargs):
    # Every batch of a process a TpuSpecWorker serves is host padded, whatever the algorithm.
    padder = get_host_batch_padder()
    if padder is not None:
        # Only decode relays through FutureMap; a PD prefill (PP runs it
        # without overlap) never decodes.
        if not result.enable_overlap and get_disagg().disaggregation_mode != "prefill":
            raise ValueError(
                "The experimental TPU spec worker requires overlap scheduling "
                "outside --disaggregation-mode prefill"
            )
        result.host_pad_bs = padder
    return result


def copy_host_batch(result, batch):
    if uses_host_batch(batch):
        result.host_pad_bs = batch.host_pad_bs
    return result


def sampling_from_batch(
    original, cls, batch, vocab_size, *, sampling_params_on_cpu=False
):
    if uses_host_batch(batch):
        from sglang_tpu.experimental.sampling.sampling_batch_info import (
            HostPaddedSamplingInfo,
        )

        cls = HostPaddedSamplingInfo
    return original(
        cls, batch, vocab_size, sampling_params_on_cpu=sampling_params_on_cpu
    )


def _relays_rows(batch) -> bool:
    """Whether FutureMap owns batch's rows; a non-overlap PD prefill keeps core's."""
    return uses_host_batch(batch) and batch.enable_overlap


def _rebuild_relay_rows(batch):
    assert batch.enable_overlap and not batch.spec_algorithm.is_none()
    assert batch.input_ids is None
    batch.req_pool_indices = batch.req_pool_indices_cpu.to(
        batch.device, non_blocking=True
    )
    # FutureMap resolves these before forward; direct compile ignores orig_seq_lens.
    batch.seq_lens = None
    batch.orig_seq_lens = None


def filter_model_inputs(original, batch, keep_indices, keep_indices_device):
    if not _relays_rows(batch):
        return original(batch, keep_indices, keep_indices_device)
    _rebuild_relay_rows(batch)


def merge_model_inputs(original, batch, other):
    assert uses_host_batch(batch) == uses_host_batch(other)
    if not _relays_rows(batch):
        return original(batch, other)
    assert other.input_ids is None
    _rebuild_relay_rows(batch)


def _draft_state_on_host(spec_info: SpecInput | None) -> bool:
    from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
    from sglang.srt.speculative.eagle_info import EagleDraftInput

    return (
        isinstance(spec_info, (EagleDraftInput, DFlashDraftInputV2))
        and spec_info.bonus_tokens is not None
        and spec_info.bonus_tokens.device.type == "cpu"
    )


def filter_spec_input(original, batch, keep_indices, keep_indices_device):
    if not _relays_rows(batch):
        if _draft_state_on_host(batch.spec_info):
            # A PP PD prefill keeps the relayed draft state on host; index it there.
            keep_indices_device = torch.tensor(keep_indices, dtype=torch.int64)
        return original(batch, keep_indices, keep_indices_device)
    assert isinstance(batch.spec_info, HostPaddedDraftInput)
    batch.spec_info.filter_batch(
        new_indices=keep_indices_device,
        new_indices_cpu=keep_indices,
        future_indices=batch.req_pool_indices,
    )


def merge_spec_input(original, batch, other):
    if not _relays_rows(batch):
        return original(batch, other)
    assert isinstance(batch.spec_info, HostPaddedDraftInput)
    batch.spec_info.merge_batch(other.spec_info, future_indices=batch.req_pool_indices)


def prepare_spec_decode(original, batch):
    # Core routes only DFlash-family decode prep to the stateful draft input;
    # every TpuSpecWorker input is a HostPaddedDraftInput, which reserves KV and
    # plans the bucketed verify window.
    if not uses_host_batch(batch) or batch.spec_algorithm.is_dflash_family():
        return original(batch)
    assert isinstance(batch.spec_info, HostPaddedDraftInput)
    batch.spec_info.prepare_for_decode(batch)


SeedBuilder = Callable[[ScheduleBatch, torch.Tensor, FutureMap], SpecInput]


def build_disagg_eagle_input(
    original: SeedBuilder,
    batch: ScheduleBatch,
    last_tokens_tensor: torch.Tensor,
    future_map: FutureMap,
) -> SpecInput:
    # Core stacks the seed on device at the live bs, one compile per bs. The chain
    # worker (MTP, EAGLE3) keeps the draft hidden in its carry table instead.
    if not uses_host_batch(batch):
        return original(batch, last_tokens_tensor, future_map)
    from sglang_tpu.experimental import get_pd_carry_seeder, pd_decode_draft_prefill
    from sglang_tpu.experimental.speculative.chain_info import (
        HostPaddedChainDraftInput,
    )
    from sglang_tpu.experimental.speculative.pd_draft_prefill import (
        get_pd_draft_prefiller,
    )

    assert is_experimental_chain(batch.spec_algorithm), batch.spec_algorithm
    # When the carry seeder fuses GDN checkpoint-offset resets (mamba_slots_cpu
    # is available), skip the separate checkpoint reset in _relay_disagg_seed.
    reset_checkpoints = True
    if pd_decode_draft_prefill():
        # The draft prompt pass writes the draft KV and the carry.
        get_pd_draft_prefiller()(batch)
    else:
        dsa_topk = [req.output_dsa_topk_indices for req in batch.reqs]
        mamba_slots_cpu = _pd_checkpoint_slots_cpu(batch)
        seeder = get_pd_carry_seeder()
        if mamba_slots_cpu is not None:
            seeder(
                batch.req_pool_indices_cpu,
                torch.stack([req.hidden_states_tensor for req in batch.reqs]),
                # With index sharing the prefill ships each request's DSA top-k too.
                torch.stack(dsa_topk) if all(t is not None for t in dsa_topk) else None,
                mamba_slots_cpu=mamba_slots_cpu,
            )
            reset_checkpoints = False
        else:
            seeder(
                batch.req_pool_indices_cpu,
                torch.stack([req.hidden_states_tensor for req in batch.reqs]),
                # With index sharing the prefill ships each request's DSA top-k too.
                torch.stack(dsa_topk) if all(t is not None for t in dsa_topk) else None,
            )
    draft_input = HostPaddedChainDraftInput(
        bonus_tokens=last_tokens_tensor,
        new_seq_lens=batch.seq_lens.to(torch.int64),
    )
    return _relay_disagg_seed(
        batch, draft_input, future_map, reset_checkpoints=reset_checkpoints
    )


def build_disagg_block_input(
    original: SeedBuilder,
    batch: ScheduleBatch,
    last_tokens_tensor: torch.Tensor,
    future_map: FutureMap,
) -> SpecInput:
    # DFlash/DSpark seed only the bonus token; the draft context KV arrives with
    # the PD transfer of the draft pool, or comes from the shipped hidden rows.
    if not uses_host_batch(batch):
        return original(batch, last_tokens_tensor, future_map)
    from sglang_tpu.experimental import pd_decode_draft_prefill
    from sglang_tpu.experimental.speculative.block_info import (
        HostPaddedBlockDraftInput,
    )
    from sglang_tpu.experimental.speculative.pd_draft_prefill import (
        get_pd_draft_prefiller,
    )

    if pd_decode_draft_prefill():
        # The prefill shipped target hidden rows; project them into the draft KV here.
        get_pd_draft_prefiller()(batch)
    draft_input = HostPaddedBlockDraftInput(
        bonus_tokens=last_tokens_tensor,
        new_seq_lens=batch.seq_lens.to(torch.int64),
    )
    return _relay_disagg_seed(batch, draft_input, future_map)


def _relay_disagg_seed(
    batch: ScheduleBatch,
    draft_input: HostPaddedDraftInput,
    future_map: FutureMap,
    *,
    reset_checkpoints: bool = True,
) -> HostPaddedDraftInput:
    """Publish and stash the seed by pool row, as core's PD seed builders do."""
    from sglang.srt.managers.overlap_utils import RelayPayload

    assert batch.enable_overlap
    if reset_checkpoints:
        _reset_pd_checkpoints(batch)
    if batch.req_pool_indices.device.type == "cpu":
        batch.req_pool_indices = batch.req_pool_indices.to(
            batch.device, non_blocking=True
        )
    draft_input.future_indices = batch.req_pool_indices
    future_map.publish(draft_input.future_indices, batch.seq_lens)
    future_map.stash(
        draft_input.future_indices, RelayPayload.from_draft_input(draft_input)
    )
    return draft_input


def _pd_checkpoint_slots_cpu(batch: ScheduleBatch) -> torch.Tensor | None:
    """CPU mamba slot IDs to reset for a PD prebuilt batch, or None."""
    from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
    from sglang_tpu.mamba_pool import TpuMambaPool

    pool = batch.req_to_token_pool
    if not isinstance(pool, HybridReqToTokenPool):
        return None
    mamba_pool = pool.mamba_pool
    assert isinstance(mamba_pool, TpuMambaPool), type(mamba_pool)
    if mamba_pool.checkpoint_read_offsets is None:
        return None
    return torch.stack([req.kv.mamba_pool_idx.reshape(()) for req in batch.reqs])


def _reset_pd_checkpoints(batch: ScheduleBatch) -> None:
    # The transferred GDN state lands in each slot's own row, but a reused decode
    # slot keeps its previous read offset; prebuilt skips extend's reset.
    slots = _pd_checkpoint_slots_cpu(batch)
    if slots is not None:
        batch.req_to_token_pool.mamba_pool.clear_slots(slots)


def materialize_future_map(
    result: FutureMap, algorithm: SpeculativeAlgorithm, *args, **kwargs
) -> FutureMap:
    # A torch.empty buffer stays lazy and fuses into its first store, one program
    # per first-batch shape; an uploaded buffer is concrete.
    if algorithm.is_none():
        return result
    from sglang_tpu.compilation.recompilation_checker import (
        snapshot_recompilation_baseline,
    )

    result.output_tokens_buf = _uploaded_zeros_like(result.output_tokens_buf)
    result.new_seq_lens_buf = _uploaded_zeros_like(result.new_seq_lens_buf)
    # The map is built after the scheduler's warmup baseline.
    torch.accelerator.synchronize()
    snapshot_recompilation_baseline()
    return result


def _uploaded_zeros_like(buf: torch.Tensor) -> torch.Tensor:
    return torch.zeros(buf.shape, dtype=buf.dtype).to(buf.device)


def stage_prefill_tokens(original, batch):
    if not uses_host_batch(batch):
        return original(batch)
    assert batch.mix_running_indices is None, (
        "Host-padded spec does not support mixed chunks"
    )
    return batch.prefill_input_ids_cpu


def alloc_extend(
    original,
    tree_cache,
    prefix_lens,
    prefix_lens_cpu,
    seq_lens,
    seq_lens_cpu,
    last_loc,
    extend_num_tokens,
    req_pool_indices=None,
    batch=None,
    out_cache_loc_host=None,
    return_host=False,
):
    if uses_host_batch(batch):
        return_host = True
        if out_cache_loc_host is None:
            out_cache_loc_host = torch.empty((extend_num_tokens,), dtype=torch.int32)
    return original(
        tree_cache=tree_cache,
        prefix_lens=prefix_lens,
        prefix_lens_cpu=prefix_lens_cpu,
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens_cpu,
        last_loc=last_loc,
        extend_num_tokens=extend_num_tokens,
        req_pool_indices=req_pool_indices,
        batch=batch,
        out_cache_loc_host=out_cache_loc_host,
        return_host=return_host,
    )


def keep_host_padded_extend_outputs(original, forward_batch, logits_output):
    # finalize_forward_batch left HOST_PADDED extend logits at the batch bucket
    # and hidden at the token bucket; DP attention's unpadding would trim them
    # to the live rows, which the samplers and the draft prefill do not take.
    sampling_info = forward_batch.sampling_info
    if (
        logits_output is None
        or sampling_info is None
        or not is_host_padded(sampling_info)
        or forward_batch.forward_mode != ForwardMode.EXTEND
    ):
        return original(forward_batch, logits_output)
    logits, hidden = logits_output.next_token_logits, logits_output.hidden_states
    result = original(forward_batch, logits_output)
    logits_output.next_token_logits, logits_output.hidden_states = logits, hidden
    return result


def sample_host_padded_grammar(original, model_runner, logits_output, forward_batch):
    sampling_info = forward_batch.sampling_info
    if (
        sampling_info is None
        or not is_host_padded(sampling_info)
        or forward_batch.forward_mode != ForwardMode.EXTEND
    ):
        return original(model_runner, logits_output, forward_batch)
    if tpu_envs.SGLANG_TPU_SPEC_REQUEST_FEATURES.get() and _has_request_features(
        sampling_info, forward_batch
    ):
        return _sample_request_features(
            original, model_runner, logits_output, forward_batch
        )
    if not sampling_info.grammars:
        return original(model_runner, logits_output, forward_batch)

    # Grammar and the sampler consume live rows, while either the target head
    # or host sampling metadata can retain padding from a different bucket.
    rows = len(sampling_info)
    logits = logits_output.next_token_logits
    if logits.shape[0] != rows:
        logits_output.next_token_logits = logits[:rows]
    row_tensors = {
        name: value[:rows] if value.shape[0] != rows else value
        for name in ("acc_additive_penalties", "acc_scaling_penalties", "logit_bias")
        if (value := getattr(sampling_info, name)) is not None
    }
    forward_batch.sampling_info = replace(
        sampling_info, **sampling_info.host_params_at(rows), **row_tensors
    )
    try:
        return original(model_runner, logits_output, forward_batch)
    finally:
        forward_batch.sampling_info = sampling_info


def _has_request_features(sampling_info, forward_batch) -> bool:
    return (
        any(sampling_info.grammars or ())
        or sampling_info.logit_bias is not None
        or sampling_info.acc_additive_penalties is not None
        or sampling_info.acc_scaling_penalties is not None
        or forward_batch.return_logprob
    )


def _sample_request_features(original, model_runner, logits_output, forward_batch):
    """Prefill sampling of a featured batch at its physical logits rows.

    The features' warmed programs adjust the extend output's [cap, V] buffer and
    take logprobs of its first rows; the plain padded sampler, already warmed per
    bucket, samples those rows. The live-row path would compile per live count.
    """
    from sglang_tpu.experimental.speculative.request_features import (
        attach_token_logprobs,
        logit_adjustments,
        logprob_rows,
        without_request_features,
    )

    sampling_info = forward_batch.sampling_info
    padded_bs = sampling_info.host_pad_bs(len(sampling_info))
    logits = logits_output.next_token_logits
    if logits.shape[0] < padded_bs:
        # An eager outer logits processor emits live rows, as TpuSampler pads.
        logits = torch.nn.functional.pad(logits, (0, 0, 0, padded_bs - logits.shape[0]))
        logits_output.next_token_logits = logits
    rows = logits.shape[0]
    base = _extend_buffer(logits)
    has_grammar = any(sampling_info.grammars or ())
    # Request rows upload at the batch bucket; the programs leave the buffer's
    # other rows as they are.
    adjustments = logit_adjustments(
        reqs=None,
        sampling_info=sampling_info,
        rows=padded_bs,
        verify_tokens=None,
        has_grammar=has_grammar,
    )
    recompilation_point("featured prefill: uploads")
    if adjustments is not None:
        # Adjusted on the whole buffer: one program at the extend cap, and the
        # sampler gets rows of a buffer it alone holds, as its warmup does.
        base = adjustments.apply(base, width=1)
        logits = base if rows == base.shape[0] else base[:rows]
        logits_output.next_token_logits = logits
    return_logprob = forward_batch.return_logprob
    logprobs = None
    if return_logprob:
        # Before sampling: the sampler turns its logits into probabilities in place.
        # On the whole buffer, never a view of it: one input layout per buffer,
        # whichever bucket the batch fills.
        logprobs = logprob_rows(
            logits_output=logits_output,
            logits=base,
            temperatures=sampling_info.device_temperatures(base.shape[0]),
            width=1,
            top_logprobs_nums=forward_batch.top_logprobs_nums,
            token_ids_logprobs=forward_batch.token_ids_logprobs,
        )
    recompilation_point("featured prefill: adjust + logprob matrix")
    del logits, base
    forward_batch.sampling_info = without_request_features(sampling_info)
    forward_batch.return_logprob = False
    try:
        next_token_ids = original(model_runner, logits_output, forward_batch)
    finally:
        forward_batch.sampling_info = sampling_info
        forward_batch.return_logprob = return_logprob
    recompilation_point("featured prefill: sampler")
    if has_grammar:
        # Core syncs grammar samples across TP ranks: a rank that drew another
        # first token would walk its grammar, and every later mask, apart.
        model_runner.sampler._sync_token_ids_across_tp(next_token_ids, sampling_info)
    if logprobs is not None:
        assert next_token_ids.shape == (rows,), (next_token_ids.shape, rows)
        attach_token_logprobs(
            logits_output=logits_output, logprobs=logprobs, tokens=next_token_ids
        )
    recompilation_point("featured prefill: token sync + token logprobs")
    return next_token_ids


def _extend_buffer(logits: torch.Tensor) -> torch.Tensor:
    """The extend output's whole [extend cap, V] buffer when logits are its first
    rows, else logits (an eager outer processor's padded rows)."""
    base = logits._base
    if (
        base is None
        or base.dim() != 2
        or base.shape[1] != logits.shape[1]
        or logits.data_ptr() != base.data_ptr()
        or not base.is_contiguous()
        or logits.stride() != base.stride()
    ):
        return logits
    return base
def supports_kv_free_fence(original, spec_algorithm, *, copies_draft_tail):
    if is_experimental_spec(spec_algorithm):
        # commit writes draft KV after the accept tensors the result copies;
        # the copied draft tail (kv_fence_tail) is an output of that write.
        return copies_draft_tail
    return original(spec_algorithm, copies_draft_tail=copies_draft_tail)


def supports_pd_decode_swa_hicache(original, spec_algorithm):
    if is_experimental_spec_worker(spec_algorithm):
        # The block draft's KV at i is projected from the target hidden at i and
        # written for every prompt and committed token, so unigram radix keys and
        # the full-anchored draft sidecar cover it; this extends DFlash to DSpark.
        return True
    return original(spec_algorithm)


def need_topk(original, spec_algorithm):
    # HostPaddedDraftInput carries an empty topk placeholder; an EAGLE topk relay
    # would route it through the EAGLE device-accept resolve.
    if is_experimental_chain(spec_algorithm):
        return False
    return original(spec_algorithm)


def supports_tpu_direct_compile(original, spec_algorithm):
    # The chain worker's fused draft and draft rows are direct-compiled.
    if is_experimental_chain(spec_algorithm):
        return True
    return original(spec_algorithm)


def spec_need_hidden_states(original):
    # The chain carry lives in a req-pool-indexed device table, never in FutureMap.
    algorithm = SpeculativeAlgorithm.from_string(get_spec().speculative_algorithm)
    if is_experimental_chain(algorithm):
        return False
    return original()


def kimi_spec_defaults(original, server_args):
    from sglang.srt.arg_groups.overrides import resolving_view
    from sglang_tpu.experimental import experimental_spec_enabled

    cfg = resolving_view(server_args)
    if (
        cfg.speculative_algorithm in ("DSPARK", "DFLASH")
        and experimental_spec_enabled()
    ):
        return None
    return original(server_args)


def budget_pd_hidden_pool(result, kvc):
    """Count the PD hidden pool in the KV budget of the server that builds it."""
    from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator
    from sglang.srt.runtime_context import get_parallel
    from sglang_tpu.experimental import pd_decode_draft_prefill
    from sglang_tpu.experimental.speculative.pd_draft_prefill import (
        pd_hidden_bytes_per_token,
    )

    parallel = get_parallel()
    if (
        not pd_decode_draft_prefill()
        or get_disagg().disaggregation_mode == "null"
        or kvc.is_draft_worker
        or not is_experimental_spec(kvc.spec_algorithm)
        # A PP prefill holds the pool on its last stage only, with the draft.
        or parallel.pp_rank != parallel.pp_size - 1
    ):
        return result
    # isinstance: the platform's MXINT8 pricing subclass sizes like its base.
    if not isinstance(result, DefaultPoolConfigurator):
        raise NotImplementedError(
            "SGLANG_TPU_PD_DECODE_DRAFT_PREFILL sizes its hidden pool in the default "
            f"KV budget only, not {type(result).__name__}; pass "
            "--disable-hybrid-swa-memory."
        )
    result._cell_size += pd_hidden_bytes_per_token(
        kvc.spec_aux_config, kvc.model_config, kvc.model_dtype
    )
    return result


def reject_overlong_pd_draft_prompt(original, queue, req) -> bool:
    """Abort just a prompt longer than the decode's draft prompt pass takes, before
    its KV transfer, instead of raising in the decode loop."""
    if original(queue, req):
        return True
    from http import HTTPStatus

    from sglang.srt.disaggregation.utils import prepare_abort
    from sglang_tpu.experimental.speculative.pd_draft_prefill import (
        pd_draft_prompt_cap,
    )

    cap = pd_draft_prompt_cap()
    # Conservative: the pass covers the prompt past any decode-side cached prefix.
    if cap is None or len(req.origin_input_ids) <= cap:
        return False
    message = (
        f"Request {req.rid} has a {len(req.origin_input_ids)}-token prompt; "
        "SGLANG_TPU_PD_DECODE_DRAFT_PREFILL runs the draft over a whole prompt, up "
        f"to the decode's largest extend bucket {cap} (--tpu-compile-tokens)."
    )
    logger.error(message)
    prepare_abort(req, message, status_code=HTTPStatus.BAD_REQUEST)
    queue.scheduler.output_streamer.stream_output([req], req.return_logprob)
    return True


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType

    schedule = "sglang.srt.managers.schedule_batch.ScheduleBatch."
    hooks = [
        (
            "sglang.srt.arg_groups.kimi_k3_hook.apply_kimi_k3_spec_backend_defaults",
            kimi_spec_defaults,
            HookType.AROUND,
        ),
        (
            "sglang.srt.speculative.spec_utils.spec_need_hidden_states",
            spec_need_hidden_states,
            HookType.AROUND,
        ),
        (
            "sglang.srt.speculative.spec_info.SpeculativeAlgorithm.need_topk",
            need_topk,
            HookType.AROUND,
        ),
        (
            "sglang.srt.speculative.spec_info.SpeculativeAlgorithm.supports_kv_free_fence",
            supports_kv_free_fence,
            HookType.AROUND,
        ),
        (
            "sglang.srt.speculative.spec_info.SpeculativeAlgorithm.supports_pd_decode_swa_hicache",
            supports_pd_decode_swa_hicache,
            HookType.AROUND,
        ),
        (
            "sglang.srt.speculative.spec_info.SpeculativeAlgorithm.supports_tpu_direct_compile",
            supports_tpu_direct_compile,
            HookType.AROUND,
        ),
        (schedule + "init_new", initialize_host_batch, HookType.AFTER),
        (schedule + "copy", copy_host_batch, HookType.AFTER),
        (schedule + "_filter_model_inputs", filter_model_inputs, HookType.AROUND),
        (schedule + "_merge_model_inputs", merge_model_inputs, HookType.AROUND),
        (schedule + "_filter_spec_input", filter_spec_input, HookType.AROUND),
        (schedule + "_merge_spec_input", merge_spec_input, HookType.AROUND),
        (
            "sglang.srt.model_executor.pool_configurator.create_memory_pool_configurator",
            budget_pd_hidden_pool,
            HookType.AFTER,
        ),
        (
            "sglang.srt.disaggregation.decode.DecodePreallocQueue._check_if_req_exceed_kv_capacity",
            reject_overlong_pd_draft_prompt,
            HookType.AROUND,
        ),
        (
            "sglang.srt.sampling.sampling_batch_info.SamplingBatchInfo.from_schedule_batch",
            sampling_from_batch,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.overlap_utils._stage_prefill_tokens",
            stage_prefill_tokens,
            HookType.AROUND,
        ),
        (
            "sglang.srt.mem_cache.allocation.alloc_paged_token_slots_extend",
            alloc_extend,
            HookType.AROUND,
        ),
    ]
    if experimental_spec_enabled():
        # Hot paths every spec batch takes (non-spec batches return immediately);
        # skipped when SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER=0 at import time.
        hooks += [
            (
                "sglang.srt.speculative.spec_utils.spec_prepare_for_decode",
                prepare_spec_decode,
                HookType.AROUND,
            ),
            (
                "sglang.srt.speculative.eagle_disaggregation."
                "build_eagle_disagg_draft_input",
                build_disagg_eagle_input,
                HookType.AROUND,
            ),
            (
                "sglang.srt.speculative.dflash_disaggregation."
                "build_dflash_disagg_draft_input",
                build_disagg_block_input,
                HookType.AROUND,
            ),
            (
                "sglang.srt.speculative.dspark_disaggregation."
                "build_dspark_disagg_draft_input",
                build_disagg_block_input,
                HookType.AROUND,
            ),
            (
                "sglang.srt.model_executor.model_runner.ModelRunner.sample",
                sample_host_padded_grammar,
                HookType.AROUND,
            ),
            (
                "sglang.srt.model_executor.forward_batch_info.ForwardBatch."
                "post_forward_mlp_sync_batch",
                keep_host_padded_extend_outputs,
                HookType.AROUND,
            ),
        ]
    return hooks
