# SPDX-License-Identifier: Apache-2.0
"""The TPU scheduler's backend collaborators, one instance per scheduler."""

from contextlib import nullcontext
from typing import Optional

import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_components.backend_extension import (
    SchedulerExtension,
)
from sglang.srt.runtime_context import get_memory, get_parallel
from sglang.srt.speculative.eagle_utils import get_draft_recurrent_hidden_state_spec
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang_tpu._logging import get_logger

logger = get_logger(__name__)


def _uses_tpu_dma_hicache(enable_hierarchical_cache: bool) -> bool:
    from sglang_tpu.tpu_dma_hicache import is_tpu_dma_hicache_backend

    return enable_hierarchical_cache and is_tpu_dma_hicache_backend(
        get_memory().hicache_io_backend
    )


def _has_custom_future_map_factory(algorithm) -> bool:
    """Whether a non-builtin algorithm defines its own FutureMap factory."""
    if isinstance(algorithm, SpeculativeAlgorithm):
        return False
    from sglang.srt.speculative.spec_registry import CustomSpecAlgo

    if getattr(algorithm, "__dict__", {}).get("create_future_map") is not None:
        return True
    factory = getattr(type(algorithm), "create_future_map", None)
    base_factory = getattr(CustomSpecAlgo, "create_future_map", None)
    return factory is not None and factory is not base_factory


class TpuSchedulerExtension(SchedulerExtension):
    def __init__(self):
        self.result_copier = None
        # Pipeline chunk admission: the profiled step cost, the spread the ranks
        # agreed on, the admission cap, and the cached prefix tokens of each
        # waiting request, matched once.
        self.chunk_cost = None
        self.chunk_spread = None
        self.chunked_prefill_size = None
        self.cached_prefix: dict[str, int] = {}
        self._inflight_kv_write_page_ids: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------
    # Overlap relay, result readback and KV page lifetime
    # ------------------------------------------------------------------

    def create_future_map(self, algorithm, device, req_to_token_pool, **kwargs):
        if _has_custom_future_map_factory(algorithm):
            return algorithm.create_future_map(device, req_to_token_pool, **kwargs)
        from sglang_tpu.experimental import experimental_spec_enabled
        from sglang_tpu.future_map import TpuFutureMap
        from sglang_tpu.host_padding_relay import HostPaddingFutureMap

        map_cls = TpuFutureMap
        if (
            algorithm.is_none()
            and getattr(req_to_token_pool, "_tpu_relay_bucketer", None) is not None
        ):
            map_cls = HostPaddingFutureMap
        future_map = map_cls(device, algorithm, req_to_token_pool, **kwargs)
        if experimental_spec_enabled():
            from sglang_tpu.hooks.experimental_spec import materialize_future_map

            future_map = materialize_future_map(future_map, algorithm)
        return future_map

    def init_result_copier(
        self,
        *,
        enable_overlap,
        forward_may_outlive_scheduling,
        disaggregation_mode,
        enable_hierarchical_cache,
    ):
        if enable_overlap and envs.SGLANG_TPU_ASYNC_COPY_WORKER.get():
            from sglang_tpu.result_copy_worker import TPUAsyncCopyWorker

            # The KV free fence releases pages once copy_done completes.
            self.result_copier = TPUAsyncCopyWorker(
                copy_draft_tail=self._needs_kv_free_fence(
                    forward_may_outlive_scheduling=forward_may_outlive_scheduling,
                    disaggregation_mode=disaggregation_mode,
                    enable_hierarchical_cache=enable_hierarchical_cache,
                )
            )
            logger.info("TPU async result-copy worker enabled")

    def copy_result_to_cpu(self, result, *, return_logprob, return_hidden_states):
        if self.result_copier is None:
            return False
        self.result_copier.submit(
            result,
            return_logprob=return_logprob,
            return_hidden_states=return_hidden_states,
        )
        return True

    @staticmethod
    def _needs_kv_free_fence(
        *,
        forward_may_outlive_scheduling,
        disaggregation_mode,
        enable_hierarchical_cache,
    ):
        """Whether unordered DMAs can touch pages an in-flight forward uses:
        TPU DMA HiCache loads and backups, or KV arriving on a PD decode server."""
        if not forward_may_outlive_scheduling:
            return False
        if disaggregation_mode == DisaggregationMode.DECODE:
            # The PP decode loop drives no fence hooks.
            # TODO(norx1991): add the fence hooks there,
            # or reject PP PD decode at startup.
            return get_parallel().pp_size == 1
        return _uses_tpu_dma_hicache(enable_hierarchical_cache)

    def create_kv_free_fence(
        self,
        *,
        allocator,
        device_module,
        spec_algorithm,
        forward_may_outlive_scheduling,
        disaggregation_mode,
        enable_hierarchical_cache,
        tree_cache,
    ):
        if not self._needs_kv_free_fence(
            forward_may_outlive_scheduling=forward_may_outlive_scheduling,
            disaggregation_mode=disaggregation_mode,
            enable_hierarchical_cache=enable_hierarchical_cache,
        ):
            return None
        from sglang_tpu.kv_free_fence import (
            fence_hicache_backups,
            install_kv_free_fence,
            kv_free_fence_unsupported_reason,
        )

        pp = get_parallel().pp_size > 1
        uses_dma_hicache = _uses_tpu_dma_hicache(enable_hierarchical_cache)
        fence_kwargs = dict(
            # A PP stage retires a forward on an event recorded after its whole
            # run_batch, draft writes included, not on a copied result tensor.
            spec_algorithm=SpeculativeAlgorithm.NONE if pp else spec_algorithm,
            copies_draft_tail=self.result_copier is not None
            and self.result_copier.copy_draft_tail,
        )
        reason = kv_free_fence_unsupported_reason(allocator, **fence_kwargs)
        if (
            pp
            and disaggregation_mode == DisaggregationMode.NULL
            and not spec_algorithm.is_none()
        ):
            reason = (
                "the unified PP loop commits speculative KV while processing "
                "results, after the launch event the fence retires on."
            )
        if reason is not None:
            # Unfenced, a DMA into a freed page can land before an in-flight
            # forward's write to it and be overwritten without any error.
            needed_by = (
                f"--hicache-io-backend {get_memory().hicache_io_backend}"
                if uses_dma_hicache
                else "A PD decode server under overlap scheduling"
            )
            fix = (
                "Disable hierarchical cache to run pipeline parallelism without it."
                if pp
                else "Pass --disable-overlap-schedule to run without it."
            )
            raise ValueError(f"{needed_by} needs the KV free fence: {reason} {fix}")
        fence = install_kv_free_fence(
            allocator, synchronize_device=device_module.synchronize, **fence_kwargs
        )
        if uses_dma_hicache:
            fence_hicache_backups(tree_cache.cache_controller, fence)
        return fence

    def validate_pending_results(self, spec_algorithm, num_pending):
        if spec_algorithm.is_dflash():
            # The verify window spans a single commit, so a second
            # unprocessed forward would silently address the wrong KV slots.
            assert num_pending <= 1

    def sched_pack_cut_enabled(self) -> bool:
        """Whether steady-decode scheduler hot-path packing cuts are active."""
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.envs import host_ceiling_cut_flag

        return host_ceiling_cut_flag(tpu_envs.SGLANG_TPU_DSV41_HOST_CUT_SCHED_PACK)

    def should_skip_steady_decode_ingest(self, scheduler) -> bool:
        """Rank-identical steady-decode ingest_requests() stride guard.

        Skips ``K - 1`` of every ``K`` steady-decode polls ONLY when every TP
        rank observes identical steady decode state (empty waiting queue, active
        pure-decode batch with unchanged live request count, no request
        finishing, not paused, no UOCR release, TP-only ``pp_size == 1`` and
        ``not attn_dp_enabled``). Always returns False on idle, prefill/extend,
        arrival, finish, or when stride < 2 so TP ranks stay strictly in
        lockstep. Intentionally does NOT branch on ``health_monitor._pending``,
        whose TTL expires using rank-local ``time.monotonic()`` (a cross-rank
        wall-clock straddle would otherwise cause TP deadlock).
        """
        from sglang_tpu.envs import host_ceiling_ingest_stride

        stride = host_ceiling_ingest_stride()
        if stride < 2:
            scheduler._steady_decode_ingest_streak = 0
            return False
        last = scheduler.last_batch
        running = scheduler.running_batch
        uocr = getattr(scheduler, "uocr_runtime", None)
        steady = (
            not scheduler.attn_dp_enabled
            and get_parallel().pp_size == 1
            and not scheduler.pause_state.paused
            and not scheduler.pause_state.holds_inputs()
            and not scheduler.waiting_queue
            and last is not None
            and not last.is_empty()
            and last.forward_mode.is_decode()
            and not last.is_extend_in_batch
            and getattr(last, "mixed_verify", None) is None
            and running is not None
            and not running.is_empty()
            and running.batch_size() == last.batch_size()
            and not scheduler.should_process_last_batch_early(last)
            and (uocr is None or not uocr.released)
        )
        if not steady:
            scheduler._steady_decode_ingest_streak = 0
            return False
        streak = getattr(scheduler, "_steady_decode_ingest_streak", 0)
        scheduler._steady_decode_ingest_streak = streak + 1
        # Ingest immediately on streak 0 (first decode step after extend/idle/change),
        # then skip on 1..stride-1 and ingest on stride, 2*stride, ...
        return (streak % stride) != 0

    def make_result_copy_event(self, batch_result, default_factory):
        if (
            self.sched_pack_cut_enabled()
            and self.result_copier is not None
            and getattr(self.result_copier, "read_on_main", None) == "sync"
            and getattr(batch_result, "_tpu_packed_result", None) is not None
        ):
            from sglang_tpu.tpu_dma_hicache import NOOP_EVENT

            return NOOP_EVENT
        return default_factory()

    # ------------------------------------------------------------------
    # Startup compilation
    # ------------------------------------------------------------------

    def graph_warmup_context(self):
        if envs.SGLANG_DIRECT_COMPILE_ASYNC.get():
            from sglang_tpu.compilation.warmup_queue import collect_warmups

            return collect_warmups()
        return nullcontext()

    def precompile_spec_ops(self, *, target_runner, draft_worker, vocab_size):
        if draft_worker.draft_worker is None:
            # Under PP only the last stage hosts the draft; the other stages keep
            # a draftless spec worker and run no spec ops.
            return
        from sglang_tpu.compilation.spec_decode_compile_policy import (
            BaseSpecDecodeCompilePolicyMixin,
        )
        from sglang_tpu.spec_op_precompile import precompile_spec_v2_ops

        compile_policy = target_runner.compile_policy
        if not isinstance(compile_policy, BaseSpecDecodeCompilePolicyMixin):
            return
        assert compile_policy.b_bucketer is not None

        draft_runner = draft_worker.draft_worker.draft_runner
        hidden_size, hidden_dtype = get_draft_recurrent_hidden_state_spec(draft_runner)
        if hidden_size is None or hidden_dtype is None:
            return
        draft_vocab_size = (
            getattr(draft_runner.model.config, "draft_vocab_size", None)
            or draft_runner.model.config.vocab_size
        )
        precompile_spec_v2_ops(
            device=torch.device(target_runner.device),
            physical_batch_buckets=compile_policy.b_bucketer.buckets,
            num_verify_tokens=compile_policy.draft_token_num,
            vocab_size=vocab_size,
            draft_vocab_size=draft_vocab_size,
            hidden_size=hidden_size,
            hidden_dtype=hidden_dtype,
        )

    # ------------------------------------------------------------------
    # Prefill admission
    # ------------------------------------------------------------------

    def init_chunked_prefill(
        self, *, runner, page_size, chunked_prefill_size, world_group
    ):
        if get_parallel().pp_size > 1:
            from sglang_tpu.pp_chunk_scheduler import profile_cost_model

            profiled = profile_cost_model(
                runner=runner,
                page_size=page_size,
                chunked_prefill_size=chunked_prefill_size,
                world_group=world_group,
            )
            if profiled is not None:
                self.chunk_cost, self.chunk_spread = profiled
                # The scheduler sets its admission cap once, before this call.
                self.chunked_prefill_size = chunked_prefill_size

    def prefill_adder_options(
        self, adder_cls, *, waiting_queue, chunked_req, mbs, last_mbs, tree_cache
    ):
        if self.chunk_cost is None:
            return adder_cls, {}
        from sglang_tpu.pp_chunk_scheduler import (
            TpuPipelinePrefillAdder,
            lap_record,
            lap_totals,
            pending_step_limit,
        )

        step_limit = pending_step_limit(
            cost=self.chunk_cost,
            spread=self.chunk_spread,
            chunked_prefill_size=self.chunked_prefill_size,
            cached_prefix=self.cached_prefix,
            waiting_queue=waiting_queue,
            chunked_req=chunked_req,
            mbs=mbs,
            last_mbs=last_mbs,
            tree_cache=tree_cache,
        )
        # The lap: launches since this slot's last one (lap_record).
        lap_tokens, lap_ms = lap_totals(
            lap_record(mbs=mbs, last_mbs=last_mbs), self.chunk_cost
        )
        return TpuPipelinePrefillAdder, {
            "cost": self.chunk_cost,
            "step_limit": step_limit,
            # The fill grows a chunk up to the lap's slowest prefill step.
            "inflight_ms": lap_ms,
            "lap_tokens": lap_tokens,
            "lap_ms": lap_ms,
        }

    def hicache_load_page_ids(self, *, disaggregation_mode, load_indices, allocator):
        if (
            disaggregation_mode != DisaggregationMode.PREFILL
            or not envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.get()
            or not load_indices
        ):
            return None
        from sglang_tpu.prefill_early_send import tpu_hicache_load_page_ids

        # The allocator's page, which DCP widens beyond the radix page, is the unit
        # the early-send clips compare against.
        return tpu_hicache_load_page_ids(
            page_size=allocator.page_size, load_indices=load_indices
        )

    # ------------------------------------------------------------------
    # Disaggregated prefill senders
    # ------------------------------------------------------------------

    def group_drained(self, senders, groups):
        # TPU ranks must free in the same step to admit matching batches.
        bits = torch.tensor(
            [sender.drained() for sender in senders], dtype=torch.uint8, device="cpu"
        )
        for group in groups:
            if group is not None and torch.distributed.get_world_size(group) > 1:
                torch.distributed.all_reduce(
                    bits, op=torch.distributed.ReduceOp.MIN, group=group
                )
        return [bool(bit) for bit in bits.tolist()]

    def poll_drained(self, senders, groups):
        # Abort seals each sender before the group samples its drain state.
        for sender in senders:
            sender.poll()
        yield from self.group_drained(senders, groups)

    def update_early_send_inflight_writes(self, scheduler, inflight_batch) -> None:
        if inflight_batch is None:
            self._inflight_kv_write_page_ids = None
            return
        if not envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.get():
            return
        from sglang_tpu.prefill_early_send import tpu_compute_inflight_kv_write_pages

        self._inflight_kv_write_page_ids = tpu_compute_inflight_kv_write_pages(
            scheduler, inflight_batch
        )

    def prepare_cached_prefix_early_send(
        self,
        scheduler,
        req,
        cached_end: int,
        *,
        hicache_load_page_ids=None,
    ) -> int:
        from sglang_tpu.prefill_early_send import (
            tpu_clip_cached_prefix_send_end,
            tpu_clip_hicache_load_send_end,
        )

        # This batch's HiCache loads land after this send, before its forward.
        cached_end = tpu_clip_hicache_load_send_end(
            scheduler=scheduler,
            req=req,
            candidate_send_end=cached_end,
            hicache_load_page_ids=hicache_load_page_ids,
        )
        if cached_end <= req.start_send_idx:
            return cached_end
        if scheduler.enable_overlap:
            # TPU cannot send pages the in-flight forward might write, since
            # those pages might be partially updated.
            # TODO(norx1991): PP turns overlap off and skips this clip; its stages
            # need their own ordering of this send against in-flight forwards.
            cached_end = tpu_clip_cached_prefix_send_end(
                scheduler,
                req,
                cached_end,
                inflight_write_page_ids=self._inflight_kv_write_page_ids,
            )
        return cached_end

    # ------------------------------------------------------------------
    # Pipeline parallelism
    # ------------------------------------------------------------------

    def create_pipeline_transport(
        self, *, model_runner, pp_group, stage_group, world_group, depth
    ):
        from sglang_tpu.pp_scheduler import (
            TpuPipelineTransport,
            build_scheduler_pp_wave,
        )

        wave, comm_stream = build_scheduler_pp_wave(
            model_runner=model_runner,
            pp_group=pp_group,
            stage_group=stage_group,
            world_group=world_group,
        )
        return TpuPipelineTransport(wave, depth, comm_stream)

    # ------------------------------------------------------------------
    # Lifetime
    # ------------------------------------------------------------------

    def close(self):
        if self.result_copier is not None:
            self.result_copier.close()
