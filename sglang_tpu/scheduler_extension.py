# SPDX-License-Identifier: Apache-2.0
"""The TPU scheduler's backend collaborators, one instance per scheduler."""

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers.scheduler_components.backend_extension import (
    SchedulerExtension,
)
from sglang.srt.runtime_context import get_memory, get_parallel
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

    # ------------------------------------------------------------------
    # Lifetime
    # ------------------------------------------------------------------

    def close(self):
        if self.result_copier is not None:
            self.result_copier.close()
