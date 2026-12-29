# SPDX-License-Identifier: Apache-2.0
"""The speculative worker class the TPU platform serves each algorithm with."""

from __future__ import annotations

from sglang.srt.distributed.parallel_state import model_parallel_is_initialized
from sglang.srt.runtime_context import get_context, get_parallel, get_spec
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang_tpu.experimental import (
    is_experimental_chain,
    is_experimental_spec_worker,
)


def select_spec_worker_cls(algorithm: str) -> type[BaseSpecWorker] | None:
    """The TPU worker for ``algorithm``, or None to keep core's worker.

    With the experimental worker enabled, MTP (NEXTN) and EAGLE3 get
    TpuChainSpecWorker and DFLASH/DSPARK get TpuBlockSpecWorker; a PP stage
    before the last gets the draftless TpuPipelineStageWorker instead. Without
    it, EAGLE (MTP) and EAGLE3 get core's EAGLE driver with TPU draft execution,
    TpuEagleWorker.
    """
    spec_algorithm = SpeculativeAlgorithm.from_string(algorithm)
    chain = is_experimental_chain(spec_algorithm)
    if not chain and not is_experimental_spec_worker(spec_algorithm):
        return _eagle_driver_cls(spec_algorithm)
    if not _runs_last_pp_stage():
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.experimental.speculative.pipeline_stage_worker import (
            TpuPipelineStageWorker,
            pipeline_stage_worker_cls,
        )

        if chain and tpu_envs.SGLANG_TPU_SPEC_REQUEST_FEATURES.get():
            from sglang_tpu.experimental.speculative.request_features import (
                TpuChainSpecWorkerWithRequestFeatures,
            )

            return pipeline_stage_worker_cls(TpuChainSpecWorkerWithRequestFeatures)
        return TpuPipelineStageWorker
    if chain:
        from sglang_tpu.envs import envs as tpu_envs

        if tpu_envs.SGLANG_TPU_SPEC_REQUEST_FEATURES.get():
            from sglang_tpu.experimental.speculative.request_features import (
                TpuChainSpecWorkerWithRequestFeatures,
            )

            return TpuChainSpecWorkerWithRequestFeatures
        from sglang_tpu.experimental.speculative.chain_spec_worker import (
            TpuChainSpecWorker,
        )

        return TpuChainSpecWorker
    from sglang_tpu.experimental.speculative.block_spec_worker import (
        TpuBlockSpecWorker,
    )

    return TpuBlockSpecWorker


def _eagle_driver_cls(spec_algorithm: SpeculativeAlgorithm) -> type | None:
    """TpuEagleWorker wherever core's create_worker would build EAGLEWorkerV2.

    Mirrors the EAGLE branch of SpeculativeAlgorithm.create_worker, which the
    platform answer preempts; test_tpu_spec_worker_selection toggles every
    argument that branch reads, so a new one fails there until mirrored here.
    """
    if (
        spec_algorithm
        not in (
            SpeculativeAlgorithm.EAGLE,
            SpeculativeAlgorithm.EAGLE3,
        )
        or _multi_layer_eagle()
    ):
        return None
    from sglang_tpu.eagle_worker_tpu import TpuEagleWorker

    return TpuEagleWorker


def _runs_last_pp_stage() -> bool:
    # Server-argument resolution asks too (adaptive_unsupported_reason), before
    # any process group exists; only whether a plugin worker serves matters there.
    if not model_parallel_is_initialized():
        return True
    return get_parallel().pp_group.is_last_rank


def _multi_layer_eagle() -> bool:
    # Core builds MultiLayerEagleWorkerV2 then. Server-argument resolution asks
    # before the spec config is published; adaptive_unsupported_reason, the
    # reader there, refuses multi-layer EAGLE either way.
    return (
        get_context().is_config_namespace_published("spec")
        and get_spec().enable_multi_layer_eagle
    )
