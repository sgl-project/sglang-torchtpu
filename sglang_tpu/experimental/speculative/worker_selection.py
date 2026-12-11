# SPDX-License-Identifier: Apache-2.0
"""The speculative worker class the TPU platform serves each algorithm with."""

from __future__ import annotations

from sglang.srt.distributed.parallel_state import model_parallel_is_initialized
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang_tpu.experimental import (
    is_experimental_chain,
    is_experimental_spec_worker,
)


def select_spec_worker_cls(algorithm: str) -> type[BaseSpecWorker] | None:
    """The plugin worker for ``algorithm``, or None to keep core's worker.

    With the experimental worker enabled, MTP (NEXTN) and EAGLE3 get
    TpuChainSpecWorker and DFLASH/DSPARK get TpuBlockSpecWorker; a PP stage
    before the last gets the draftless TpuPipelineStageWorker instead, with the
    last stage's request capabilities.
    """
    spec_algorithm = SpeculativeAlgorithm.from_string(algorithm)
    chain = is_experimental_chain(spec_algorithm)
    if not chain and not is_experimental_spec_worker(spec_algorithm):
        return None
    last_stage_cls = _last_stage_worker_cls(chain=chain)
    if not _runs_last_pp_stage():
        from sglang_tpu.experimental.speculative.pipeline_stage_worker import (
            pipeline_stage_worker_cls,
        )

        return pipeline_stage_worker_cls(last_stage_cls)
    return last_stage_cls


def _last_stage_worker_cls(*, chain: bool) -> type[BaseSpecWorker]:
    if chain:
        from sglang_tpu.experimental.speculative.chain_spec_worker import (
            TpuChainSpecWorker,
        )

        return TpuChainSpecWorker
    from sglang_tpu.experimental.speculative.block_spec_worker import (
        TpuBlockSpecWorker,
    )

    return TpuBlockSpecWorker


def _runs_last_pp_stage() -> bool:
    # Server-argument resolution asks too (adaptive_unsupported_reason), before
    # any process group exists; only whether a plugin worker serves matters there.
    if not model_parallel_is_initialized():
        return True
    return get_parallel().pp_group.is_last_rank
