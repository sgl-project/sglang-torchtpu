# SPDX-License-Identifier: Apache-2.0
"""The out-of-tree TPU platform (``SGLANG_PLATFORM=tpu_oot``).

Inherits everything from the in-tree :class:`TpuSRTPlatform`; adds the OOT
identity and the methods the core tree's ``is_out_of_tree()`` gates call.
"""

from __future__ import annotations

import logging
import os

import torch

from sglang.srt.platforms.device_mixin import PlatformEnum
from sglang_tpu.tpu_platform import (
    _DEFAULT_DRAFT_ATTENTION_BACKEND as _DEFAULT_DRAFT_ATTENTION_BACKEND,
)
from sglang_tpu.tpu_platform import (
    _SUPPORTED_DRAFT_ATTENTION_BACKENDS as _SUPPORTED_DRAFT_ATTENTION_BACKENDS,
)
from sglang_tpu.tpu_platform import (
    _SUPPORTED_SPEC_ALGORITHMS as _SUPPORTED_SPEC_ALGORITHMS,
)
from sglang_tpu.tpu_platform import (
    TpuSRTPlatform,
)

logger = logging.getLogger(__name__)

# Set by worker_env.monkey_patch_torch_tpu_env in the scheduler worker;
# unlike WORLD_SIZE, no launcher exports it into the parent environment.
_WORKER_BOOTSTRAP_MARKER = "SGLANG_TPU_CACHE_DP_SCOPE"


class TpuOOTPlatform(TpuSRTPlatform):
    """TPU presented to SGLang as an out-of-tree platform."""

    _enum = PlatformEnum.OOT

    def is_tpu(self) -> bool:
        # The core tree's is_tpu() sites must keep seeing True under the OOT enum.
        return True

    def init_backend(self) -> None:
        # model_runner.py calls this at module import on the OOT path, in every
        # process and before the per-rank TPU env exists; the worker bootstrap
        # (TpuSRTPlatform.prepare_worker) calls it again; that call is the real one.
        if os.environ.get(_WORKER_BOOTSTRAP_MARKER) is None:
            logger.debug("Deferring TPU backend init to the worker bootstrap.")
            return
        super().init_backend()

    def get_full_graph_backend_cls(self) -> None:
        # The upstream default; TPU compiles whole graphs through TpuGraphRunner.
        return None

    def get_torch_profiler_activity_str(self) -> str:
        # Activity name routed by profiler_manager; torch_tpu aliases
        # ProfilerActivity.TPU to PrivateUse1 on torch >= 2.12.
        return "TPU"

    def get_torch_profiler_activity(self) -> torch.profiler.ProfilerActivity:
        return torch.profiler.ProfilerActivity.PrivateUse1
