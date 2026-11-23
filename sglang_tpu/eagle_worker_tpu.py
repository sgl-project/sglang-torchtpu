# SPDX-License-Identifier: Apache-2.0
"""Core's EAGLE driver as the TPU platform serves it.

With the plugin spec workers off (SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER=0 and
SGLANG_TPU_HOST_PADDING_NO_D2H=0), the TPU platform serves EAGLE, MTP and EAGLE3
with ``TpuEagleWorker`` (``experimental/speculative/worker_selection.py``).
"""

from __future__ import annotations

from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2


class TpuEagleWorker(EAGLEWorkerV2):
    pass
