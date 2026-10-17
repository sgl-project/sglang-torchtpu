# SPDX-License-Identifier: Apache-2.0
"""Consult the TPU platform's speculative worker factory under the in-tree identity.

Why: core's SpeculativeAlgorithm.get_platform_worker_cls asks
     current_platform.get_speculative_worker_cls only when is_out_of_tree(), so
     under SGLANG_PLATFORM=tpu (PlatformEnum.TPU) TpuSRTPlatform's factory,
     which serves the experimental workers, would never be asked.
How: AFTER SpeculativeAlgorithm.get_platform_worker_cls; on an in-tree platform,
     return current_platform.get_speculative_worker_cls(algorithm=<name>). Under
     tpu_oot core already asked the platform, so its answer stands.
Upstream PR or issue: none; tpu_oot uses the upstream seam as is.
Remove when: TPU runs only as the tpu_oot platform.
"""

from __future__ import annotations

from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


def consult_in_tree_platform_worker(
    result: type | None, algorithm: SpeculativeAlgorithm
) -> type | None:
    from sglang.srt.platforms import current_platform

    if current_platform.is_out_of_tree():
        return result
    return current_platform.get_speculative_worker_cls(algorithm=algorithm.name)
