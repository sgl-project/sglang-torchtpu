# SPDX-License-Identifier: Apache-2.0
"""The TPU scheduler's backend collaborators, one instance per scheduler."""

from sglang.srt.managers.scheduler_components.backend_extension import (
    SchedulerExtension,
)


class TpuSchedulerExtension(SchedulerExtension):
    # ------------------------------------------------------------------
    # Overlap relay, result readback and KV page lifetime
    # ------------------------------------------------------------------

    def create_future_map(self, algorithm, device, req_to_token_pool, **kwargs):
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
