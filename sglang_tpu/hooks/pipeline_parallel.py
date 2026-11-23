# SPDX-License-Identifier: Apache-2.0
"""TPU pipeline-parallel adaptations.

check_pipeline_parallel_compat
  Why: Core's PP check admits only EAGLE and DSPARK, but the TPU target relays
       the Eagle3 and DFlash aux captures across stages (see sglang_tpu.pp_wave).
  How: AROUND check_pipeline_parallel_compat; EAGLE3 runs the core check as
       EAGLE, DFLASH on the experimental worker as DSPARK (a PD prefill that
       only seeds the draft KV), every other configuration runs it unchanged.
  Upstream PR or issue: not filed.
  Remove when: core asks the platform which speculative algorithms PP supports.
"""

from __future__ import annotations

from typing import Any, Callable


class _AsAlgorithm:
    """A config whose speculative algorithm reads as another; other fields pass through."""

    __slots__ = ("_cfg", "_algorithm")

    def __init__(self, cfg: Any, algorithm: str) -> None:
        self._cfg = cfg
        self._algorithm = algorithm

    def __getattr__(self, name: str) -> Any:
        if name == "speculative_algorithm":
            return self._algorithm
        return getattr(self._cfg, name)


def check_pipeline_parallel_compat(original: Callable[[Any], None], cfg: Any) -> None:
    from sglang_tpu.experimental import experimental_spec_enabled

    algorithm = cfg.speculative_algorithm
    # The rest of TPU's PP checks run in TpuSRTPlatform.apply_server_args_defaults.
    if algorithm is not None and algorithm.upper() == "EAGLE3":
        cfg = _AsAlgorithm(cfg, "EAGLE")
    elif (
        algorithm is not None
        and algorithm.upper() == "DFLASH"
        and experimental_spec_enabled()
    ):
        cfg = _AsAlgorithm(cfg, "DSPARK")
    original(cfg)
