# SPDX-License-Identifier: Apache-2.0
"""Cache the hybrid-architecture probe per model config (SGLANG_TPU_MAMBAISH_CONFIG_CACHE).

Why: ForwardBatch.prepare_mlp_sync_batch calls hybrid_arch.mambaish_config on every
     forward. The probe walks the mamba2 / GDN / KDA / lightning / linear-attention
     configs through get_hf_text_config and HF PretrainedConfig.__getattribute__: on a
     DSV4.1 c4 spec step about 0.3-0.4 ms of the live rank's host time (xprof python
     tracer), for a value fixed once the model config is built.
How: AROUND hybrid_arch.mambaish_config (the registry rebinds every module's import):
     the result per (model_config, hf_config) identity, computed on the first call.
     Registered only with the env set; off, the probe is untouched.
Upstream seam issue: not filed.
Remove when: the model config carries its hybrid spec as a computed field.
"""

from __future__ import annotations

import logging
import weakref

from sglang.srt.plugins.hook_registry import HookType
from sglang_tpu.envs import envs as tpu_envs

logger = logging.getLogger(__name__)

# id(model_config) -> (weakref to it, its hf_config, probe result)
_CACHE: dict[int, tuple] = {}
# [hits, misses]; the engagement line is logged on the first call and every
# _LOG_EVERY calls after (one call per forward; arbitrary period).
_COUNTS = [0, 0]
_LOG_EVERY = 4096


def _count(hit: bool) -> None:
    _COUNTS[0 if hit else 1] += 1
    calls = _COUNTS[0] + _COUNTS[1]
    if calls == 1 or calls % _LOG_EVERY == 0:
        logger.info(
            "[TPU] site=mambaish_config_cache hits=%d misses=%d used=True", *_COUNTS
        )


def cached_mambaish_config(original, model_config):
    """AROUND hybrid_arch.mambaish_config: one probe per model config, recomputed if
    its hf_config object is replaced."""
    hit = _CACHE.get(id(model_config))
    if (
        hit is not None
        and hit[0]() is model_config
        and hit[1] is model_config.hf_config
    ):
        _count(hit=True)
        return hit[2]
    _count(hit=False)
    result = original(model_config)
    try:
        ref = weakref.ref(model_config)
    except TypeError:  # not weak-referenceable: probe every call
        return result
    _CACHE[id(model_config)] = (ref, model_config.hf_config, result)
    return result


def hook_specs():
    if not tpu_envs.SGLANG_TPU_MAMBAISH_CONFIG_CACHE.get():
        return []
    return [
        (
            "sglang.srt.configs.hybrid_arch.mambaish_config",
            cached_mambaish_config,
            HookType.AROUND,
        ),
    ]
