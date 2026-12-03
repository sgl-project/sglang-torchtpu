"""SGLANG_TPU_MAMBAISH_CONFIG_CACHE: hybrid_arch.mambaish_config is probed once per model
config (prepare_mlp_sync_batch calls it every forward) and returns what the probe returns."""

import logging

from transformers import LlamaConfig

from sglang.srt.configs import hybrid_arch
from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.hooks import config_probe_cache

register_tpu_ci(est_time=5, suite="stage-a-test-tpu-unit", chips=1)


class _ModelConfig:
    """The fields the probe reads; weak-referenceable, as ModelConfig is."""

    def __init__(self, hf_config=None):
        self.hf_config = hf_config or LlamaConfig()
        self.linear_attn_registry_result = None


def _model_config(hf_config=None):
    return _ModelConfig(hf_config)


def test_probe_runs_once_per_model_config_and_returns_its_value():
    calls = []
    spec = object()

    def probe(model_config):
        calls.append(model_config)
        return spec

    first, second = _model_config(), _model_config()
    for _ in range(3):
        assert config_probe_cache.cached_mambaish_config(probe, first) is spec
    assert calls == [first]
    assert config_probe_cache.cached_mambaish_config(probe, second) is spec
    assert calls == [first, second]  # per model config, not global


def test_engagement_line_counts_hits_and_misses(monkeypatch, caplog):
    """The cache must show it is engaged: the first call logs,
    then every _LOG_EVERY calls, with exact hit/miss counts."""
    monkeypatch.setattr(config_probe_cache, "_COUNTS", [0, 0])
    monkeypatch.setattr(config_probe_cache, "_LOG_EVERY", 4)
    model_config = _model_config()
    with caplog.at_level(logging.INFO, logger=config_probe_cache.__name__):
        for _ in range(8):
            config_probe_cache.cached_mambaish_config(lambda mc: None, model_config)
    lines = [r.getMessage() for r in caplog.records]
    assert lines == [
        "[TPU] site=mambaish_config_cache hits=0 misses=1 used=True",
        "[TPU] site=mambaish_config_cache hits=3 misses=1 used=True",
        "[TPU] site=mambaish_config_cache hits=7 misses=1 used=True",
    ]


def test_replaced_hf_config_is_probed_again():
    calls = []
    model_config = _model_config()
    probe = lambda mc: calls.append(mc.hf_config) or len(calls)
    assert config_probe_cache.cached_mambaish_config(probe, model_config) == 1
    model_config.hf_config = LlamaConfig(num_hidden_layers=3)
    assert config_probe_cache.cached_mambaish_config(probe, model_config) == 2
    assert config_probe_cache.cached_mambaish_config(probe, model_config) == 2


def test_real_probe_through_the_hook_matches_and_registration_is_gated():
    model_config = _model_config()
    want = hybrid_arch.mambaish_config(model_config)
    got = config_probe_cache.cached_mambaish_config(
        hybrid_arch.mambaish_config, model_config
    )
    assert got is want  # None for a dense config
    with tpu_envs.SGLANG_TPU_MAMBAISH_CONFIG_CACHE.override(False):
        assert config_probe_cache.hook_specs() == []
    with tpu_envs.SGLANG_TPU_MAMBAISH_CONFIG_CACHE.override(True):
        ((target, hook, _),) = config_probe_cache.hook_specs()
    assert target == "sglang.srt.configs.hybrid_arch.mambaish_config"
    assert hook is config_probe_cache.cached_mambaish_config


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
