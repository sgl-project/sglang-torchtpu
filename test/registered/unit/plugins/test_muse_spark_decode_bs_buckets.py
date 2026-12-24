# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Muse Spark AgentX offload decode batch-size buckets."""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

from benchmark.tpu.recipe.configs.muse_spark import (
    pd_singlehost_pp8_agentx_dflash_offload as recipe,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.compilation import compiled_forward_shim

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _reload_recipe(monkeypatch, *, decode_max_running: int, decode_min_bs: int = 1):
    monkeypatch.setenv("DECODE_MAX_RUNNING", str(decode_max_running))
    monkeypatch.setenv("DECODE_MIN_BS", str(decode_min_bs))
    return importlib.reload(recipe)


@pytest.fixture(autouse=True)
def _restore_recipe_defaults(monkeypatch):
    yield
    monkeypatch.undo()
    importlib.reload(recipe)


@pytest.mark.parametrize("decode_max_running", [12, 14, 15, 16])
def test_agentx_offload_decode_bs_covers_every_integer_up_to_max_running(
    monkeypatch, decode_max_running
):
    """Every integer 1..DECODE_MAX_RUNNING (including odd 9, 11, 13, 15) must
    have its own decode bucket so no live step pads up to a larger bucket."""
    reloaded = _reload_recipe(monkeypatch, decode_max_running=decode_max_running)
    expected = list(range(1, decode_max_running + 1))

    assert reloaded._DECODE_BS == expected
    decode_args = reloaded.DECODE_CONFIG["server_args"]
    assert decode_args["tpu_compile_bs"] == expected
    assert decode_args["max_running_requests"] == decode_max_running
    assert decode_args["torch_compile_max_bs"] == decode_max_running

    # Reconciling batch limits and constructing BatchSizeBucketer must preserve
    # every integer bucket verbatim (zero padding for any live bs in 1..max).
    tcmb, reconciled_bs, mrr = compiled_forward_shim.reconcile_tpu_batch_limits(
        torch_compile_max_bs=decode_args["torch_compile_max_bs"],
        tpu_compile_bs=decode_args["tpu_compile_bs"],
        max_running_requests=decode_args["max_running_requests"],
    )
    assert tcmb == decode_max_running
    assert mrr == decode_max_running
    assert reconciled_bs == expected

    monkeypatch.setattr("sglang_tpu.pp_chunks.uses_dynamic_chunks", lambda: False)
    monkeypatch.setattr(
        compiled_forward_shim,
        "get_exec",
        lambda: SimpleNamespace(graph=SimpleNamespace(tpu_compile_bs=reconciled_bs)),
    )
    _, bs_bucketer = compiled_forward_shim.build_bucketers(
        SimpleNamespace(tpu_compile_tokens=[1024]),
        max_t=1024,
        max_b=decode_max_running,
    )
    assert bs_bucketer.buckets == expected
    assert [bs_bucketer.next_bucket(bs) for bs in expected] == expected


@pytest.mark.parametrize(
    "decode_min_bs, decode_max_running, expected",
    [
        (8, 16, list(range(8, 17))),
        (9, 15, list(range(9, 16))),
        (1, 20, list(range(1, 17)) + [20]),
    ],
)
def test_agentx_offload_decode_bs_respects_min_bs_and_upper_grid(
    monkeypatch, decode_min_bs, decode_max_running, expected
):
    reloaded = _reload_recipe(
        monkeypatch,
        decode_max_running=decode_max_running,
        decode_min_bs=decode_min_bs,
    )
    assert reloaded._DECODE_BS == expected
    assert reloaded.DECODE_CONFIG["server_args"]["tpu_compile_bs"] == expected


@pytest.mark.parametrize(
    (
        "env_overrides",
        "expected_prefill_size",
        "expected_prefill_swa_frac",
        "expected_decode_size",
        "expected_decode_swa_frac",
    ),
    [
        # v12.11 defaults: split Prefill (80 GiB, 0.17) vs Decode (90 GiB, 0.26).
        ({}, 80, 0.17, 90, 0.26),
        # Ratio fallback on Prefill keeps Decode at 90 GiB / 0.26.
        ({"PREFILL_HICACHE_GB": ""}, None, None, 90, 0.26),
        # Legacy HICACHE_SWA_FRACTION overrides both when role-specific vars unset.
        ({"HICACHE_SWA_FRACTION": "0.21"}, 80, 0.21, 90, 0.21),
        # Role-specific vars take precedence over legacy HICACHE_SWA_FRACTION.
        (
            {
                "HICACHE_SWA_FRACTION": "0.21",
                "PREFILL_HICACHE_SWA_FRACTION": "0.18",
                "DECODE_HICACHE_SWA_FRACTION": "0.28",
            },
            80,
            0.18,
            90,
            0.28,
        ),
    ],
)
def test_agentx_offload_v12_11_defaults_and_hicache_validator(
    monkeypatch,
    env_overrides,
    expected_prefill_size,
    expected_prefill_swa_frac,
    expected_decode_size,
    expected_decode_swa_frac,
):
    """Verify v12.11 P0/Decode recipe defaults (split PREFILL/DECODE SWA
    fractions, DYNAMIC_CHUNKS=1/TARGET_MS=220/SKIP_BUCKETS=7168,
    PREFILL_CHUNK_SHARE_MIN_TOKENS=4096, lookahead=1/0.0, Decode prealloc
    caps 16/4/6/2, DECODE_MAX_RUNNING=12, SIGMA_SEQ=2000000) and ServerArgs
    HiCache validation across size, ratio, and legacy override modes."""
    from sglang.srt.arg_groups.hicache_hook import validate_hicache_swa_fraction
    from sglang.srt.server_args import ServerArgs

    for key in (
        "PREFILL_PP_LAYER_PARTITION",
        "SGLANG_PP_LAYER_PARTITION",
        "PREFILL_PRUNE_UNUSED_DRAFT_WEIGHTS",
        "SGLANG_TPU_PREFILL_PRUNE_UNUSED_DRAFT_WEIGHTS",
        "PREFILL_HICACHE_GB",
        "DECODE_HICACHE_GB",
        "HICACHE_SWA_FRACTION",
        "PREFILL_HICACHE_SWA_FRACTION",
        "DECODE_HICACHE_SWA_FRACTION",
        "PREFILL_SCHEDULE_POLICY",
        "PREFILL_CHUNK_SHARE_MIN_TOKENS",
        "HICACHE_LOOKAHEAD_MAX_CHUNKS",
        "HICACHE_LOOKAHEAD_BOOTSTRAP_EVICT_FRACTION",
        "SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_CHUNKS",
        "SGLANG_TPU_HICACHE_LOOKAHEAD_BOOTSTRAP_EVICT_FRACTION",
        "SGLANG_TPU_PP_DYNAMIC_CHUNKS",
        "SGLANG_TPU_PP_CHUNK_TARGET_MS",
        "SGLANG_TPU_PP_CHUNK_SPREAD",
        "SGLANG_TPU_PP_SKIP_BUCKETS",
        "PP_RPA_STREAMS_FUSED",
        "SGLANG_TPU_PP_RPA_STREAMS_FUSED",
        "SGLANG_TPU_RAIDEN_TRANSFER_PARALLELISM",
        "SGLANG_TPU_DRAM_OFFLOAD_TRANSFER_PARALLELISM",
        "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT",
        "SGLANG_DISAGGREGATION_WAITING_TIMEOUT",
        "SGLANG_TIMEOUT_KEEP_ALIVE",
        "DECODE_MAX_RUNNING",
        "SGLANG_TPU_DECODE_MAX_RUNNING_SIGMA_SEQ",
        "SGLANG_TPU_DECODE_MAX_INFLIGHT_PREALLOC",
        "SGLANG_TPU_DECODE_PREALLOC_TIER0_BYPASS_SLOTS",
        "SGLANG_TPU_DECODE_MAX_DRAM_WARM_INFLIGHT_PREALLOC",
        "SGLANG_TPU_DECODE_MAX_COLD_INFLIGHT_PREALLOC",
    ):
        monkeypatch.delenv(key, raising=False)
    for k, v in env_overrides.items():
        monkeypatch.setenv(k, v)

    reloaded = importlib.reload(recipe)
    p_args = reloaded.PREFILL_CONFIG["server_args"]
    p_env = reloaded.PREFILL_CONFIG["runtime_env"]
    d_args = reloaded.DECODE_CONFIG["server_args"]
    d_env = reloaded.DECODE_CONFIG["runtime_env"]

    assert p_args.get("hicache_size") == expected_prefill_size
    assert p_args.get("hicache_swa_fraction") == expected_prefill_swa_frac
    assert p_args["prefill_chunk_share_min_tokens"] == 4096
    assert p_env["SGLANG_PP_LAYER_PARTITION"] == "7,8,8,8,8,8,8,7"
    assert d_env["SGLANG_PP_LAYER_PARTITION"] == "7,8,8,8,8,8,8,7"
    assert p_env["SGLANG_TPU_PREFILL_PRUNE_UNUSED_DRAFT_WEIGHTS"] == "1"
    assert p_env["SGLANG_TPU_PP_DYNAMIC_CHUNKS"] == "1"
    assert p_env["SGLANG_TPU_PP_CHUNK_TARGET_MS"] == "220"
    assert p_env["SGLANG_TPU_PP_CHUNK_SPREAD"] == "1.0"
    assert p_env["SGLANG_TPU_PP_SKIP_BUCKETS"] == "7168"
    assert p_env["SGLANG_TPU_PP_RPA_STREAMS_FUSED"] == "0"
    assert p_env["SGLANG_TPU_HICACHE_LOOKAHEAD_MAX_CHUNKS"] == "1"
    assert p_env["SGLANG_TPU_HICACHE_LOOKAHEAD_BOOTSTRAP_EVICT_FRACTION"] == "0.0"
    assert p_env["SGLANG_TPU_RAIDEN_TRANSFER_PARALLELISM"] == "8"
    assert p_env["SGLANG_TPU_DRAM_OFFLOAD_TRANSFER_PARALLELISM"] == "1"
    for env in (p_env, d_env):
        assert env["SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT"] == "900"
        assert env["SGLANG_DISAGGREGATION_WAITING_TIMEOUT"] == "900"
        assert env["SGLANG_TIMEOUT_KEEP_ALIVE"] == "900"

    assert d_args["max_running_requests"] == 12
    assert d_args["tpu_compile_bs"] == list(range(1, 13))
    assert d_args["hicache_size"] == expected_decode_size
    assert d_args["hicache_swa_fraction"] == expected_decode_swa_frac
    assert d_env["SGLANG_TPU_DECODE_MAX_RUNNING_SIGMA_SEQ"] == "2000000"
    assert d_env["SGLANG_TPU_DECODE_MAX_INFLIGHT_PREALLOC"] == "16"
    assert d_env["SGLANG_TPU_DECODE_PREALLOC_TIER0_BYPASS_SLOTS"] == "4"
    assert d_env["SGLANG_TPU_DECODE_MAX_DRAM_WARM_INFLIGHT_PREALLOC"] == "6"
    assert d_env["SGLANG_TPU_DECODE_MAX_COLD_INFLIGHT_PREALLOC"] == "2"

    for cfg in (reloaded.PREFILL_CONFIG, reloaded.DECODE_CONFIG):
        args = cfg["server_args"]
        sa = ServerArgs(
            model_path=args["model_path"],
            enable_hierarchical_cache=args["enable_hierarchical_cache"],
            hicache_ratio=args.get("hicache_ratio", 2.0),
            hicache_size=args.get("hicache_size", 0),
            hicache_swa_fraction=args.get("hicache_swa_fraction"),
        )
        validate_hicache_swa_fraction(sa)
