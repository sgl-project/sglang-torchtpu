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
