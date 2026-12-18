# SPDX-License-Identifier: Apache-2.0
"""CPU tests: under SGLANG_TPU_DSV41_TWOSHOT_RANK_INPUT the DFlash draft KV
appender passes the attention rank tensors as explicit direct-compile inputs and
binds them while tracing (its projection can reach the two-shot rank-input op);
with the env off it compiles exactly as before."""

import pytest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import sys
from types import SimpleNamespace

import torch

from sglang.srt.layers import dp_attention
from sglang_tpu.compilation import spec_decode_compile_policy_dflash as dflash_policy
from sglang_tpu.envs import envs as tpu_envs


def _policy():
    p = object.__new__(dflash_policy.DFlashSpecDecoderTpuCompilePolicy)
    p.tracer = "direct"
    p.model_runner = SimpleNamespace(
        device="cpu", model=object(), token_to_kv_pool=object()
    )
    p.get_model_extra_tensor_attrs = lambda: ()
    return p


def _fake_direct_compile(record):
    def direct_compile(fn, *, specialization_key, **options):
        record.append((fn, specialization_key, options))

        def compiled(**kwargs):
            specialization_key(**kwargs)  # the key must accept the call's kwargs
            return fn(**kwargs)

        return compiled

    return direct_compile


def test_env_off_compiles_the_appender_unchanged(monkeypatch):
    record = []
    # The real module imports torch_tpu; the policy imports direct_compile lazily.
    monkeypatch.setitem(
        sys.modules,
        "sglang_tpu.compilation.direct_compile",
        SimpleNamespace(direct_compile=_fake_direct_compile(record)),
    )

    def appender(**kwargs):
        assert "attention_rank_tensors" not in kwargs
        return "written"

    with tpu_envs.SGLANG_TPU_DSV41_TWOSHOT_RANK_INPUT.override(False):
        compiled = _policy()._compile_kv_appender(appender)
    ((fn, key, _),) = record
    assert key is dflash_policy._kv_appender_specialization_key
    assert fn(x=1) == "written"  # the appender itself (no rank-input wrapper)


def test_env_on_binds_the_lifted_rank_tensors(monkeypatch):
    record = []
    # The real module imports torch_tpu; the policy imports direct_compile lazily.
    monkeypatch.setitem(
        sys.modules,
        "sglang_tpu.compilation.direct_compile",
        SimpleNamespace(direct_compile=_fake_direct_compile(record)),
    )
    cpu = torch.device("cpu")
    monkeypatch.setattr(
        dp_attention,
        "_RANK_TENSORS",
        {("attn_tp", cpu): torch.tensor(3), ("attn_dp", cpu): torch.tensor(0)},
    )
    seen = []

    def appender(*, target_hidden, cache_loc, positions, cache_loc_2d, commit_lens):
        seen.append(int(dp_attention._rank_tensor("attn_tp", cpu)))
        return "written"

    with tpu_envs.SGLANG_TPU_DSV41_TWOSHOT_RANK_INPUT.override(True):
        compiled = _policy()._compile_kv_appender(appender)
    t = torch.zeros(2, 4)
    out = compiled(
        target_hidden=t,
        cache_loc=torch.zeros(2, dtype=torch.int64),
        positions=torch.zeros(2, dtype=torch.int64),
        cache_loc_2d=None,
        commit_lens=None,
    )
    assert out == "written"
    # The rank the appender read came through the passed (bound) inputs: the
    # direct tracer gets them as program inputs, not as captured constants.
    ((_, key, _),) = record
    assert key is not dflash_policy._kv_appender_specialization_key
    assert seen == [3]
    # A placeholder bound by the tracer is what the appender reads.
    from sglang_tpu.compilation.attention_rank_inputs import (
        use_attention_rank_tensors,
    )

    with use_attention_rank_tensors((torch.tensor(7), torch.tensor(0))):
        record[0][0](
            attention_rank_tensors=(torch.tensor(7), torch.tensor(0)),
            target_hidden=t,
            cache_loc=torch.zeros(2, dtype=torch.int64),
            positions=torch.zeros(2, dtype=torch.int64),
            cache_loc_2d=None,
            commit_lens=None,
        )
    assert seen[-1] == 7


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
