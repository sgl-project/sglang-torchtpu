"""SGLANG_TPU_DSV41_LAUNCH_PREP_CUT: the cut's bookkeeping (flag read once, off is
inert, only deferred prep outputs launch). test_dsv41_launch_prep_replay.py shows
the warmup and serving programs at the cut are equal."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu import fused_eager
from sglang_tpu.compilation import decoder_compile_policy as dcp
from sglang_tpu.models.deepseek_v41 import compile_policy

register_tpu_ci(est_time=5, suite="stage-a-test-tpu-unit", chips=1)


def _policy(calls, *, cut):
    policy = object.__new__(compile_policy.DeepseekV4DecoderTpuCompilePolicy)
    policy._launch_prep_cut = cut
    policy._pick_decoder_rows_bucket = lambda fb: calls.append("rows_bucket")

    def embed(fb):
        calls.append("embed")
        fb.input_embeds = torch.zeros(fb.input_ids.shape[0], 4)

    policy._embed_outside_graph = embed
    return policy


def _batch():
    return SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        input_ids=torch.zeros(6, dtype=torch.int64),
        positions=torch.zeros(6, dtype=torch.int64),
        out_cache_loc=torch.zeros(6, dtype=torch.int64),
        seq_lens=torch.zeros(1, dtype=torch.int64),
        orig_seq_lens=torch.zeros(1, dtype=torch.int32),
        req_pool_indices=torch.zeros(1, dtype=torch.int64),
        global_num_tokens_gpu=torch.zeros(8, dtype=torch.int64),
        global_num_token_non_padded=torch.tensor(6),
        num_token_non_padded=torch.tensor(6),
        mrope_positions=None,
        input_embeds=None,
        seq_lens_cpu=torch.zeros(1, dtype=torch.int64),
        spec_info=SimpleNamespace(
            draft_token=torch.zeros(6, dtype=torch.int64),
            hidden_states=torch.zeros(6, 2),
        ),
    )


@pytest.mark.parametrize("on", [False, True])
def test_prepare_ends_with_one_cut_of_the_prep_outputs(on):
    calls, submitted = [], []
    policy = _policy(calls, cut=on)
    fb = _batch()

    def record(tensors):
        calls.append("submit")
        submitted.append(list(tensors))

    with (
        patch.object(
            dcp.DecoderTpuCompilePolicy,
            "prepare_forward_batch",
            lambda self, b: calls.append("pad"),
        ),
        patch.object(compile_policy, "submit_pending", record),
    ):
        policy.prepare_forward_batch(fb)
    if not on:
        assert calls == ["pad", "rows_bucket", "embed"]
        return
    assert calls == ["pad", "rows_bucket", "embed", "submit"]
    ids = {id(t) for t in submitted[0] if t is not None}
    for name in (
        "input_ids",
        "positions",
        "out_cache_loc",
        "input_embeds",
        "seq_lens",
        "req_pool_indices",
        "global_num_tokens_gpu",
        "num_token_non_padded",
    ):
        assert id(getattr(fb, name)) in ids, name
    # The token padding pads the verify hidden states; direct compile ignores
    # orig_seq_lens, so launching its padding would only add work.
    assert id(fb.spec_info.hidden_states) in ids
    assert id(fb.orig_seq_lens) not in ids


@pytest.mark.parametrize("on", [False, True])
def test_precompile_launches_its_source_fields_only(on):
    """The derived fields (the local count from the global one, MROPE positions)
    stay out: serving derives them right before the prep, so they join its program."""
    submitted = []
    policy = object.__new__(compile_policy.DeepseekV4DecoderTpuCompilePolicy)
    policy._launch_prep_cut = on
    fb = _batch()
    with patch.object(
        compile_policy, "submit_pending", lambda t: submitted.append(list(t))
    ):
        policy._materialize_warmup_inputs(fb)
    if not on:
        assert submitted == []
        return
    ids = {id(t) for t in submitted[0]}
    assert id(fb.num_token_non_padded) not in ids
    for name, value in vars(fb).items():
        if isinstance(value, torch.Tensor) and name != "num_token_non_padded":
            assert id(value) in ids, name
    assert id(fb.spec_info.draft_token) in ids
    # Without a global count, the local one is what serving hands in (a buffer).
    fb.global_num_token_non_padded = None
    submitted.clear()
    with patch.object(
        compile_policy, "submit_pending", lambda t: submitted.append(list(t))
    ):
        policy._materialize_warmup_inputs(fb)
    assert any(t is fb.num_token_non_padded for t in submitted[0])


def test_replay_is_inert_with_the_flag_off():
    policy = object.__new__(compile_policy.DeepseekV4DecoderTpuCompilePolicy)
    fb = _batch()
    local = fb.num_token_non_padded
    policy._replay_warmup_derivations(fb)
    assert fb.num_token_non_padded is local


class _Tpu(torch.Tensor):
    """A CPU tensor that reports the TPU device (fused_eager's filter reads it)."""

    @property
    def device(self):
        return SimpleNamespace(type="tpu")


def test_submit_pending_launches_deferred_tensors_only():
    deferred = torch.zeros(3).as_subclass(_Tpu)
    buffer = torch.zeros(3).as_subclass(_Tpu)
    empty = torch.zeros(0).as_subclass(_Tpu)
    launched = []

    def is_materializing(t):
        return t is buffer

    with (
        patch.object(fused_eager, "_is_materializing", lambda: is_materializing),
        patch.object(fused_eager, "submit", lambda t: launched.append(list(t))),
    ):
        assert fused_eager.submit_pending([deferred, buffer, empty, None, 1])
        assert launched == [[deferred]]
        # Nothing deferred: no call into TorchTPU at all.
        assert not fused_eager.submit_pending([buffer, empty, torch.zeros(2)])
        assert launched == [[deferred]]
    # A host without TorchTPU has no deferred tensors.
    with patch.object(fused_eager, "_is_materializing", lambda: None):
        assert fused_eager.pending([deferred]) == []


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
