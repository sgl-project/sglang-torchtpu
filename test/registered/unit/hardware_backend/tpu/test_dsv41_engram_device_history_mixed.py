"""SGLANG_TPU_DSV41_ENGRAM_DEVICE_HISTORY_MIXED: the device Engram history serves the
fused MIXED prefill + verify forward. Its hash ids equal hash_on_host of the
requests' own windows bit for bit: prompt rows (first chunk, a later chunk, a
prefix hit on a reused slot) and verify rows (against the history before the
forward), -1 for padded verify requests and tail padding. Only the prompt
requests' tails commit at the forward; the verify rows commit their accepted
tokens later through the deferred verify commit. Without the flag the fused
mixed forward stays refused. Runs the device ops on JAX's CPU backend."""

import importlib.util
import os
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.models.deepseek_v41 import engram_host

register_tpu_ci(est_time=30, suite="stage-a-test-tpu-unit", chips=1)

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "_engram_dh_base", os.path.join(_HERE, "test_dsv41_engram_device_history.py")
)
base = importlib.util.module_from_spec(_spec)
sys.modules["_engram_dh_base"] = base
_spec.loader.exec_module(base)

R = 4


@pytest.fixture(autouse=True)
def _clear_device_histories():
    yield
    engram_host._DEVICE_HISTORIES.clear()


def _mixed(run, prompts, verify, blocks, *, pad_bv, pad_t, dead_slots=()):
    """One fused MIXED forward: ``prompts`` [(req, start, length)] then the verify
    requests' R-row blocks at fixed stride (pad_bv requests), then padding."""
    ids, positions = [], []
    for req, s, n in prompts:
        ids += req.full_untruncated_fill_ids[s : s + n]
        positions += range(s, s + n)
    prompt_rows = len(ids)
    # As build_mixed_layout: the forward holds the live verify requests' rows only
    # (then token-bucket padding); verify_tokens is the padded [pad_bv * R] block,
    # None on a prompt-only rank.
    vtokens, live_rows, out_loc = [], [], list(range(1, prompt_rows + 1))
    for k, (req, draft) in enumerate(zip(verify, blocks, strict=True)):
        vtokens += list(draft)
        positions += range(len(req), len(req) + R)
        if k in dead_slots:
            # A masked slot (finished in-chain): out_cache_loc 0, hashes -1.
            out_loc += [0] * R
        else:
            live_rows += range(prompt_rows + k * R, prompt_rows + (k + 1) * R)
            out_loc += range(1000 + k * R, 1000 + (k + 1) * R)
    ids += vtokens
    assert len(ids) <= pad_t
    vtokens += [0] * R * (pad_bv - len(verify))
    rows = SimpleNamespace(
        prompt_reqs=[p[0] for p in prompts],
        prompt_starts=[p[1] for p in prompts],
        prompt_lengths=[p[2] for p in prompts],
        prompt_slots=[p[0].kv.req_pool_idx for p in prompts],
        prompt_rows=prompt_rows,
        verify_tokens=torch.tensor(vtokens) if verify else None,
        verify_slots=torch.tensor([r.kv.req_pool_idx for r in verify]),
        num_verify_rows=R,
    )
    fb = SimpleNamespace(
        forward_mode=base._mode("mixed"),
        input_ids=base._pad(ids, pad_t),
        positions=base._pad(positions, pad_t),
        out_cache_loc=base._pad(out_loc, pad_t),
        req_pool_indices=base._pad([], 1),
        mixed_host_rows=rows,
    )
    before = run.owner.history.clone()
    # stage() routes on mixed_host_rows; the flag gates the startup check
    # (test_fused_mixed_needs_the_flag) and the warmup.
    staged = run.owner.stage(fb.input_ids, fb)
    # Prompt rows: hash_on_host of the prompts' own windows.
    want_prompt = base._want(
        [p[0] for p in prompts], [p[1] for p in prompts], [p[2] for p in prompts]
    )
    # Verify rows: the drafted twins' windows (history before the forward).
    keep = [k for k in range(len(verify)) if k not in dead_slots]
    twins = [
        base._Req(verify[k].full_untruncated_fill_ids + list(blocks[k]), None)
        for k in keep
    ]
    want_verify = base._want(twins, [len(verify[k]) for k in keep], [R] * len(keep))
    for layer in (0, 1):
        got = staged[layer].view(pad_t, base.NUM_COLS).to(torch.int64)
        assert torch.equal(got[:prompt_rows], want_prompt[:, layer])
        assert torch.equal(got[live_rows], want_verify[:, layer])
        dead = [t for t in range(prompt_rows, pad_t) if t not in live_rows]
        assert (got[dead] == -1).all()
    # Only the prompt slots changed; verify slots wait for their commit.
    after = run.owner.history
    for req in verify:
        slot = req.kv.req_pool_idx
        assert torch.equal(after[slot], before[slot])
    for req, s, n in prompts:
        run.live[req.kv.req_pool_idx] = (req, s + n)
    run.check_history()


def test_mixed_forward_matches_the_host_hash_and_commits_only_prompts():
    run = base._Run()
    a = base._Req([1, 2, base.IMAGE, 4, 5, 6, 0, 2, 4], slot=0)
    b = base._Req([3, base.MM, 5, 1, 2, 6], slot=3)
    run.extend([a, b], [0, 0], [9, 6], pad_t=16, pad_b=4)
    run.decode([a, b], [6, 5], pad_b=4)
    run.check_history()

    c = base._Req([5, 4, 3, 2, 1, 0, 6, 2, 1], slot=5)
    blocks = [[1, 4, 6, 2], [base.MM, 0, 5, 3]]
    # First prompt chunk (sequence start) with two verify requests, one padded.
    _mixed(run, [(c, 0, 4)], [a, b], blocks, pad_bv=3, pad_t=24)
    run.commit([a, b], blocks, [3, 1], pad_b=4)
    run.check_history()

    # Next chunk of c plus a prefix hit on a new slot; the bucket is tight:
    # prompt rows + one live verify request fill it, the padded verify request
    # (pad_bv 2) has no rows.
    d = base._Req([2, 2, 6, base.IMAGE, 1, 3, 0, 5], slot=6)
    blocks = [[2, 5, 1, 0]]
    _mixed(run, [(c, 4, 3), (d, 4, 3)], [a], blocks, pad_bv=2, pad_t=10)
    run.commit([a], blocks, [4], pad_b=2)
    run.check_history()

    # A one-token first chunk (sequence start: zeros before position 0 in its
    # tail) and a verify slot masked in-chain (out_cache_loc 0).
    e = base._Req([4, 6, 1, 2], slot=7)
    blocks = [[3, 2, 1, 0], [5, 5, 5, 5]]
    _mixed(run, [(e, 0, 1)], [a, b], blocks, pad_bv=2, pad_t=16, dead_slots=(1,))
    # An all-idle rank's dummy verify request: slot 0 (a's live slot) with
    # out_cache_loc 0 hashes -1 and leaves a's history row alone.
    _mixed(run, [], [a], [[9, 9, 9, 9]], pad_bv=1, pad_t=8, dead_slots=(0,))
    # A verify-only rank in a mixed step (no prompt rows) and a prompt-only rank.
    blocks = [[1, 1, 2, 3], [4, 5, 6, 0]]
    _mixed(run, [], [a, b], blocks, pad_bv=2, pad_t=8)
    _mixed(run, [(c, 7, 2)], [], [], pad_bv=1, pad_t=8)
    run.check_history()

    # A prefix hit on a reused slot: f takes b's slot 3 (b retired), whose history
    # row still holds b's tail.
    del run.live[3]
    f = base._Req([6, 1, 1, 5, 2, 0, 3], slot=3)
    blocks = [[0, 1, 2, 3]]
    _mixed(run, [(f, 3, 4)], [a], blocks, pad_bv=1, pad_t=8)
    run.commit([a], blocks, [2], pad_b=1)
    run.check_history()


def test_warm_mixed_leaves_the_history_and_the_warmup_is_gated():
    from unittest import mock

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.experimental.speculative.block_spec_worker import (
        TpuBlockSpecWorker,
    )

    run = base._Run()
    a = base._Req([1, 2, 3, 4, 5], slot=2)
    run.extend([a], [0], [5], pad_t=8, pad_b=2)
    before = run.owner.history.clone()
    # Includes pbs * R > T (no decoder-replay floor) and the prompt-only signature.
    run.owner.warm_mixed([(16, 8, 2), (32, 8, 4), (8, 4, 4)], R)
    assert torch.equal(run.owner.history, before)

    # The fused MIXED precompile (mixed_verify set, no host rows) runs the
    # "mixed" op on all-padding rows once warm_mixed has run.
    fb = SimpleNamespace(
        forward_mode=base._mode("mixed"),
        input_ids=torch.zeros(16, dtype=torch.int64),
        positions=torch.zeros(16, dtype=torch.int64),
        out_cache_loc=torch.zeros(16, dtype=torch.int64),
        req_pool_indices=torch.zeros(2, dtype=torch.int64),
        extend_start_loc=torch.zeros(2, dtype=torch.int64),
        extend_seq_lens=torch.zeros(2, dtype=torch.int64),
        engram_history=None,
        mixed_verify=object(),
    )
    with mock.patch.dict(run.owner._ops, {"extend": None}):
        staged = run.owner.stage(fb.input_ids, fb)
    assert all((w == -1).all() for w in staged)
    assert torch.equal(run.owner.history, before)

    worker = SimpleNamespace(
        target_worker=SimpleNamespace(
            model_runner=SimpleNamespace(
                ngram_embedding_manager=SimpleNamespace(engram_hasher=run.hasher)
            )
        ),
        num_verify_rows=R,
    )
    cases = [(16, 8, 2)]
    with mock.patch.object(run.owner, "warm_mixed") as warm:
        with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_DEVICE_HISTORY_MIXED.override(False):
            TpuBlockSpecWorker._warmup_engram_device_history_mixed(worker, cases)
            warm.assert_not_called()
        with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_DEVICE_HISTORY_MIXED.override(True):
            TpuBlockSpecWorker._warmup_engram_device_history_mixed(worker, cases)
            warm.assert_called_once_with(cases, R)


def test_fused_mixed_needs_the_flag():
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.engram_hbm import check_device_history

    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_DEVICE_HISTORY_MIXED.override(False):
        with pytest.raises(ValueError, match="DEVICE_HISTORY_MIXED"):
            check_device_history(max_tokens=64, largest_bucket=64, fused_mixed=True)
        check_device_history(max_tokens=64, largest_bucket=64, fused_mixed=False)
    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_DEVICE_HISTORY_MIXED.override(True):
        check_device_history(max_tokens=64, largest_bucket=64, fused_mixed=True)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
