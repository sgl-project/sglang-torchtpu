"""SGLANG_TPU_DSV41_EAGER_INT32_INPUTS: the spec decode cycle's device integer
tensors are int32 (XLA on TPU splits every s64 program input into two 32-bit
halves and recombines every s64 output, a custom call each).

- helpers: to_int32_checked / check_int32_limits range asserts, the int32 window
  uploads (packed column included), flag off byte-identical;
- the c4 end-to-end harness (test_dsv41_relay_pad_c4: RELAY_PAD + STEP_START_ROWS
  with the c4 set) with the flag on vs off: tokens, accept lengths, Engram
  history, draft KV writes, verify and draft inputs identical at every step; no
  step launches more; every compiled op the int32 arm serves was warmed; and
  the int32 arm's decode-step compiled ops take no int64 tensor except the
  scheduler's pool rows and the extend relay (the X64 boundary census on CPU);
- unit ops: pad_state_rows, _finalize and the relay scatter / gather give the
  int64 arm's values in int32; the packed result is byte-identical;
- the worker guard refuses the flag on any worker but the block spec worker.
"""

from __future__ import annotations

import collections
import functools

import pytest
import torch

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.experimental.speculative import (  # noqa: E402
    packed_result,
    relay_pad,
    spec_ops,
    spec_utils,
)

register_tpu_ci(est_time=120, suite="stage-a-test-tpu-unit", chips=1)

FLAG = "SGLANG_TPU_DSV41_EAGER_INT32_INPUTS"


def _flag(on: bool):
    return getattr(tpu_envs, FLAG).override(on)


# --- helpers --------------------------------------------------------------------------


def test_to_int32_checked_round_trips_and_raises_out_of_range():
    ok = torch.tensor([0, 7, (1 << 31) - 1, -(1 << 31)], dtype=torch.int64)
    out = spec_utils.to_int32_checked(ok)
    assert out.dtype == torch.int32 and torch.equal(out.to(torch.int64), ok)
    for bad in ((1 << 31), -(1 << 31) - 1):
        with pytest.raises(ValueError, match="int32 upload out of range"):
            spec_utils.to_int32_checked(torch.tensor([1, bad], dtype=torch.int64))
    empty = torch.zeros((0, 3), dtype=torch.int64)
    assert spec_utils.to_int32_checked(empty).dtype == torch.int32


def test_check_int32_limits():
    spec_utils.check_int32_limits(kv_pool_tokens=(1 << 31) - 1, vocab_size=129280)
    with pytest.raises(ValueError, match="kv_pool_tokens"):
        spec_utils.check_int32_limits(kv_pool_tokens=1 << 31)


def test_spec_int_dtype_follows_the_flag():
    with _flag(False):
        assert spec_utils.spec_int_dtype() == torch.int64
        assert not spec_utils.eager_int32()
    with _flag(True):
        assert spec_utils.spec_int_dtype() == torch.int32
        assert spec_utils.eager_int32()


def test_packed_window_upload_int32_checks_the_committed_column():
    rows = torch.tensor([[5, 6, 7], [8, 9, 10]], dtype=torch.int64)
    base = torch.tensor([100, 200], dtype=torch.int64)
    want = spec_utils.padded_h2d_with_column(rows, base, 4, "cpu")
    assert want.dtype == torch.int64
    got = spec_utils.padded_h2d_with_column(rows, base, 4, "cpu", dtype=torch.int32)
    assert got.dtype == torch.int32 and torch.equal(got.to(torch.int64), want)
    with pytest.raises(ValueError, match="out of range"):
        spec_utils.padded_h2d_with_column(
            rows, torch.tensor([1, 1 << 31]), 4, "cpu", dtype=torch.int32
        )
    one = spec_utils.padded_h2d(rows, 4, "cpu", torch.int32)
    assert one.dtype == torch.int32
    assert torch.equal(one.to(torch.int64), spec_utils.padded_h2d(rows, 4, "cpu"))


# --- unit ops: the int32 arm's values are the int64 arm's -------------------------------


def _accept_inputs(dtype):
    gen = torch.Generator().manual_seed(3)
    bs, n = 4, 5
    drafts = torch.randint(0, 129280, (bs, n), generator=gen).to(dtype)
    num_correct = torch.tensor([0, 2, 5, 1]).to(dtype)
    bonus = torch.randint(0, 129280, (bs,), generator=gen).to(dtype)
    seq_lens = torch.tensor([7, 1000, 1 << 20, 0]).to(dtype)
    live = torch.tensor([True, True, True, False])
    return drafts, num_correct, bonus, seq_lens, live


def test_finalize_outputs_equal_in_int32():
    with _flag(False):
        ref = spec_ops._finalize(*_accept_inputs(torch.int64))
    with _flag(True):
        got = spec_ops._finalize(*_accept_inputs(torch.int32))
    for name, want in ref._asdict().items():
        have = getattr(got, name)
        if want.dtype == torch.bool:
            assert torch.equal(have, want), name
            continue
        assert have.dtype in (torch.int32,), (name, have.dtype)
        assert torch.equal(have.to(torch.int64), want.to(torch.int64)), name


def test_pad_state_rows_gives_int32_rows():
    bonus = torch.tensor([3, 4], dtype=torch.int64)
    seq = torch.tensor([10, 20], dtype=torch.int32)
    with _flag(False):
        b0, s0, _ = spec_ops.pad_state_rows.__wrapped__(bonus, seq, None, 4)
    with _flag(True):
        b1, s1, _ = spec_ops.pad_state_rows.__wrapped__(bonus, seq, None, 4)
    assert (b0.dtype, s0.dtype) == (torch.int64, torch.int64)
    assert (b1.dtype, s1.dtype) == (torch.int32, torch.int32)
    assert torch.equal(b1.to(torch.int64), b0) and torch.equal(s1.to(torch.int64), s0)


def test_relay_scatter_gather_int32_match_int64():
    def run(dtype):
        seq_buf = torch.zeros((12,), dtype=dtype)
        tok_buf = torch.zeros((12,), dtype=dtype)
        index = torch.tensor([3, 9, 10, 11], dtype=dtype)
        seq_lens = torch.tensor([50, 60, 0, 0], dtype=dtype)
        bonus = torch.tensor([7, 8, 0, 0], dtype=dtype)
        seq_buf, tok_buf = relay_pad._scatter(seq_buf, tok_buf, index, seq_lens, bonus)
        rpi = torch.tensor([3, 9, 0, 0], dtype=torch.int64)
        read = torch.tensor([3, 9, 11, 11], dtype=dtype)
        return relay_pad.gather_bucket_rows.__wrapped__(seq_buf, tok_buf, read, rpi)

    ref, got = run(torch.int64), run(torch.int32)
    for want, have in zip(ref, got):
        assert torch.equal(have.to(want.dtype), want)
    assert got[0].dtype == got[1].dtype == torch.int32


def test_packed_result_is_byte_identical_for_int32_tokens():
    tokens = torch.tensor([[1, 2, -1], [129279, 5, 6]], dtype=torch.int64)
    lens = torch.tensor([2, 3], dtype=torch.int32)
    tail = torch.tensor([1.0])
    ref = packed_result.pack_result_device(tokens, lens, tail)
    got = packed_result.pack_result_device(tokens.to(torch.int32), lens, tail)
    assert got.dtype == ref.dtype == torch.int64 and torch.equal(got, ref)


# --- the c4 end-to-end harness, flag on vs off ------------------------------------------


@functools.cache
def _c4_runs():
    from test_dsv41_relay_pad_c4 import C4_SET, _run

    off = dict(C4_SET, **{FLAG: False})
    on = dict(C4_SET, **{FLAG: True})
    return _run(True, flags=off, step_start_rows=True), _run(
        True, flags=on, step_start_rows=True
    )


def test_c4_outputs_identical():
    """Tokens, accept lengths, Engram history, KV writes, verify inputs, draft
    block inputs and draft ring rows: identical at every step."""
    (off_world, _, off_snaps), (on_world, _, on_snaps) = _c4_runs()
    kinds = collections.Counter(e[0] for e in off_world.log)
    assert kinds["decode_out"] > 80 and kinds["verify_in"] > 100, kinds
    assert off_world.log == on_world.log
    for step, ((h_off, kv_off), (h_on, kv_on)) in enumerate(zip(off_snaps, on_snaps)):
        assert torch.equal(h_off, h_on), step
        assert torch.equal(kv_off, kv_on), step


def test_c4_launches_never_rise():
    from test_dsv41_relay_pad_c4 import _rises

    rises = _rises(_c4_runs())
    assert not rises, rises


def _undtyped(key):
    """A specialization key with every tensor dtype dropped (shapes, devices and
    non-tensor args kept): the two arms' keys then compare."""
    if isinstance(key, tuple):
        if len(key) == 3 and isinstance(key[1], torch.dtype):
            return (key[0], key[2])
        return tuple(_undtyped(k) for k in key)
    return key


def _served_unwarmed(census):
    """(op, dtype-free key) of every non-stub compiled op specialization served
    but not warmed (the stubs stand in for forwards the test warms itself)."""
    out = set()
    for step, phase, kind, name, key, site in census.events:
        if kind != "compiled" or phase == "warmup" or step is None:
            continue
        if not name.startswith("stub_") and key not in census.warm.get(name, set()):
            out.add((name, _undtyped(key)))
    return out


def test_c4_no_served_specialization_warmup_missed():
    """Every specialization the int32 arm serves unwarmed is one the int64 arm
    also serves unwarmed at the same shapes (ops this harness does not warm, like
    the generic spec-op grid): a dtype-only miss would compile while serving."""
    (_, off, _), (_, on, _) = _c4_runs()
    extra = _served_unwarmed(on) - _served_unwarmed(off)
    assert not extra, extra


def _int64_inputs(key):
    flat = []

    def walk(k):
        if isinstance(k, tuple):
            if len(k) == 3 and isinstance(k[1], torch.dtype):
                flat.append(k)
            else:
                for x in k:
                    walk(x)

    walk(key)
    return [k for k in flat if k[1] == torch.int64]


# The int64 inputs the flag keeps: the scheduler's pool rows (req_pool_indices,
# [pbs]); the stubs' own KV store.
_ALLOWED_INT64 = {
    "decode_relay_step": 1,  # req_pool_indices
    "gather_bucket_rows": 1,  # req_pool_indices
    "select_step_rows_packed": 1,  # req_pool_indices (ring rows)
    "stub_draft_forward": 1,  # req_pool_indices
    "stub_verify_forward": 1,  # req_pool_indices
    "stub_draft_kv_packed": 1,  # the test's own int64 KV store
}


def test_c4_decode_ops_take_no_int64_but_pool_rows():
    """The X64 boundary census on CPU: per decode-step compiled op, the int64
    tensor inputs of the int32 arm (the flag off arm has many)."""
    (_, off, _), (_, on, _) = _c4_runs()

    def census(c):
        out = collections.Counter()
        for step, phase, kind, name, key, site in c.events:
            if kind != "compiled" or step is None or "extend" in step[1]:
                continue
            if "readmit" in step[1]:
                continue
            out[name] = max(out[name], len(_int64_inputs(key)))
        return out

    off_c, on_c = census(off), census(on)
    assert sum(off_c.values()) > sum(on_c.values())
    over = {name: n for name, n in on_c.items() if n > _ALLOWED_INT64.get(name, 0)}
    assert not over, (over, dict(off_c))


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
