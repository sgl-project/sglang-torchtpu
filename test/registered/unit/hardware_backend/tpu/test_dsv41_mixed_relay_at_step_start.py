"""SGLANG_TPU_DSV41_MIXED_RELAY_AT_STEP_START: a MIXED step's verify half takes
the held relay in its step-start op, as a busy decode does.

With RELAY_AT_STEP_START a busy decode's relay (decode_relay_step) is held for
the next busy step's step-start op; a MIXED step used to land it on its own at
the step's entry (forward_batch_generation). With this flag a MIXED rank with a
verify part (mixed_parts: both halves, or verify-only) leaves it held, so its
verify half (_forward_mixed -> _forward_decode) merges it like a busy decode;
an idle-verify MIXED rank still lands it at the entry.

Through the public entries on CPU, with the c4 world of test_dsv41_relay_pad_c4
and the merge world of test_dsv41_c4_merges (RELAY_PAD, RELAY_PAD_MIXED,
STEP_START_ROWS and RELAY_AT_STEP_START on in every arm), over consecutive
MIXED -> decode -> MIXED steps, MIXED -> MIXED, a verify-only MIXED rank, an
idle-verify MIXED rank (its requests retracted at the step) and a MIXED step
whose plan moves the verify bucket:

- exactness: tokens, accept lengths, verify / draft inputs, draft KV, the
  Engram history and both relay buffers (held relay applied) identical after
  every step and after the final landing, flag on vs off vs RELAY_AT_STEP_START
  off; the unwarmed-key fallback and the row-fields form too;
- census: on a MIXED verify step after a busy decode the separate
  decode_relay_step and the plain step-start op become one merged op (and it
  runs before any relay of that step: nothing landed it first); every other
  step is unchanged; no serving specialization warmup did not build;
- counters (site=mixed_relay_at_step_start): merged / fallback / eager / early
  / none per MIXED step; flag off counts nothing.
"""

from __future__ import annotations

import collections
import contextlib
import functools
import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import test_dsv41_c4_merges as M  # noqa: E402
import test_dsv41_relay_pad_c4 as RP  # noqa: E402

from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.experimental.speculative import block_spec_worker as bsw  # noqa: E402

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

FLAG = "SGLANG_TPU_DSV41_MIXED_RELAY_AT_STEP_START"
MERGED = M.MERGED
PLAIN = "select_step_rows_packed"
RELAY = "decode_relay_step"

# MIXED steps on a verify rank right after a busy decode at the same bucket:
# the merge's targets.
MERGE_STEPS = ("mixed_both_merge", "mixed_verify_only_merge")


def _script():
    reqs = {i: RP._Req(i, prompt_len=30 + 5 * i, max_new=600) for i in range(1, 9)}
    every = tuple(reqs.values())
    steps = [
        ("extend", lambda w: w.extend([reqs[1], reqs[2]], peer_max=1)),
        ("decode", lambda w: w.decode(peer_max=1)),
        ("decode", lambda w: w.decode(peer_max=1)),
        # Verify bucket 2 = the decode's: the held relay merges.
        ("mixed_both_merge", lambda w: w.mixed([reqs[3]], 1, peer_verify=1)),
        ("decode_after_mixed", lambda w: w.decode(peer_max=1)),
        ("decode", lambda w: w.decode(peer_max=1)),
        ("mixed_verify_only_merge", lambda w: w.mixed([], 2, peer_verify=1)),
        ("decode_after_mixed", lambda w: w.decode(peer_max=2)),
        ("decode", lambda w: w.decode(peer_max=2)),
        ("mixed_both_merge", lambda w: w.mixed([reqs[4]], 1, peer_verify=2)),
        # MIXED -> MIXED: the prompt half landed the verify half's relay.
        ("mixed_none", lambda w: w.mixed([], 1, peer_verify=4)),
        ("decode_after_mixed", lambda w: w.decode(peer_max=1)),
        ("decode", lambda w: w.decode(peer_max=1)),
        ("mixed_verify_only_merge", lambda w: w.mixed([], 3, peer_verify=3)),
        ("decode_after_mixed", lambda w: w.decode(peer_max=1)),
        ("decode", lambda w: w.decode(peer_max=1)),
        # Idle-verify rank: its running requests retract at this step, the
        # relay their last decode held lands at the entry.
        (
            "mixed_eager",
            lambda w: w.mixed([reqs[5]], 0, peer_verify=2, retracted=every),
        ),
        ("decode_after_mixed", lambda w: w.decode(peer_max=1)),
        ("decode", lambda w: w.decode(peer_max=1)),
        # The plan's verify bucket (8) is not the decode's (1): the bucket
        # gather reads the relay buffers and lands it first.
        ("mixed_early", lambda w: w.mixed([], 1, peer_verify=5)),
        ("decode_after_mixed", lambda w: w.decode(peer_max=1)),
        ("extend", lambda w: w.extend([reqs[6], reqs[7]], peer_max=1)),
        ("decode", lambda w: w.decode(peer_max=1)),
        ("decode", lambda w: w.decode(peer_max=1)),
        ("mixed_both_merge", lambda w: w.mixed([reqs[8]], 2, peer_verify=1)),
        ("decode_after_mixed", lambda w: w.decode(peer_max=1)),
    ]
    steps += [("decode", lambda w: w.decode(peer_max=1))] * 12
    return steps


EXPECTED = {"merged": 5, "fallback": 0, "eager": 1, "early": 1, "none": 1}
MIXED_LABELS = {label for label, _ in _script() if label.startswith("mixed")}


def _reset_counts():
    for key in bsw._MIXED_RELAY_COUNTS:
        bsw._MIXED_RELAY_COUNTS[key] = 0


def _run(*, flag: bool, relay=True, int32=False, fields=False, script=None):
    """One arm of the script; the worker's flag decided as __init__ does (the
    world builds the worker without __init__), before its warmup."""
    orig_warmup = RP._World.warmup

    def warmup(self):
        self.worker._mixed_relay_at_step_start = (
            bsw._mixed_relay_at_step_start_decision(self.worker)
        )
        orig_warmup(self)

    _reset_counts()
    with contextlib.ExitStack() as stack:
        stack.enter_context(RP.relay_pad_mixed_on())
        stack.enter_context(getattr(tpu_envs, FLAG).override(flag))
        stack.enter_context(patch.object(RP._World, "warmup", warmup))
        out = M._run(
            int32=int32,
            script=script or _script(),
            relay_at_step_start=relay,
            fields=fields,
            row_fields=fields,
        )
    out.counts = bsw.mixed_relay_counts()
    _reset_counts()
    return out


@functools.cache
def _arms(int32: bool):
    """(RELAY_AT_STEP_START off, flag off, flag on)."""
    return (
        _run(flag=False, relay=False, int32=int32),
        _run(flag=False, int32=int32),
        _run(flag=True, int32=int32),
    )


def _same(a, b):
    assert a.world.log == b.world.log
    assert len(a.snaps) == len(b.snaps) > 30
    for step, (x, y) in enumerate(zip(a.snaps, b.snaps)):
        for u, v in zip(x, y):
            assert u.dtype == v.dtype and torch.equal(u, v), step
    for u, v in zip(a.final, b.final):
        assert torch.equal(u, v)


def _served(census, name):
    return {
        key
        for step, phase, kind, n, key, site in census.events
        if kind == "compiled" and n == name and step is not None and phase != "warmup"
    }


@pytest.mark.parametrize("int32", [False, True])
def test_outputs_identical(int32):
    base, off, on = _arms(int32)
    kinds = collections.Counter(e[0] for e in off.world.log)
    assert kinds["decode_out"] > 30 and kinds["extend_out"] >= 6, kinds
    n_mixed = sum(1 for label, _ in _script() if label in MIXED_LABELS)
    assert on.world.worker._mixed_steps == n_mixed
    _same(base, off)
    _same(off, on)
    assert int(on.final[0].abs().sum()) > 0


@pytest.mark.parametrize("int32", [False, True])
def test_census_merge_on_mixed_verify_steps_only(int32):
    """A MIXED verify step after a busy decode at its bucket: the held relay's
    own decode_relay_step and the plain step-start op become the merged op
    (one launch fewer); every other step launches the same. Every relay runs
    exactly once in both arms."""
    _, off, on = _arms(int32)
    merges = 0
    for step, n_off, n_on, extra, missing in M._census(off, on):
        if step[1] in MERGE_STEPS:
            assert extra == collections.Counter({MERGED: 1}), (step, extra)
            assert missing == collections.Counter({PLAIN: 1, RELAY: 1}), (
                step,
                missing,
            )
            assert n_on == n_off - 1, (step, n_off, n_on)
            merges += 1
        else:
            assert not extra and not missing and n_on == n_off, (step, extra, missing)
    assert merges == EXPECTED["merged"]
    assert M._count(on.census, RELAY) + M._count(on.census, MERGED) == M._count(
        off.census, RELAY
    ) + M._count(off.census, MERGED)


@pytest.mark.parametrize("int32", [False, True])
def test_nothing_lands_before_the_merged_step_start(int32):
    """On a merged MIXED step the first relay-family launch is the merged op:
    no decode_relay_step ran between the step's entry and its step start (the
    verify half's own relay lands later, before the prompt half)."""
    _, _, on = _arms(int32)
    by_step = collections.defaultdict(list)
    for step, phase, kind, name, key, site in on.census.events:
        if step is not None and kind == "compiled" and name in (MERGED, RELAY, PLAIN):
            by_step[step].append(name)
    seen = 0
    for step, names in by_step.items():
        if step[1] in MERGE_STEPS:
            assert names[0] == MERGED and names.count(MERGED) == 1, (step, names)
            assert PLAIN not in names, (step, names)
            seen += 1
    assert seen == EXPECTED["merged"]


@pytest.mark.parametrize("int32", [False, True])
def test_counters_and_flag_off_counts_nothing(int32):
    base, off, on = _arms(int32)
    assert on.counts == EXPECTED, on.counts
    assert sum(off.counts.values()) == sum(base.counts.values()) == 0


@pytest.mark.parametrize("int32", [False, True])
def test_no_serving_specialization_unwarmed(int32):
    _, _, on = _arms(int32)
    assert _served(on.census, MERGED)
    for name in (MERGED, PLAIN, *RP.RELAY_FAMILY):
        assert not _served(on.census, name) - on.census.warm.get(name, set()), name


def test_unwarmed_key_falls_back_with_identical_outputs():
    """No merged key warmed: each MIXED verify step lands the held relay on its
    own and runs the plain step-start op (counted as fallback); outputs and
    launches as flag off with the same warm set."""
    with patch.object(
        bsw.TpuBlockSpecWorker, "_warmup_relay_step_start", lambda *a, **k: None
    ):
        off = _run(flag=False, int32=True)
        on = _run(flag=True, int32=True)
    _same(off, on)
    assert M._count(on.census, MERGED) == 0
    assert M._count(on.census, RELAY) == M._count(off.census, RELAY)
    want = dict(EXPECTED, merged=0, fallback=EXPECTED["merged"])
    assert on.counts == want, on.counts
    for step, n_off, n_on, extra, missing in M._census(off, on):
        assert not extra and not missing, (step, extra, missing)


def test_row_fields_form_merges_too():
    """With STEP_START_ROW_FIELDS (the v14 c64 set) the merged op is the
    row-fields step-start op: same outputs and row fields, the MIXED verify
    steps' separate relay gone."""
    off = _run(flag=False, int32=True, fields=True)
    on = _run(flag=True, int32=True, fields=True)
    _same(off, on)
    assert on.counts["merged"] == EXPECTED["merged"], on.counts
    assert (
        M._count(on.census, RELAY) == M._count(off.census, RELAY) - EXPECTED["merged"]
    )
    fields_op = M._FIELDS_OP
    assert _served(on.census, fields_op)
    assert not _served(on.census, fields_op) - on.census.warm.get(fields_op, set())


def test_needs_relay_at_step_start(caplog):
    w = SimpleNamespace(_relay_at_step_start=False)
    bsw._RELAY_AT_STEP_START_LOGGED.clear()
    with caplog.at_level(logging.INFO, logger=bsw.logger.name):
        with getattr(tpu_envs, FLAG).override(False):
            assert bsw._mixed_relay_at_step_start_decision(w) is False
        assert "mixed" not in caplog.text
        with getattr(tpu_envs, FLAG).override(True):
            assert bsw._mixed_relay_at_step_start_decision(w) is False
            w._relay_at_step_start = True
            assert bsw._mixed_relay_at_step_start_decision(w) is True
    assert "why=mixed_needs_relay_at_step_start" in caplog.text
    assert "why=mixed_verify" in caplog.text


def test_counter_log_line(caplog):
    _reset_counts()
    try:
        with caplog.at_level(logging.INFO, logger=bsw.logger.name):
            bsw._count_mixed_relay("merged")
        assert (
            "[dsv41] site=mixed_relay_at_step_start mixed=1 merged=1 fallback=0 "
            "eager=0 early=0 none=0"
        ) in caplog.text
    finally:
        _reset_counts()


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
