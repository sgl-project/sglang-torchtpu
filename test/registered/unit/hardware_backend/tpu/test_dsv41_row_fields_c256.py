"""SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS in the DSV4.1 DP8 c256 world.

c256 differs from the c4 / c128 worlds the row-field tests already cover in its
bucket ladder (non-power-of-two buckets, a rank's own bucket below the one its DP
peers set), relay pad off with SPEC_FRESH_RELAY_ROWS (the FutureMap relay) and
int64 spec ints (EAGER_INT32_INPUTS needs RELAY_PAD). This runs
test_dsv41_c4_merges' stand-in draft / verify backends on
test_dsv41_relay_pad_c4's c256 world (FRESH_BUCKETS, C256_SET, _fresh_script),
flag off vs on:

- every output identical at every step (tokens, KV, history, both forwards' rows);
- the census: a step whose step-start op took both offers runs two row ops fewer
  and one step-start op form instead of another, nothing else changes;
- every step_start_fields_op key served was compiled at warmup (no serving
  compile), and the warm count is the draft x verify forms per bucket.
"""

from __future__ import annotations

import collections
import functools
import logging
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import test_dsv41_c4_merges as M  # noqa: E402
import test_dsv41_relay_pad_c4 as RP  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


def _logical_state(world):
    """test_dsv41_c4_merges' snapshot state, with the plain FutureMap's relay
    buffers (new_seq_lens_buf / output_tokens_buf) instead of the padded map's."""
    fm = world.future_map
    if isinstance(fm, M.relay_pad.PaddedSpecFutureMap):
        return M._orig_logical_state(world)
    with world.census.paused():
        return (
            world.hasher.history.clone(),
            fm.new_seq_lens_buf.clone(),
            fm.output_tokens_buf.clone(),
        )


M._orig_logical_state = M._logical_state


def _c256_run(row_fields: bool):
    flags = dict(RP.C256_SET)
    # The current c256 recipe also runs PACKED_RESULT_D2H (C256_SET predates it).
    # ACCEPT_IN_WRITER (also on) is not modelled: this world's draft-KV writer
    # stand-in has no accept plan; the pair is served together at c128.
    flags["SGLANG_TPU_DSV41_PACKED_RESULT_D2H"] = True
    flags["SGLANG_TPU_SPEC_FRESH_RELAY_ROWS"] = True
    flags[M.INT32] = False
    flags[M.RELAY_AT_STEP_START] = False
    flags["SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS"] = row_fields
    rp = sys.modules[RP.__name__]
    with (
        patch.object(rp, "BUCKETS", RP.FRESH_BUCKETS),
        patch.object(rp, "POOL", RP.FRESH_POOL),
        patch.object(rp, "CAP", RP.FRESH_CAP),
        patch.object(RP._Hasher, "pad_row", RP.FRESH_POOL),
        patch.object(M, "_logical_state", _logical_state),
        M._merge_world(sim=False, fields=True),
    ):
        world, census, snaps = RP._run(
            False, flags=flags, script=RP._fresh_script(), step_start_rows=True
        )
    return SimpleNamespace(world=world, census=census, snaps=snaps)


@functools.cache
def _pair():
    return _c256_run(False), _c256_run(True)


def test_c256_row_fields_outputs_identical():
    off, on = _pair()
    kinds = collections.Counter(e[0] for e in off.world.log)
    assert kinds["draft_rows"] > 20 and kinds["verify_rows"] > 20, kinds
    assert off.world.log == on.world.log
    assert len(off.snaps) == len(on.snaps) > 20
    assert off.world.worker._packed_result_d2h and on.world.worker._packed_result_d2h
    for step, (a, b) in enumerate(zip(off.snaps, on.snaps)):
        for x, y in zip(a, b):
            assert x is not None and y is not None, step
            assert x.dtype == y.dtype and M.torch.equal(x, y), step


def test_c256_row_fields_census():
    off, on = _pair()
    merged, both_taken = 0, 0
    for step, n_off, n_on, extra, missing in M._census(off, on):
        if extra.get(M._FIELDS_OP):
            merged += 1
            taken = missing.get(M._ROW_OP, 0)
            assert n_on == n_off - taken, (step, n_off, n_on)
            assert extra == collections.Counter({M._FIELDS_OP: 1}), (step, extra)
            replaced = missing - collections.Counter({M._ROW_OP: taken})
            assert dict(replaced) == {"select_step_rows_packed": 1}, (step, missing)
            both_taken += taken == 2
        else:
            assert n_on == n_off and not extra and not missing, (step, extra, missing)
    assert merged == M._count(on.census, M._FIELDS_OP) > 0
    assert both_taken > 0 and both_taken >= merged // 2, (merged, both_taken)
    print(f"c256 world: merged steps {merged}, both offers taken {both_taken}")


def test_c256_row_fields_no_serving_compile():
    _, on = _pair()
    served = {
        key
        for step, phase, kind, name, key, site in on.census.events
        if kind == "compiled"
        and name == M._FIELDS_OP
        and step is not None
        and phase != "warmup"
    }
    warm = on.census.warm.get(M._FIELDS_OP, set())
    assert served and not served - warm, served - warm
    w = on.world.worker
    assert w._step_fields_frozen and w._step_fields_warm
    # One draft form x one verify form per bucket in this world (the precompile's
    # dummy forwards record one layout per bucket), no relay at step start.
    assert len(w._step_fields_warm) == len(RP.FRESH_BUCKETS), w._step_fields_warm
    print(f"c256 world: warmed {len(warm)}, served {len(served)}")


def test_c256_row_fields_engagement_lines(caplog):
    from sglang_tpu.models.deepseek_v41 import attention_backend as ab

    ab._STEP_START_ROW_FIELDS_LOGGED.clear()
    with caplog.at_level(logging.INFO):
        _c256_run(True)
    lines = M._lines(caplog, "step_start_row_fields")
    assert lines[0] == "[dsv41] site=step_start_row_fields used=True why=block_worker"
    assert (
        f"[dsv41] site=step_start_row_fields used=True why=warmed={len(RP.FRESH_BUCKETS)}"
        in lines
    )
    assert "[dsv41] site=step_start_row_fields offer_taken=True" in lines
    assert not any("unwarmed" in line for line in lines), lines


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
