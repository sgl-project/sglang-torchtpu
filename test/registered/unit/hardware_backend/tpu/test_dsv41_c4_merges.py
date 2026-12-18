"""c4 small-program merges on the DSpark spec step, each behind its own flag.

- SGLANG_TPU_DSV41_RELAY_AT_STEP_START (item A): a busy step's relay
  (decode_relay_step: the Engram commit and the FutureMap scatter) is held and
  runs inside the next busy step's step-start op (relay_pad.relay_step_rows_op);
  any other reader or writer of the relay buffers or the device Engram history
  lands it on its own first.

Through the public entries on CPU, with the c4 world of test_dsv41_relay_pad_c4
(the scheduler's prepare / resolve / publish / stash, TpuSpecWorker's
forward_batch_generation, step, draft / verify / _accept / commit, idle steps,
extends, filter / merge, retraction and re-admission into freed pool rows;
stubbed forwards and draft KV writers; a recording direct_compile whose outputs
are fresh copies, as on TPU). Flag on vs off, the c4 set (RELAY_PAD,
STEP_START_ROWS, ...) on in both arms, EAGER_INT32_INPUTS on and off, greedy
and compiled-simulated accept:

- exactness: tokens, accept lengths, draft KV writes, verify inputs, draft block
  inputs and draft ring rows identical at every step; the Engram history and
  the relay buffers identical at every step once the held relay is applied
  (on a copy, without landing it), and after the run's final landing;
- launch census: every relay runs exactly once; a steady busy step (bucket hit
  after a busy step) is exactly one launch fewer (relay + step-start -> one op);
  a step that lands the held relay (extend, idle, bucket miss) runs exactly that
  decode_relay_step more; the run's total drops by the number of merged ops;
- no serving specialization of the merged op that warmup did not build (the
  worker's warm set is frozen after warmup, as init_cuda_graphs freezes it);
- landing order unit tests (buffer reads, history reads, real stores, the
  publish / stash skips, the extend scatter, the bucket gather); a host tensor
  never reaches the merged op.
"""

from __future__ import annotations

import collections
import contextlib
import functools
import logging
import sys
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.utils._pytree import tree_flatten, tree_map

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import test_dsv41_relay_pad_c4 as RP  # noqa: E402

from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.experimental.speculative import base_spec_worker  # noqa: E402
from sglang_tpu.experimental.speculative import relay_pad  # noqa: E402
from sglang_tpu.experimental.speculative import block_spec_worker as bsw  # noqa: E402
from sglang_tpu.experimental.speculative.spec_utils import spec_int_dtype  # noqa: E402
from sglang_tpu.models.deepseek_v41 import engram_device_history  # noqa: E402

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

# A tensor flag read (the row-field offer's inference-tensor check), not a launch.
RP._METADATA.add("is_inference")

RELAY_AT_STEP_START = "SGLANG_TPU_DSV41_RELAY_AT_STEP_START"
INT32 = "SGLANG_TPU_DSV41_EAGER_INT32_INPUTS"
SIM = "SGLANG_TPU_SPEC_SIM_ACCEPT_COMPILED"
MERGED = "relay_step_rows_packed"


# --- the world with the merge flags ------------------------------------------------


def _logical_state(world):
    """(history, seq_buf, tok_buf) with the held relay applied on copies (its
    function, census paused), the held relay left held."""
    fm = world.future_map
    with world.census.paused():
        held = fm.held() if isinstance(fm, relay_pad.PaddedSpecFutureMap) else None
        if held is None:
            history = world.hasher.history.clone()
            bufs = (
                fm.__dict__.get("_seq_buf", None),
                fm.__dict__.get("_tok_buf", None),
            )
            return history, *(None if b is None else b.clone() for b in bufs)
        owner, commit, shift, args = held
        out = relay_pad.decode_relay_op(commit, shift).__wrapped__(
            *fm.relay_inputs(owner, args)
        )
        return tuple(t.clone() for t in out)


@contextlib.contextmanager
def _merge_world(*, sim: bool, no_step_start: bool = False, fields: bool = False):
    """test_dsv41_relay_pad_c4's world plus the worker fields __init__ /
    init_cuda_graphs set for the merges (the world builds the worker without
    __init__); the warm set frozen once the world's warmup ran; snapshots of
    the logical history and relay buffers."""
    orig_worker, orig_warmup = RP._World._worker, RP._World.warmup
    orig_snapshot = RP._World.snapshot

    def worker(self):
        w = orig_worker(self)
        bsw._RELAY_AT_STEP_START_LOGGED.clear()
        w._relay_at_step_start = bsw._relay_at_step_start_decision(w)
        w._relay_step_warm = set()
        w._relay_step_frozen = False
        if fields:
            # C': stand-in DSV4.1 backends (their metadata build: _backend_rows).
            w._draft_runner = SimpleNamespace(attn_backend=SimpleNamespace())
            w.target_worker.model_runner.attn_backend = SimpleNamespace()
        bsw._STEP_START_ROW_FIELDS_LOGGED.clear()
        w._step_start_row_fields = bsw._step_start_row_fields_decision(w)
        w._step_fields_warm = set()
        w._step_fields_frozen = False
        if no_step_start:
            # Busy steps without the step-start op (step()'s other branches).
            w._step_start_rows = False
        if sim:
            # SIM real-draft-token acceptance (the c4 benchmark's accept).
            w._simulate_acc_len = 3.5
            w._simulate_real_tokens = True
            w._build_simulated_tensors()
        return w

    def warmup(self):
        orig_warmup(self)
        w = self.worker
        if fields:
            # The precompile's dummy draft / verify forwards: their row op calls
            # record each bucket's forms; then the worker warms its merged op.
            self.census.phase = "warmup"
            for pbs in RP.BUCKETS:
                with self.census.paused():
                    zeros = torch.zeros((pbs * RP.W,), dtype=spec_int_dtype())
                zeros = self.census.mark(zeros)
                for kind in ("draft", "verify"):
                    _backend_rows(self, kind, zeros, zeros, [0] * pbs, pbs, RP.W)
            if w._step_start_row_fields:
                w._warmup_step_start_row_fields()
            self.census.phase = "serve"
        w._relay_step_frozen = True
        w._step_fields_frozen = True
        if isinstance(self.future_map, relay_pad.PaddedSpecFutureMap):
            with self.census.paused():
                warm = self.worker._relay_warmup_map()
            self.map_forms = [
                tuple(
                    (t.shape, t.dtype, t.device)
                    for t in (m.__dict__["_seq_buf"], m.__dict__["_tok_buf"])
                )
                for m in (self.future_map, warm)
            ]

    def snapshot(self):
        _, kv = orig_snapshot(self)
        history, seq_buf, tok_buf = _logical_state(self)
        return history[: RP.POOL], kv, seq_buf, tok_buf

    orig_draft = RP._World._forward_draft_block
    orig_verify = RP._World._forward_target_verify

    def draft_block(self, *, state, live_mask, rows, verify_input):
        if fields and verify_input.seq_lens_cpu.shape[0] > 0:
            start = self.worker._step_start
            if start is not None and start.rows is rows:
                block = start.draft_inputs
                _backend_rows(
                    self,
                    "draft",
                    block.positions,
                    block.cache_locs,
                    verify_input.req_pool_indices_cpu.tolist(),
                    state.seq_lens.shape[0],
                    RP.W,
                )
        return orig_draft(
            self, state=state, live_mask=live_mask, rows=rows, verify_input=verify_input
        )

    def target_verify(self, **kw):
        verify_input = kw["verify_input"]
        if fields and verify_input.seq_lens_cpu.shape[0] > 0:
            rows = kw["rows"]
            _backend_rows(
                self,
                "verify",
                rows.flat_positions,
                rows.flat_cache_locs,
                verify_input.req_pool_indices_cpu.tolist(),
                kw["bucket_state"].seq_lens.shape[0],
                RP.W,
            )
        return orig_verify(self, **kw)

    with (
        patch.object(RP._World, "_worker", worker),
        patch.object(RP._World, "warmup", warmup),
        patch.object(RP._World, "_forward_draft_block", draft_block),
        patch.object(RP._World, "_forward_target_verify", target_verify),
        patch.object(RP._World, "snapshot", snapshot),
        patch.object(
            base_spec_worker,
            "get_disagg",
            lambda: SimpleNamespace(disaggregation_mode="null"),
        ),
    ):
        yield


def _final_state(world):
    """The run's end state after landing a held relay (a last reader)."""
    world.census.step = ("final", "land")
    fm = world.future_map
    if isinstance(fm, relay_pad.PaddedSpecFutureMap):
        fm.land_held()
    with world.census.paused():
        return (
            world.hasher.history[: RP.POOL].clone(),
            fm.__dict__["_seq_buf"].clone(),
            fm.__dict__["_tok_buf"].clone(),
        )


def _run(
    *,
    int32: bool,
    sim: bool = False,
    script=None,
    no_step_start=False,
    fields=False,
    tp8=False,
    **merges,
):
    flags = dict(RP.C4_SET)
    flags[INT32] = int32
    flags[SIM] = sim
    flags[RELAY_AT_STEP_START] = merges.get("relay_at_step_start", False)
    flags["SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS"] = merges.get("row_fields", False)
    torch.manual_seed(0)  # the simulated accept length draws (host RNG)
    final = {}
    orig_run_script = script or (RP._tp8_script() if tp8 else RP._script())

    def capture_final(world):
        final["state"] = _final_state(world)

    with _merge_world(sim=sim, no_step_start=no_step_start, fields=fields):
        world, census, snaps = RP._run(
            True,
            flags=flags,
            script=list(orig_run_script) + [("final", capture_final)],
            step_start_rows=True,
            tp8=tp8,
        )
    return SimpleNamespace(
        world=world, census=census, snaps=snaps[:-1], final=final["state"]
    )


@functools.cache
def _pair(int32: bool, sim: bool = False):
    return _run(int32=int32, sim=sim), _run(
        int32=int32, sim=sim, relay_at_step_start=True
    )


CASES = [(False, False), (True, False), (True, True)]  # (int32, sim)


def _steps(census):
    return {
        k: v
        for k, v in RP._per_step(census).items()
        if k[0] != "final" and k[1] not in ("final", "flush")
    }


# --- exactness ------------------------------------------------------------------------


@pytest.mark.parametrize("int32,sim", CASES)
def test_outputs_identical(int32, sim):
    off, on = _pair(int32, sim)
    kinds = collections.Counter(e[0] for e in off.world.log)
    assert kinds["decode_out"] > 80 and kinds["verify_in"] > 100, kinds
    assert kinds["draft_in"] > 100 and kinds["draft_kv_rows"] > 100, kinds
    lens = {n for e in off.world.log if e[0] == "decode_out" for n in e[3]}
    assert len(lens) > 1, lens  # accept lengths vary
    assert off.world.log == on.world.log
    assert len(off.snaps) == len(on.snaps) > 100
    for step, (a, b) in enumerate(zip(off.snaps, on.snaps)):
        for x, y in zip(a, b):
            assert x.dtype == y.dtype and torch.equal(x, y), step
    for x, y in zip(off.final, on.final):
        assert torch.equal(x, y)
    assert int(off.final[0].abs().sum()) > 0


# --- MIXED steps (SGLANG_TPU_DSV41_RELAY_PAD_MIXED) -------------------------------------


@functools.cache
def _mixed_pair(int32: bool):
    def run(**merges):
        with RP.relay_pad_mixed_on():
            return _run(int32=int32, script=RP._mixed_script(), **merges)

    return run(), run(relay_at_step_start=True)


@pytest.mark.parametrize("int32", [False, True])
def test_mixed_steps_relay_at_step_start(int32):
    """test_dsv41_relay_pad_c4's MIXED script (both halves, verify-only,
    prompt-only and idle ranks), relay pad on in both arms, RELAY_AT_STEP_START
    off vs on, EAGER_INT32_INPUTS off and on: tokens, inputs, draft KV, the
    Engram history and relay buffers (held relay applied) identical after every
    step and after the final landing. A MIXED step's held verify relay lands
    before its prompt half (block_spec_worker.extend); decode steps keep it."""
    off, on = _mixed_pair(int32)
    assert off.world.log == on.world.log
    n_mixed = sum(1 for label, _ in RP._mixed_script() if label in RP.MIXED_KINDS)
    assert off.world.worker._mixed_steps == on.world.worker._mixed_steps == n_mixed
    assert len(off.snaps) == len(on.snaps) > 60
    for step, (a, b) in enumerate(zip(off.snaps, on.snaps)):
        for x, y in zip(a, b):
            assert x.dtype == y.dtype and torch.equal(x, y), step
    for x, y in zip(off.final, on.final):
        assert torch.equal(x, y)
    # Steady decode steps still merge the held relay into the step-start op.
    on_steps = _steps(on.census)
    merged = [s for s, ev in on_steps.items() if any(e[2] == MERGED for e in ev)]
    assert len(merged) > 30, len(merged)


@pytest.mark.parametrize("int32", [False, True])
def test_mixed_steps_no_serving_specialization_unwarmed(int32):
    """The MIXED script, RELAY_AT_STEP_START on, int32 off / on: every merged-op
    and relay-family key served (MIXED steps' halves included) was built by the
    warmup."""
    _, on = _mixed_pair(int32)
    for name in (MERGED, *RP.RELAY_FAMILY):
        keys = {
            key
            for step, phase, kind, n, key, site in on.census.events
            if kind == "compiled"
            and n == name
            and step is not None
            and phase != "warmup"
        }
        if name == MERGED:
            assert keys, name
        assert not keys - on.census.warm.get(name, set()), (name, int32)


# --- the TP8 layout (layout 2 with the Engram device history) ---------------------------


@functools.cache
def _tp8_pair(int32: bool):
    return _run(int32=int32, tp8=True), _run(
        int32=int32, tp8=True, relay_at_step_start=True
    )


@pytest.mark.parametrize("int32", [False, True])
def test_tp8_layout_relay_at_step_start(int32):
    """The TP8 layout (attention DP 1, TP-deterministic draws, the relay pad on
    in both arms), RELAY_AT_STEP_START off vs on, EAGER_INT32_INPUTS off and on:
    tokens, accept lengths, draft KV writes, verify / draft inputs and the
    Engram history and relay buffers (held relay applied) identical at every
    step and after the final landing; every relay runs exactly once (merged into
    the next busy step's step-start op, or landed on its own: a history read
    lands it through EngramDeviceHistory.pending_write); the merged op serves
    only keys warmup built, and every relay-family key is warm."""
    off, on = _tp8_pair(int32)
    kinds = collections.Counter(e[0] for e in off.world.log)
    assert kinds["decode_out"] > 60 and kinds["verify_in"] > 60, kinds
    assert off.world.log == on.world.log
    assert len(off.snaps) == len(on.snaps) > 60
    for step, (a, b) in enumerate(zip(off.snaps, on.snaps)):
        for x, y in zip(a, b):
            assert x.dtype == y.dtype and torch.equal(x, y), step
    for x, y in zip(off.final, on.final):
        assert torch.equal(x, y)
    assert int(off.final[0].abs().sum()) > 0
    want = torch.int32 if int32 else torch.int64
    assert off.final[1].dtype == on.final[1].dtype == want
    merged = _count(on.census, MERGED)
    relays_off = _count(off.census, "decode_relay_step")
    relays_on = _count(on.census, "decode_relay_step")
    assert relays_on + merged == relays_off and merged > 40, (
        relays_on,
        merged,
        relays_off,
    )
    served = {
        key
        for step, phase, kind, name, key, site in on.census.events
        if kind == "compiled" and name == MERGED and step is not None
    }
    assert served and not served - on.census.warm.get(MERGED, set())
    for name in RP.RELAY_FAMILY:
        for census in (off.census, on.census):
            keys = {
                key
                for step, phase, kind, n, key, site in census.events
                if kind == "compiled"
                and n == name
                and step is not None
                and phase != "warmup"
            }
            assert not keys - census.warm.get(name, set()), name
    from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

    for arm in (off, on):
        assert SpecTpSyncSite.SPEC_TARGET not in arm.world.broadcasts
    assert int(off.world.worker._extend_digest) == int(on.world.worker._extend_digest)


# --- launch census --------------------------------------------------------------------


def _census(off, on):
    s_off, s_on = _steps(off.census), _steps(on.census)
    assert list(s_off) == list(s_on)
    rows = []
    for step in s_off:
        # Structural launches: canonicalizing clones depend on argument layout
        # (platform, step), not on the merge (RP._is_canon_clone).
        lo, ln = RP._structural(s_off[step]), RP._structural(s_on[step])
        rows.append(
            (
                step,
                len(lo),
                len(ln),
                collections.Counter(e[2] for e in ln)
                - collections.Counter(e[2] for e in lo),
                collections.Counter(e[2] for e in lo)
                - collections.Counter(e[2] for e in ln),
            )
        )
    return rows


def _count(census, name):
    return sum(
        1
        for step, phase, kind, n, key, site in census.events
        if kind == "compiled" and n == name and step is not None and phase != "warmup"
    )


@pytest.mark.parametrize("int32,sim", CASES)
def test_census_every_relay_once_and_steady_busy_minus_one(int32, sim):
    off, on = _pair(int32, sim)
    merged = _count(on.census, MERGED)
    relays_off = _count(off.census, "decode_relay_step")
    relays_on = _count(on.census, "decode_relay_step")
    # Every relay runs exactly once: merged, or landed on its own (the run's
    # final landing included).
    assert relays_on + merged == relays_off, (relays_on, merged, relays_off)
    assert merged > 60, merged
    total_off = sum(r[1] for r in _census(off, on))
    total_on = sum(r[2] for r in _census(off, on))
    final_on = len(RP._structural(RP._per_step(on.census).get(("final", "land"), [])))
    assert total_on + final_on == total_off - merged, (total_off, total_on, merged)
    steady = 0
    for step, n_off, n_on, extra, missing in _census(off, on):
        if extra.get(MERGED):
            # The step-start op took the previous busy step's relay.
            assert extra == collections.Counter({MERGED: 1}), (step, extra)
            assert missing == collections.Counter(
                {"select_step_rows_packed": 1, "decode_relay_step": 1}
            ), (step, missing)
            assert n_on == n_off - 1, (step, n_off, n_on)
            steady += 1
        else:
            # No merge: the step's own relay is held (one fewer), and a relay
            # held from before lands here on its own (one more), or not.
            assert not extra.keys() - {"decode_relay_step"}, (step, extra)
            assert not missing.keys() - {"decode_relay_step"}, (step, missing)
            assert n_on - n_off in (-1, 0, 1), (step, n_off, n_on)
    assert steady == merged


@pytest.mark.parametrize("int32,sim", CASES)
def test_no_serving_specialization_unwarmed(int32, sim):
    _, on = _pair(int32, sim)
    served = {
        key
        for step, phase, kind, name, key, site in on.census.events
        if kind == "compiled"
        and name == MERGED
        and step is not None
        and phase != "warmup"
    }
    assert served and not served - on.census.warm.get(MERGED, set())
    w = on.world.worker
    assert w._relay_step_frozen and w._relay_step_warm
    # Busy and idle relay-family keys stay warm too.
    for name in RP.RELAY_FAMILY:
        keys = {
            key
            for step, phase, kind, n, key, site in on.census.events
            if kind == "compiled"
            and n == name
            and step is not None
            and phase != "warmup"
        }
        assert not keys - on.census.warm.get(name, set()), name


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


def test_int32_contract_merged_op_takes_only_the_pool_rows_as_int64():
    """EAGER_INT32_INPUTS: the merged op's int64 tensor inputs are the pool rows
    alone (decode_relay_step and select_step_rows_packed take them once each;
    shared, the merged op takes them once)."""
    _, on = _pair(True)
    keys = {
        key
        for step, phase, kind, name, key, site in on.census.events
        if kind == "compiled" and name == MERGED and step is not None
    }
    assert keys
    for key in keys:
        assert len(_int64_inputs(key)) == 1, key


def test_busy_steps_without_step_start_land_the_held_relay():
    """A busy step that runs no step-start op (step()'s select_verify_rows
    branches) lands the held relay before its draft and verify: same outputs,
    every relay on its own, no merged op."""
    off = _run(int32=True, no_step_start=True)
    on = _run(int32=True, no_step_start=True, relay_at_step_start=True)
    assert off.world.log == on.world.log
    for a, b in zip(off.snaps, on.snaps):
        for x, y in zip(a, b):
            assert torch.equal(x, y)
    assert _count(on.census, MERGED) == 0
    assert (
        _count(on.census, "decode_relay_step")
        == _count(off.census, "decode_relay_step")
        > 80
    )


def test_warm_map_matches_the_served_map_and_steady_steps_hit():
    """The warm relay map's buffers are the served map's in shape, dtype and
    device (else every steady step would miss the warm key and save nothing);
    every steady busy step after a busy step ran the merged op."""
    _, on = _pair(True)
    served, warm = on.world.map_forms
    assert served == warm
    hits = [
        step
        for step, n_off, n_on, extra, missing in _census(*_pair(True))
        if step[1] in ("decode_hit", "bucket_up_hit")
    ]
    assert hits and all(_count_in(on.census, step, MERGED) == 1 for step in hits), hits


def _count_in(census, step, name):
    return sum(
        1
        for s, phase, kind, n, key, site in census.events
        if s == step and kind == "compiled" and n == name
    )


def test_the_commit_op_has_a_stable_identity():
    """The warm key holds owner.commit_op: the owner's stored commit callable,
    the same object on every access (warmup and serving read it alike)."""
    owner = _owner(_Hasher(), [])
    assert owner.commit_op is owner.commit_op is owner._ops["commit"]
    _, on = _pair(True)
    w = on.world.worker
    commits = {k[0] for k in w._relay_step_warm}
    assert commits == {on.world.owner.commit_op}, commits


def test_unwarmed_key_keeps_the_two_ops():
    """After the freeze a merged key warmup did not record lands the held relay
    and runs the plain step-start op: no new specialization, same outputs."""
    off = _pair(True)[0]
    with patch.object(
        bsw.TpuBlockSpecWorker, "_warmup_relay_step_start", lambda *a, **k: None
    ):
        on = _run(int32=True, relay_at_step_start=True)
    assert off.world.log == on.world.log
    for a, b in zip(off.snaps, on.snaps):
        for x, y in zip(a, b):
            assert torch.equal(x, y)
    assert _count(on.census, MERGED) == 0
    assert _count(on.census, "decode_relay_step") == _count(
        off.census, "decode_relay_step"
    )


# --- landing order (unit) -------------------------------------------------------------

POOL, SCRATCH, BUCKET, N = 9, 8, 4, 5


class _Hasher:
    def __init__(self):
        self.history = torch.arange((POOL + 1) * 2, dtype=torch.int32).view(-1, 2) % 7


def _owner(hasher, calls):
    owner = object.__new__(engram_device_history.EngramDeviceHistory)
    owner._hasher_ref = weakref.ref(hasher)
    commit = engram_device_history._cpu_ops(
        pad_row=POOL, pad_id=0, image_token_id=None
    )["commit"]

    def counted(*args):
        calls.append("commit")
        return commit(*args)

    owner._ops = {"commit": counted}
    return owner


def _map(device="cpu"):
    pool = SimpleNamespace(
        size=POOL, req_to_token=torch.zeros((POOL, 4), dtype=torch.int64)
    )
    fm = relay_pad.PaddedSpecFutureMap(
        device, RP._DSPARK, pool, needs_cpu_seq_lens=False, scratch=SCRATCH, serve=False
    )
    fm._use_dynamic_index = True
    return fm


def _held_args(fm, rows=(3, 5)):
    live = torch.tensor(rows, dtype=torch.int64)
    index = fm.write_index(live, BUCKET)
    rpi = torch.zeros((BUCKET,), dtype=torch.int64)
    rpi[: len(rows)] = live
    accept_tokens = torch.arange(BUCKET * (N + 1), dtype=torch.int64).view(BUCKET, -1)
    lens = torch.tensor([3, 2, 0, 0], dtype=torch.int32)
    return (
        torch.full((BUCKET,), 11, dtype=torch.int64),
        accept_tokens,
        rpi,
        lens,
        index,
        torch.tensor([40, 50, 0, 0], dtype=torch.int64),
        torch.tensor([7, 8, 0, 0], dtype=torch.int64),
    )


def _apply_now(fm, owner, args):
    """The off arm: the relay at commit (decode_step)."""
    fm.decode_step(
        owner,
        relay_pad.decode_relay_op(owner.commit_op, 50),
        fm.relay_inputs(owner, args),
    )


def _state(fm, hasher):
    return (
        hasher.history.clone(),
        fm.__dict__["_seq_buf"].clone(),
        fm.__dict__["_tok_buf"].clone(),
    )


def _both(action):
    """(off state, on state, on relay calls) of ``action(fm, owner)`` after a
    relay applied at once (off) or held (on)."""
    out = []
    for hold in (False, True):
        calls = []
        hasher = _Hasher()
        owner = _owner(hasher, calls)
        fm = _map()
        args = _held_args(fm)
        if hold:
            fm.defer_decode_step(owner, owner.commit_op, 50, args)
            assert fm.held() is not None and calls == []
        else:
            _apply_now(fm, owner, args)
        action(fm, owner)
        calls_after, held_after = list(calls), fm.held() is not None
        fm.land_held()  # compare whole states
        out.append((_state(fm, hasher), calls_after, held_after))
    (off, _, _), (on, calls, held) = out
    for x, y in zip(off, on):
        assert torch.equal(x, y)
    return calls, held


def test_a_buffer_read_lands_the_held_relay():
    calls, held = _both(lambda fm, owner: fm.new_seq_lens_buf)
    assert calls == ["commit"] and not held
    calls, held = _both(lambda fm, owner: fm.output_tokens_buf)
    assert calls == ["commit"] and not held


def test_a_history_read_lands_the_held_relay():
    calls, held = _both(lambda fm, owner: owner.history)
    assert calls == ["commit"] and not held


def test_a_real_store_lands_first_then_writes_the_rebound_buffer():
    """A store of other values into the held relay's rows: relay rows first,
    then the store (the store wins), as at commit."""

    def store(fm, owner):
        fm.publish(
            torch.tensor([3, 5], dtype=torch.int64),
            torch.tensor([91, 92], dtype=torch.int64),
        )
        fm.stash_bonus_tokens(
            torch.tensor([5], dtype=torch.int64), torch.tensor([93], dtype=torch.int64)
        )

    calls, held = _both(store)
    assert calls == ["commit"] and not held


@pytest.mark.parametrize("role", ["_seq_buf", "_tok_buf"])
def test_a_store_into_the_held_buffer_object_lands_and_rebinds(role):
    """_store handed the raw (pre-relay) buffer object: the held relay lands
    first and the store goes into the rebound buffer, not the stale one."""

    def store(fm, owner):
        fm._store(
            fm.__dict__[role],
            torch.tensor([3], dtype=torch.int64),
            torch.tensor([99], dtype=torch.int64),
        )

    calls, held = _both(store)
    assert calls == ["commit"] and not held


@pytest.mark.parametrize("target", ["new_seq_lens_buf", "output_tokens_buf", "history"])
def test_a_direct_assignment_lands_first(target):
    """Rebinding a relay buffer or the device history while a relay is held
    lands it into the old one first (as at commit), then rebinds."""

    def assign(fm, owner):
        if target == "history":
            # A replacement built without reading the getter (tests the setter).
            owner.history = torch.full((POOL + 1, 2), 5, dtype=torch.int32)
        else:
            setattr(fm, target, torch.full((POOL + SCRATCH + 1,), 4))

    calls, held = _both(assign)
    assert calls == ["commit"] and not held


def test_a_rejected_hold_leaves_the_previous_one_held():
    hasher, fm = _Hasher(), _map("meta")
    calls = []
    owner = _owner(hasher, calls)
    dev = torch.zeros((BUCKET,), dtype=torch.int64, device="meta")
    fm.defer_decode_step(owner, owner.commit_op, 50, (dev,) * 7)
    first = fm.held()
    with pytest.raises(ValueError, match="host tensor"):
        fm.defer_decode_step(
            owner, owner.commit_op, 50, (dev,) * 6 + (torch.zeros(BUCKET),)
        )
    assert fm.held() is first and calls == []


def test_the_key_names_the_op():
    args = ((torch.zeros(2),), "", (torch.zeros(2), 3))
    assert bsw._relay_step_key(len, 50, args) != bsw._relay_step_key(abs, 50, args)
    assert bsw._relay_step_key(len, 50, args) != bsw._relay_step_key(len, 51, args)


def test_flag_off_step_start_is_the_plain_op_call():
    """RELAY_AT_STEP_START off: the busy step-start is select_step_rows_packed on
    the original positional arguments, with no merge-path preparation."""
    w = object.__new__(bsw.TpuBlockSpecWorker)
    w._relay_at_step_start = False
    w._step_start_ring = False
    w.num_verify_rows, w._mask_token_id, w._draft_block_width = N + 1, 96, N + 1
    calls = []
    t = torch.zeros((BUCKET,), dtype=torch.int64)
    with (
        patch.object(bsw, "select_step_rows_packed", lambda *a: calls.append(a)),
        patch.object(
            bsw.TpuBlockSpecWorker,
            "_step_start_args",
            lambda *a, **k: pytest.fail("merge-path preparation with the flag off"),
        ),
        patch.object(relay_pad, "served_map", lambda: pytest.fail("served_map")),
    ):
        w._select_busy_step_start_rows(
            t, t, bonus_tokens=t, live_mask=t, req_pool_indices=t
        )
    assert calls == [(t, t, N + 1, t, t, 96, N + 1, None, None)]


def test_before_step_without_step_start_lands():
    hasher, fm = _Hasher(), _map()
    calls = []
    owner = _owner(hasher, calls)
    fm.defer_decode_step(owner, owner.commit_op, 50, _held_args(fm))
    w = object.__new__(bsw.TpuBlockSpecWorker)
    w._relay_at_step_start = True
    with patch.object(relay_pad, "_served", weakref.ref(fm)):
        w._before_step_without_step_start()
    assert calls == ["commit"] and fm.held() is None


def test_the_marked_publish_and_stash_keep_it_held():
    """The scheduler's publish / stash of the very tensors the held relay writes
    skip their store and leave it held (no landing)."""

    def marked(fm, owner):
        seq, bonus = _held_args(fm)[5][:2], _held_args(fm)[6][:2]
        fm.mark_written(live_seq_lens=seq, live_bonus=bonus)
        fm.publish(torch.tensor([3, 5], dtype=torch.int64), seq)
        fm.stash(
            torch.tensor([3, 5], dtype=torch.int64),
            SimpleNamespace(
                bonus_tokens=bonus,
                topk_p=None,
                topk_index=None,
                hidden_states=None,
                draft_probs=None,
                dsa_topk_indices=None,
            ),
        )
        assert not fm._written_seq_lens_set and not fm._written_bonus_set

    with patch.object(
        relay_pad.PaddedSpecFutureMap, "_maybe_init_forward_bufs", lambda *a: None
    ):
        calls, held = _both(lambda fm, owner: (marked(fm, owner), fm.held()))
    # The publish / stash did not land it.
    assert calls == [] and held


def test_the_bucket_gather_and_extend_scatter_land_first():
    def gather(fm, owner):
        seq, tok, live = fm.gather_bucket(
            fm.read_index(torch.tensor([3, 5], dtype=torch.int64), BUCKET),
            torch.tensor([3, 5, 0, 0], dtype=torch.int64),
        )
        assert seq[:2].tolist() == [40, 50] and tok[:2].tolist() == [7, 8]

    calls, held = _both(gather)
    assert calls == ["commit"] and not held

    def scatter(fm, owner):
        index = fm.write_index(torch.tensor([5], dtype=torch.int64), BUCKET)
        fm.scatter_bucket(index, torch.full((BUCKET,), 77), torch.full((BUCKET,), 78))

    calls, held = _both(scatter)
    assert calls == ["commit"] and not held


def test_a_second_hold_lands_the_first():
    calls = []
    hasher, fm = _Hasher(), _map()
    owner = _owner(hasher, calls)
    fm.defer_decode_step(owner, owner.commit_op, 50, _held_args(fm))
    fm.defer_decode_step(owner, owner.commit_op, 50, _held_args(fm, rows=(2,)))
    assert calls == ["commit"] and fm.held() is not None


def test_merged_op_equals_relay_then_step_start():
    """relay_step_rows_op on shared and unshared arguments: the relay outputs
    and the StepStartRows equal decode_relay_step then select_step_rows_packed,
    bitwise, dtypes included."""
    from sglang_tpu.experimental.speculative.spec_ops import select_step_rows_packed

    for int32 in (False, True):
        dtype = torch.int32 if int32 else torch.int64
        hasher, fm = _Hasher(), _map()
        owner = _owner(hasher, [])
        args = tuple(
            a.to(dtype) if a.dtype == torch.int64 and i not in (2,) else a
            for i, a in enumerate(_held_args(fm))
        )
        g = torch.Generator().manual_seed(int(int32))
        window = torch.randint(1, 900, (BUCKET, 2 * N + 3), generator=g).to(dtype)
        window[:, -1] = torch.tensor([38, 49, 0, 0])
        step_args = (
            window,
            args[5],
            N + 1,
            args[6],
            torch.tensor([True, True, False, False]),
            96,
            N + 1,
            args[2],
            (1, 4, 16),
        )
        relay_inputs = fm.relay_inputs(owner, args)
        ref_relay = relay_pad.decode_relay_op(owner.commit_op, 50).__wrapped__(
            *relay_inputs
        )
        ref_start = select_step_rows_packed.__wrapped__(*step_args)
        kept, shares = relay_pad.share_step_args(relay_inputs, step_args)
        assert shares == "3=7,8=1,9=3", shares
        op = relay_pad.relay_step_rows_op(owner.commit_op, 50)
        got = op.__wrapped__(kept, shares, step_args)
        ref = torch.utils._pytree.tree_leaves((ref_relay, ref_start))
        out = torch.utils._pytree.tree_leaves(got)
        assert len(ref) == len(out)
        for a, b in zip(ref, out):
            assert a.dtype == b.dtype and torch.equal(a, b)
        # Unshared (distinct tensors): the same values.
        kept2, shares2 = relay_pad.share_step_args(
            tuple(
                t.clone() if isinstance(t, torch.Tensor) else t for t in relay_inputs
            ),
            step_args,
        )
        assert shares2 == ""
        out2 = torch.utils._pytree.tree_leaves(op.__wrapped__(kept2, "", step_args))
        for a, b in zip(ref, out2):
            assert torch.equal(a, b)


def test_a_host_tensor_never_reaches_the_merged_op():
    """On a device relay (meta stands in for the TPU) the hold and the merged
    launch reject a host tensor before any op runs."""
    fm = _map("meta")
    hasher = _Hasher()
    owner = _owner(hasher, [])
    host = torch.zeros((BUCKET,), dtype=torch.int64)
    dev = host.to("meta")
    with pytest.raises(ValueError, match="host tensor"):
        fm.defer_decode_step(owner, owner.commit_op, 50, (dev,) * 6 + (host,))
    assert fm.held() is None
    fm.defer_decode_step(owner, owner.commit_op, 50, (dev,) * 7)
    calls = []

    def op(*args):
        calls.append(args)
        raise AssertionError("ran")

    with pytest.raises(ValueError, match="host tensor"):
        fm.step_start_with_held(op, ((dev, dev), "", (host, dev)))
    assert calls == []


def test_worker_step_start_rejects_a_host_tensor_before_either_path():
    """The busy step-start with a held relay rejects a host step-start input
    before the merged op and before the unwarmed fallback (frozen, empty warm
    set); the relay stays held."""
    fm = _map("meta")
    owner = _owner(_Hasher(), [])
    dev = torch.zeros((BUCKET,), dtype=torch.int64, device="meta")
    fm.defer_decode_step(owner, owner.commit_op, 50, (dev,) * 7)
    w = object.__new__(bsw.TpuBlockSpecWorker)
    w._relay_at_step_start = True
    w._relay_step_frozen, w._relay_step_warm = True, set()
    w._step_start_ring = False
    w.num_verify_rows, w._mask_token_id, w._draft_block_width = N + 1, 96, N + 1
    plain = []
    w._select_step_start_rows = lambda *a, **k: plain.append(a)
    with patch.object(relay_pad, "served_map", lambda: fm):
        with pytest.raises(ValueError, match="host tensor"):
            w._select_busy_step_start_rows(
                torch.zeros((BUCKET, 2 * N + 3), dtype=torch.int64),  # host
                dev,
                bonus_tokens=dev,
                live_mask=dev,
                req_pool_indices=dev,
            )
    assert plain == [] and fm.held() is not None


# --- engagement -----------------------------------------------------------------------


def _lines(caplog, site):
    return [r.getMessage() for r in caplog.records if f"site={site}" in r.getMessage()]


@pytest.mark.parametrize(
    "relay,step_start,why",
    [(False, True, "relay_pad_off"), (True, False, "step_start_rows_off")],
)
def test_needs_relay_pad_and_step_start_rows(caplog, relay, step_start, why):
    w = object.__new__(bsw.TpuBlockSpecWorker)
    w._relay_pad, w._step_start_rows = relay, step_start
    bsw._RELAY_AT_STEP_START_LOGGED.clear()
    with caplog.at_level(logging.INFO):
        with tpu_envs.SGLANG_TPU_DSV41_RELAY_AT_STEP_START.override(True):
            assert not bsw._relay_at_step_start_decision(w)
        with tpu_envs.SGLANG_TPU_DSV41_RELAY_AT_STEP_START.override(False):
            assert not bsw._relay_at_step_start_decision(w)
    assert _lines(caplog, "relay_at_step_start") == [
        f"[dsv41] site=relay_at_step_start used=False why={why}"
    ]


# --- B': SGLANG_TPU_DP_DEVICE_COUNTS_CACHE ----------------------------------------------
#
# Through compiled_forward_shim._pad_forward_batch_inputs (the shim's padding
# entry; FUSED_DP_COUNTS on, as in the c4 set): a spec forward already at its
# bucket (draft / verify) has nothing to pad, so its padding program held only
# the two DP-count fills (the tt_jit_full slots). With the cache the
# counts are cached uploads: no fill, nothing deferred, no submit call.


class _OpCount(torch.overrides.TorchFunctionMode):
    def __init__(self):
        super().__init__()
        self.ops = collections.Counter()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = getattr(func, "__name__", str(func))
        if name == "full" and kwargs.get("device") is not None:
            self.ops["device_full"] += 1
        elif name in ("pad", "cat", "index_copy", "zeros"):
            self.ops[name] += 1
        return func(*args, **kwargs)


def _shim_pad(mode, *, cache, **kw):
    from sglang_tpu.compilation import compiled_forward_shim as shim

    real_b, width = kw.get("real_b", 4), kw.get("width", 4)
    pad = (real_b * width, real_b, real_b * width, real_b)  # at the bucket
    with patch.object(shim, "_dp_attn_compute_padding", return_value=pad):
        return _shim_pad_raw(mode, cache=cache, **kw)


def _shim_pad_raw(mode, *, cache, fused=True, dp=8, real_b=4, width=4):
    from test_compiled_forward_shim import _bucketer, _forward_batch

    from sglang.srt.layers.dp_attention import DpPaddingMode
    from sglang_tpu.compilation import compiled_forward_shim as shim

    fb = _forward_batch(real_b * width, real_b, mode=mode)
    fb.spec_info = SimpleNamespace(num_tokens_per_req=width, hidden_states=None)
    fb.dp_padding_mode = DpPaddingMode.MAX_LEN
    fb.global_num_tokens_cpu = [real_b * width] * dp
    fb.global_num_tokens_gpu = None
    fb.global_num_tokens_for_logprob_cpu = [real_b * width] * dp
    fb.global_num_tokens_for_logprob_gpu = None
    fb.is_prefill_only = False
    calls = []

    class Region:
        def __init__(self, enabled=True):
            self.enabled = enabled

        def __enter__(self):
            return self.enabled and fused

        def __exit__(self, *exc):
            return False

    counter = _OpCount()
    with (
        tpu_envs.SGLANG_TPU_FUSED_DP_COUNTS.override(True),
        tpu_envs.SGLANG_TPU_DP_DEVICE_COUNTS_CACHE.override(cache),
        patch(
            "sglang.srt.layers.dp_attention.is_dp_attention_enabled",
            return_value=True,
        ),
        patch.object(shim, "fused_eager_ops", Region),
        patch.object(shim, "submit", lambda t: calls.append(("submit", len(t)))),
    ):
        with counter:
            pad_t, pad_b = shim._dp_attn_compute_padding()[:2]
            shim._pad_forward_batch_inputs(
                fb, _bucketer("Token", [pad_t]), _bucketer("Bs", [pad_b])
            )
    return fb, counter.ops, calls


@pytest.mark.parametrize("mode", ["target_verify", "decode"])
def test_dp_counts_cache_values_identical_and_no_fill(mode):
    from sglang_tpu.compilation import compiled_forward_shim as shim

    shim._DEVICE_COUNTS.clear()
    off, off_ops, off_calls = _shim_pad(mode, cache=False)
    on, on_ops, on_calls = _shim_pad(mode, cache=True)
    for field in ("global_num_tokens_gpu", "global_num_tokens_for_logprob_gpu"):
        a, b = getattr(off, field), getattr(on, field)
        assert a.dtype == b.dtype == torch.int64 and a.shape == b.shape
        assert torch.equal(a, b), field
    # Two graph inputs, never one shared tensor (tracer alias guard).
    assert on.global_num_tokens_gpu is not on.global_num_tokens_for_logprob_gpu
    # Off: the padding program's only device ops are the two fills; on: none.
    assert off_ops == collections.Counter({"device_full": 2}), off_ops
    assert on_ops == collections.Counter(), on_ops
    # The region submits the same field set either way (the counts are
    # buffers with the cache: nothing for them to launch).
    assert off_calls == on_calls == [("submit", off_calls[0][1])]


def test_dp_counts_cache_reuses_per_bucket_and_replaces_a_written_tensor():
    from sglang_tpu.compilation import compiled_forward_shim as shim

    shim._DEVICE_COUNTS.clear()
    first, _, _ = _shim_pad("target_verify", cache=True)
    again, _, _ = _shim_pad("target_verify", cache=True)
    assert again.global_num_tokens_gpu is first.global_num_tokens_gpu
    assert (
        again.global_num_tokens_for_logprob_gpu
        is first.global_num_tokens_for_logprob_gpu
    )
    other, _, _ = _shim_pad("target_verify", cache=True, real_b=2)
    assert other.global_num_tokens_gpu is not first.global_num_tokens_gpu
    assert other.global_num_tokens_gpu.tolist() == [8] * 8
    # Written in place (as prepare_mlp_sync_batch writes its own count tensors):
    # never handed out again.
    first.global_num_tokens_gpu.fill_(3)
    fresh, _, _ = _shim_pad("target_verify", cache=True)
    assert fresh.global_num_tokens_gpu is not first.global_num_tokens_gpu
    assert fresh.global_num_tokens_gpu.tolist() == [16] * 8


def test_dp_counts_cache_below_bucket_still_pads_with_the_same_counts():
    """A forward below its bucket keeps its padding ops; only the fills go."""
    from sglang_tpu.compilation import compiled_forward_shim as shim

    shim._DEVICE_COUNTS.clear()
    kw = dict(real_b=3, width=4)
    with patch.object(shim, "_dp_attn_compute_padding", return_value=(16, 4, 12, 3)):
        off, off_ops, _ = _shim_pad_raw("decode", cache=False, **kw)
        on, on_ops, _ = _shim_pad_raw("decode", cache=True, **kw)
    assert off_ops["device_full"] == 2 and on_ops["device_full"] == 0
    assert off_ops - collections.Counter({"device_full": 2}) == on_ops
    for field in ("global_num_tokens_gpu", "global_num_tokens_for_logprob_gpu"):
        assert torch.equal(getattr(off, field), getattr(on, field))
    for field in ("input_ids", "positions", "out_cache_loc", "seq_lens"):
        assert torch.equal(getattr(off, field), getattr(on, field)), field


def test_dp_counts_cache_holds_across_forwards_and_inference_mode():
    """Draft then verify preparations share the bucket's tensors, unwritten;
    a cold miss, a hit and a miss after eviction all work under inference mode
    (the cached tensor keeps a version counter)."""
    from sglang_tpu.compilation import compiled_forward_shim as shim

    shim._DEVICE_COUNTS.clear()
    with torch.inference_mode():
        a, _, _ = _shim_pad("target_verify", cache=True)  # cold miss
        versions = (
            a.global_num_tokens_gpu._version,
            a.global_num_tokens_for_logprob_gpu._version,
        )
        b, _, _ = _shim_pad("target_verify", cache=True)  # hit
        assert b.global_num_tokens_gpu is a.global_num_tokens_gpu
        shim._DEVICE_COUNTS.clear()  # eviction
        c, _, _ = _shim_pad("target_verify", cache=True)
    assert c.global_num_tokens_gpu is not a.global_num_tokens_gpu
    assert torch.equal(c.global_num_tokens_gpu, a.global_num_tokens_gpu)
    assert (
        a.global_num_tokens_gpu._version,
        a.global_num_tokens_for_logprob_gpu._version,
    ) == versions
    assert a.global_num_tokens_gpu.tolist() == [16] * 8


def test_dp_counts_cache_replaces_a_tensor_written_inside_inference_mode():
    """A cached count tensor written in place inside torch.inference_mode()
    (a normal tensor: its version still moves) is replaced on the next forward."""
    from sglang_tpu.compilation import compiled_forward_shim as shim

    shim._DEVICE_COUNTS.clear()
    first, _, _ = _shim_pad("target_verify", cache=True)
    with torch.inference_mode():
        first.global_num_tokens_gpu.fill_(3)
        first.global_num_tokens_for_logprob_gpu[0] = 5
        again, _, _ = _shim_pad("target_verify", cache=True)
    for field in ("global_num_tokens_gpu", "global_num_tokens_for_logprob_gpu"):
        assert getattr(again, field) is not getattr(first, field), field
        assert getattr(again, field).tolist() == [16] * 8, field


def test_dp_counts_cache_evicts_one_least_recent_entry():
    from sglang_tpu.compilation import compiled_forward_shim as shim

    shim._DEVICE_COUNTS.clear()
    with patch.object(shim, "_MAX_DEVICE_COUNTS", 3):
        a = shim._cached_device_counts("tokens", 8, 1, "cpu")
        shim._cached_device_counts("tokens", 8, 2, "cpu")
        shim._cached_device_counts("tokens", 8, 3, "cpu")
        assert shim._cached_device_counts("tokens", 8, 1, "cpu") is a  # now recent
        shim._cached_device_counts("tokens", 8, 4, "cpu")  # evicts count 2 only
        keys = [k[2] for k in shim._DEVICE_COUNTS]
        assert keys == [3, 1, 4], keys
        assert shim._cached_device_counts("tokens", 8, 1, "cpu") is a


def test_dp_counts_cache_flag_off_is_inert_and_logs_once(caplog):
    from sglang_tpu.compilation import compiled_forward_shim as shim

    shim._DEVICE_COUNTS.clear()
    shim._DEVICE_COUNTS_LOGGED.clear()
    with caplog.at_level(logging.INFO):
        _shim_pad("target_verify", cache=False)
        assert not shim._DEVICE_COUNTS
        _shim_pad("target_verify", cache=True)
        _shim_pad("decode", cache=True)
    assert [
        r.getMessage()
        for r in caplog.records
        if "site=dp_device_counts_cache" in r.getMessage()
    ] == ["[TPU] site=dp_device_counts_cache used=True"]


# --- C': SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS -----------------------------------------
#
# Backend side, through the real DSV4.1 attention backends of
# test_dsv41_row_plan_memo (draft and verify forwards built from the real
# select_verify_rows / build_draft_block_inputs, the row-layout cache, the slot
# tables, the device-row plan memo on and off): a worker-made offer (_row_fields_tensors
# on the predicted layout) is taken only for the very same inputs; any mismatch
# (other positions tensor, other layout string, a written buffer) falls back
# to the row op. Metadata bitwise equal in every arm; the op calls drop by the
# offers taken.


def _replay_offers(events, memo, mode, seed=0):
    import test_dsv41_row_plan_memo as SB

    from sglang_tpu.compilation import slot_metadata
    from sglang_tpu.models.deepseek_v41 import attention_backend as ab

    SB._reset()
    ab._STEP_START_ROW_FIELDS_LOGGED.clear()
    pool = SB.Pool(seed)
    draft_be, target_be = SB._backend(pool, True), SB._backend(pool, False)
    metas, offered, taken = [], 0, []
    flags = dict(
        SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS=mode != "flag_off",
        SGLANG_TPU_DSV41_STEP_START_ROWS=True,
    )
    take = ab._take_row_fields_offer

    def counted_take(*args):
        out = take(*args)
        taken.append(out is not None)
        return out

    with (
        SB._flags(memo, **flags),
        SB._recording() as rec,
        patch.object(ab, "_take_row_fields_offer", counted_take),
    ):
        for e in events:
            kind = e[0]
            if kind == "admit":
                pool.admit(e[1], e[2])
            elif kind == "retract":
                pool.retract(e[1])
            elif kind == "reuse":
                old = pool.r2t[e[1]].clone()
                pool.retract(e[1])
                pool.admit(e[1], e[2], same_pages_as=old if e[3] else None)
            elif kind == "advance":
                pool.advance(e[1], e[2])
            elif kind == "idle":
                metas.extend(SB._idle(draft_be, target_be, e[1]))
            elif kind == "step":
                slots = e[1]
                host = torch.tensor(slots, dtype=torch.int64)
                bound = SB._bound(pool, slots)
                for be in (draft_be, target_be):
                    slot_metadata.prepare(be, host, kv_len_bound=bound)
                dfb = SB._spec_batch(pool, slots, SB.DRAFT_W, draft=True)
                vfb = SB._spec_batch(pool, slots, SB.VERIFY_W, draft=False)
                for be, fb in ((draft_be, dfb), (target_be, vfb)):
                    pred = (
                        ab.predict_row_fields(be, fb.positions.shape[0])
                        if mode not in (None, "flag_off")
                        else None
                    )
                    if pred is None:
                        continue
                    buffers, layout = pred
                    # As the merged op computes them (fresh buffers, as on TPU).
                    out = tree_map(
                        lambda t: t.clone() if isinstance(t, torch.Tensor) else t,
                        ab._row_fields_tensors(
                            fb.positions, fb.out_cache_loc, buffers, layout
                        ),
                    )
                    pos = (
                        fb.positions.clone()
                        if mode == "other_positions"
                        else fb.positions
                    )
                    lay = layout + ";x=0" if mode == "other_layout" else layout
                    ab.offer_row_fields(be, pos, fb.out_cache_loc, buffers, lay, out)
                    offered += 1
                    if mode == "written":
                        buffers[0].add_(0)  # an in-place write (version moves)
                    if mode == "written_positions":
                        fb.positions.add_(0)
                draft_be.init_forward_metadata(dfb)
                metas.append(draft_be.forward_metadata)
                slot_metadata.prepare(target_be, host, reuse=True, kv_len_bound=bound)
                target_be.init_forward_metadata(vfb)
                metas.append(target_be.forward_metadata)
    return metas, rec.keys, (offered, sum(taken))


@pytest.mark.parametrize("memo", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_offers_taken_exactly_and_every_mismatch_falls_back(memo, seed):
    import test_dsv41_row_plan_memo as SB

    events = SB._events(seed)
    base, base_keys, _ = _replay_offers(events, memo, None, seed)
    off, off_keys, _ = _replay_offers(events, memo, "flag_off", seed)
    assert len(base) == len(off) and base_keys == off_keys
    on, on_keys, (offered, taken) = _replay_offers(events, memo, "offer", seed)
    # Steady forwards take the prediction; a forward whose layout changed (new
    # slots, a page boundary, the memo's rebuilt upload) does not.
    assert taken > 20 and taken > offered // 2, (offered, taken)
    for i, (a, b) in enumerate(zip(base, on)):
        SB._assert_same(a, b, where=f"forward {i}")
    # Each offer taken is one row op call fewer; the rest launch as before.
    assert len(on_keys) == len(base_keys) - taken, (len(on_keys), len(base_keys))
    assert set(on_keys) <= set(base_keys)
    for mode in ("other_positions", "other_layout", "written", "written_positions"):
        got, keys, (n, mode_taken) = _replay_offers(events, memo, mode, seed)
        assert n > 20 and mode_taken == 0, (mode, n, mode_taken)
        for i, (a, b) in enumerate(zip(base, got)):
            SB._assert_same(a, b, where=f"{mode} forward {i}")
        # No offer taken: the row op ran for every forward, as without offers.
        assert keys == base_keys, mode


def test_backend_flag_off_records_and_takes_nothing():
    import test_dsv41_row_plan_memo as SB

    from sglang_tpu.models.deepseek_v41 import attention_backend as ab

    events = SB._events(0, steps=20)
    SB._reset()
    pool = SB.Pool(0)
    be = SB._backend(pool, True)
    be.__dict__["_row_fields_offer"] = "sentinel"
    flag_off = dict(SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS=False)
    with SB._flags(False, **flag_off), SB._recording():
        for e in events:
            if e[0] == "admit":
                pool.admit(e[1], e[2])
            elif e[0] == "step":
                be.init_forward_metadata(
                    SB._spec_batch(pool, e[1], SB.DRAFT_W, draft=True)
                )
    assert "_row_fields_state" not in be.__dict__
    assert be.__dict__["_row_fields_offer"] == "sentinel"
    assert ab._ROW_FIELDS_OWNER[0] is None


# Worker side, in the c4 world: stand-in draft / verify backends whose metadata
# build calls the real attention_backend._row_fields (offer or row op, recording
# the served layout) on a packed per-(bucket, slots) layout upload (a fresh
# upload whenever the slots change, as the row-layout cache gives; idle steps
# use cached leaves and launch no row op). The world's warmup records each
# bucket's forms (as the precompile's dummy forwards do), then the worker warms
# step_start_fields_op and freezes.

_FIELDS_OP = "step_rows_fields_packed"
_ROW_OP = "_row_fields_tensors"


def _layout(world, be, pbs, slots, width, ring, ratios):
    from sglang_tpu.models.deepseek_v41 import attention_backend as ab

    cache = world.__dict__.setdefault("row_layouts", {})
    key = (id(be), pbs, tuple(slots), width)
    if key not in cache:
        n = pbs * width
        live = sum(1 for s in slots if s)
        host_rows = [r for r in range(live) for _ in range(width)] + [-1] * (
            n - live * width
        )
        qsl = [min(i, live) * width for i in range(pbs + 1)]
        values = qsl + [0] * pbs + host_rows + list(slots)
        with world.census.paused():
            pack = torch.tensor(values, dtype=torch.int32)
        pack = world.census.mark(pack.clone())
        sizes = (("query_start_loc", pbs + 1), ("swa_minimum", pbs))
        sizes += (("host_rows", n), ("req_pool_indices", pbs))
        dev, at = {}, 0
        for name, size in sizes:
            dev[name] = pack[at : at + size]
            at += size
        with world.census.paused():
            cache[key] = ab._lift_layout(dev, ring_columns=ring, ratios=ratios)
    return cache[key]


def _backend_rows(world, kind, positions, loc, slots, pbs, width):
    from sglang_tpu.models.deepseek_v41 import attention_backend as ab

    w = world.worker
    be = (
        w._draft_runner.attn_backend
        if kind == "draft"
        else w.target_worker.model_runner.attn_backend
    )
    ring, ratios = (0, ()) if kind == "draft" else (8, (4,))
    buffers, layout = _layout(world, be, pbs, slots, width, ring, ratios)
    prior, ab._ROW_FIELDS_OWNER[0] = ab._ROW_FIELDS_OWNER[0], be
    try:
        out = ab._row_fields(positions, loc, buffers, layout)
    finally:
        ab._ROW_FIELDS_OWNER[0] = prior
        be.__dict__.pop("_row_fields_offer", None)
    with world.census.paused():
        world.log.append(
            (
                f"{kind}_rows",
                world.census.step,
                [None if t is None else t.tolist() for t in tree_flatten(out)[0]],
            )
        )


@functools.cache
def _fields_pair(int32: bool, relay: bool):
    """Both arms with the stand-in backends; RELAY_AT_STEP_START alike in both."""
    base = dict(relay_at_step_start=relay)
    return (
        _run(int32=int32, fields=True, **base),
        _run(int32=int32, fields=True, row_fields=True, **base),
    )


FIELDS_CASES = [(False, False), (True, False), (True, True)]  # (int32, relay)


@pytest.mark.parametrize("int32,relay", FIELDS_CASES)
def test_row_fields_outputs_identical(int32, relay):
    """Tokens, accept lengths, KV writes, verify / draft inputs, Engram history,
    relay buffers and both forwards' row fields: identical at every step."""
    off, on = _fields_pair(int32, relay)
    kinds = collections.Counter(e[0] for e in off.world.log)
    assert kinds["draft_rows"] > 80 and kinds["verify_rows"] > 80, kinds
    assert off.world.log == on.world.log
    for step, (a, b) in enumerate(zip(off.snaps, on.snaps)):
        for x, y in zip(a, b):
            assert torch.equal(x, y), step


@pytest.mark.parametrize("int32,relay", FIELDS_CASES)
def test_row_fields_census_merged_steps_minus_two_rest_unchanged(int32, relay):
    """A step whose step-start op took both row fields: the two row ops are
    gone (-2); every other step (a fresh layout falls back) is unchanged."""
    off, on = _fields_pair(int32, relay)
    merged, both_taken = 0, 0
    for step, n_off, n_on, extra, missing in _census(off, on):
        if extra.get(_FIELDS_OP):
            merged += 1
            # The row ops whose offer was taken are gone; a stale prediction
            # (the layout changed this step) is not taken: its row op runs.
            taken = missing.get(_ROW_OP, 0)
            assert n_on == n_off - taken, (step, n_off, n_on)
            assert extra == collections.Counter({_FIELDS_OP: 1}), (step, extra)
            replaced = missing - collections.Counter({_ROW_OP: taken})
            # The step-start op it replaces (with A, the relay + step-start op
            # when a relay was held).
            options = [{"select_step_rows_packed": 1}] + (
                [{MERGED: 1}] if relay else []
            )
            assert dict(replaced) in options, (step, missing)
            both_taken += taken == 2
        else:
            assert n_on == n_off and not extra and not missing, (step, extra, missing)
    assert merged == _count(on.census, _FIELDS_OP)
    # Steady steps (the layout repeats) take both: -2 launches each.
    assert both_taken > 50 and both_taken >= merged - 15, (merged, both_taken)


@pytest.mark.parametrize("int32,relay", FIELDS_CASES)
def test_row_fields_no_serving_specialization_unwarmed(int32, relay):
    _, on = _fields_pair(int32, relay)
    served = {
        key
        for step, phase, kind, name, key, site in on.census.events
        if kind == "compiled"
        and name == _FIELDS_OP
        and step is not None
        and phase != "warmup"
    }
    assert served and not served - on.census.warm.get(_FIELDS_OP, set())
    w = on.world.worker
    assert w._step_fields_frozen and w._step_fields_warm


def test_row_fields_unwarmed_key_keeps_the_row_ops():
    off = _fields_pair(True, False)[0]
    with patch.object(
        bsw.TpuBlockSpecWorker, "_warmup_step_start_row_fields", lambda self: None
    ):
        on = _run(int32=True, fields=True, row_fields=True)
    assert off.world.log == on.world.log
    assert _count(on.census, _FIELDS_OP) == 0
    assert _count(on.census, _ROW_OP) == _count(off.census, _ROW_OP)


def test_row_fields_flag_off_step_start_untouched():
    """Flags off: no prediction, no merge-path preparation."""
    w = object.__new__(bsw.TpuBlockSpecWorker)
    w._relay_at_step_start = False
    w._step_start_row_fields = False
    w._step_start_ring = False
    w.num_verify_rows, w._mask_token_id, w._draft_block_width = N + 1, 96, N + 1
    calls = []
    t = torch.zeros((BUCKET,), dtype=torch.int64)
    with (
        patch.object(bsw, "select_step_rows_packed", lambda *a: calls.append(a)),
        patch.object(
            bsw.TpuBlockSpecWorker,
            "_predicted_step_row_fields",
            lambda *a: pytest.fail("prediction with the flag off"),
        ),
    ):
        w._select_busy_step_start_rows(
            t, t, bonus_tokens=t, live_mask=t, req_pool_indices=t
        )
    assert len(calls) == 1


def test_row_fields_engagement_lines(caplog):
    from sglang_tpu.models.deepseek_v41 import attention_backend as ab

    ab._STEP_START_ROW_FIELDS_LOGGED.clear()
    with caplog.at_level(logging.INFO):
        _run(int32=True, fields=True, row_fields=True)
    lines = _lines(caplog, "step_start_row_fields")
    assert lines[0] == "[dsv41] site=step_start_row_fields used=True why=block_worker"
    assert "[dsv41] site=step_start_row_fields used=True why=warmed=4" in lines
    assert (
        "[dsv41] site=step_start_row_fields used=True why=step_start relay=False"
        in lines
    )
    assert "[dsv41] site=step_start_row_fields offer_taken=True" in lines


def test_row_fields_decision(caplog):
    w = object.__new__(bsw.TpuBlockSpecWorker)
    w._step_start_rows = False
    bsw._STEP_START_ROW_FIELDS_LOGGED.clear()
    with (
        caplog.at_level(logging.INFO),
        tpu_envs.SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS.override(True),
    ):
        assert not bsw._step_start_row_fields_decision(w)
    assert _lines(caplog, "step_start_row_fields") == [
        "[dsv41] site=step_start_row_fields used=False why=step_start_rows_off"
    ]


def test_row_fields_merged_op_rejects_a_host_buffer():
    """A host tensor among the predicted buffers never reaches the merged op."""
    w = object.__new__(bsw.TpuBlockSpecWorker)
    w.device = "meta"
    w._step_fields_frozen, w._step_fields_warm = False, set()
    dev = torch.zeros((BUCKET,), dtype=torch.int64, device="meta")
    ran = []
    with patch.object(
        bsw.TpuBlockSpecWorker,
        "_step_start_fields_args",
        lambda self, relay, held, step_args, fields: (
            lambda *a: ran.append(a),
            "k",
            (None, "", step_args, *fields),
        ),
    ):
        with pytest.raises(ValueError, match="host tensor"):
            w._step_start_with_fields(
                None, None, (dev,), (((torch.zeros(3),), "l"), ((dev,), "l"))
            )
    assert ran == []


@pytest.mark.parametrize("missing", ["SGLANG_TPU_DSV41_STEP_START_ROWS"])
def test_backend_flag_needs_its_consumers(missing):
    """The backend flag without STEP_START_ROWS (no step would make offers)
    records nothing: no buffers pinned."""
    import test_dsv41_row_plan_memo as SB

    SB._reset()
    pool = SB.Pool(0)
    pool.admit(3, 300)
    be = SB._backend(pool, True)
    flags = {
        "SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS": True,
        "SGLANG_TPU_DSV41_STEP_START_ROWS": True,
        missing: False,
    }
    with SB._flags(False, **flags), SB._recording():
        be.init_forward_metadata(SB._spec_batch(pool, [3], SB.DRAFT_W, draft=True))
    assert "_row_fields_state" not in be.__dict__


def test_inference_tensors_decline_the_offer_and_never_crash():
    """Inference tensors (made under torch.inference_mode) have no version
    counter: an offer over them is declined (the row op runs, metadata bitwise
    equal to no offer), buffers uploaded in inference mode are never predicted,
    and nothing raises."""
    import test_dsv41_row_plan_memo as SB

    from sglang_tpu.models.deepseek_v41 import attention_backend as ab

    def run(offer):
        SB._reset()
        pool = SB.Pool(0)
        pool.admit(3, 300)
        pool.admit(5, 700)
        be = SB._backend(pool, True)
        flags = dict(
            SGLANG_TPU_DSV41_STEP_START_ROW_FIELDS=True,
            SGLANG_TPU_DSV41_STEP_START_ROWS=True,
        )
        metas = []
        with SB._flags(False, **flags), SB._recording() as rec:
            first = SB._spec_batch(pool, [3, 5], SB.DRAFT_W, draft=True)
            be.init_forward_metadata(first)  # records normal buffers
            metas.append(be.forward_metadata)
            pred = ab.predict_row_fields(be, first.positions.shape[0])
            assert pred is not None
            with torch.inference_mode():
                fb = SB._spec_batch(pool, [3, 5], SB.DRAFT_W, draft=True)
                assert fb.positions.is_inference()
                if offer:
                    out = ab._row_fields_tensors(fb.positions, fb.out_cache_loc, *pred)
                    assert not ab.offer_row_fields(
                        be, fb.positions, fb.out_cache_loc, *pred, out
                    )
                calls = len(rec.keys)
                be.init_forward_metadata(fb)
                assert len(rec.keys) == calls + 1  # the row op ran
                metas.append(be.forward_metadata)
                # A fresh layout uploaded in inference mode: not predicted.
                pool.admit(7, 900)
                fb2 = SB._spec_batch(pool, [3, 5, 7, 0], SB.DRAFT_W, draft=True)
                be.init_forward_metadata(fb2)
                metas.append(be.forward_metadata)
                assert ab.predict_row_fields(be, fb2.positions.shape[0]) is None
        return metas

    base, got = run(False), run(True)
    for i, (a, b) in enumerate(zip(base, got)):
        SB._assert_same(a, b, where=f"forward {i}")


@pytest.mark.parametrize(
    "relay_pad,warmed,waits",
    [(False, False, False), (True, False, True), (False, True, True)],
)
def test_block_warmup_baseline_waits_for_the_merged_warmups(relay_pad, warmed, waits):
    """The recompilation baseline waits for the async compiled-op warmups when
    relay pad or STEP_START_ROW_FIELDS warmed any."""
    w = object.__new__(bsw.TpuBlockSpecWorker)
    w._relay_pad = relay_pad
    w._step_fields_warmed = warmed
    calls = []
    with (
        patch.object(
            bsw.TpuBlockSpecWorker,
            "_snapshot_warm_baseline",
            staticmethod(lambda: calls.append("wait")),
        ),
        patch.object(
            bsw, "snapshot_recompilation_baseline", lambda: calls.append("now")
        ),
    ):
        w._snapshot_block_warmups()
    assert calls == (["wait"] if waits else ["now"])


# --- SGLANG_TPU_DSV41_STEP_START_IN_DRAFT decision -------------------------------


def _in_draft_worker(step_start=True, fields=True):
    w = object.__new__(bsw.TpuBlockSpecWorker)
    w._step_start_rows = step_start
    w._step_start_row_fields = fields
    return w


_IN_DRAFT_ON = dict(
    device_rows=True,
    tracer="direct",
    attn_dp=1,
    backend=True,
    window=False,
)


@pytest.mark.parametrize(
    "worker_kw,env_kw,why",
    [
        ({}, {}, "block_worker"),
        ({"step_start": False}, {}, "step_start_rows_off"),
        ({"fields": False}, {}, "step_start_row_fields_off"),
        ({}, {"device_rows": False}, "spec_device_rows_off"),
        ({}, {"tracer": "dynamo"}, "tracer=dynamo"),
        ({}, {"attn_dp": 8}, "attn_dp_size=8"),
        ({}, {"backend": False}, "backend_imported_flag_off"),
        ({}, {"window": True}, "request_window_without_verify_swa_ring"),
    ],
)
def test_step_start_in_draft_decision(caplog, worker_kw, env_kw, why):
    """Rank-identical inputs only (flags + tracer); each outcome logged once."""
    env = {**_IN_DRAFT_ON, **env_kw}
    w = _in_draft_worker(**worker_kw)
    bsw._STEP_START_IN_DRAFT_LOGGED.clear()
    with (
        caplog.at_level(logging.INFO),
        tpu_envs.SGLANG_TPU_DSV41_STEP_START_IN_DRAFT.override(True),
        tpu_envs.SGLANG_TPU_SPEC_DEVICE_ROWS.override(env["device_rows"]),
        patch.object(bsw, "_compile_tracer", lambda: env["tracer"]),
        patch.object(bsw, "_attn_dp_size", lambda: env["attn_dp"]),
        patch.object(bsw, "_backend_carries_step_start", lambda: env["backend"]),
        patch.object(bsw, "_window_build", lambda w: env["window"]),
    ):
        used = bsw._step_start_in_draft_decision(w)
        bsw._step_start_in_draft_decision(w)  # logged once
    assert used is (why == "block_worker")
    assert _lines(caplog, "step_start_in_draft") == [
        f"[dsv41] site=step_start_in_draft used={used} why={why}"
    ]


def test_step_start_in_draft_off_logs_nothing(caplog):
    bsw._STEP_START_IN_DRAFT_LOGGED.clear()
    with (
        caplog.at_level(logging.INFO),
        tpu_envs.SGLANG_TPU_DSV41_STEP_START_IN_DRAFT.override(False),
    ):
        assert not bsw._step_start_in_draft_decision(_in_draft_worker())
    assert _lines(caplog, "step_start_in_draft") == []


def test_step_start_in_draft_support_is_not_inherited():
    class Sub(bsw.TpuBlockSpecWorker):
        pass

    w = object.__new__(Sub)
    w._step_start_rows = w._step_start_row_fields = True
    bsw._STEP_START_IN_DRAFT_LOGGED.clear()
    with (
        tpu_envs.SGLANG_TPU_DSV41_STEP_START_IN_DRAFT.override(True),
        tpu_envs.SGLANG_TPU_SPEC_DEVICE_ROWS.override(True),
        patch.object(bsw, "_compile_tracer", lambda: "direct"),
        patch.object(bsw, "_attn_dp_size", lambda: 1),
        patch.object(bsw, "_backend_carries_step_start", lambda: True),
        patch.object(bsw, "_window_build", lambda w: False),
    ):
        assert not bsw._step_start_in_draft_decision(w)


@pytest.mark.parametrize(
    "ring,draft_window,target_window,want",
    [
        (False, None, None, False),
        (False, "W", None, True),
        (False, None, "W", True),
        (True, "W", "W", False),
    ],
)
def test_step_start_in_draft_window_build(ring, draft_window, target_window, want):
    """A request window without VERIFY_SWA_RING sends TARGET_VERIFY forwards to the
    traced window build, which a carried draft cannot take."""
    w = _in_draft_worker()
    w._draft_runner = SimpleNamespace(
        attn_backend=SimpleNamespace(request_window=draft_window)
    )
    w._target_worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            attn_backend=SimpleNamespace(request_window=target_window)
        )
    )
    with tpu_envs.SGLANG_TPU_DSV41_VERIFY_SWA_RING.override(ring):
        assert bsw._window_build(w) is want


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
