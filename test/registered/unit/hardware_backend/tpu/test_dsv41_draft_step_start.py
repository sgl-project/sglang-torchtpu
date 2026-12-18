"""SGLANG_TPU_DSV41_STEP_START_IN_DRAFT, on CPU: the step-start carry
round-trips as a pytree (tensors as leaves, the rest static), its specialization key
tells apart every carry that traces differently, and the in-trace expansion runs
the separate step-start op's own bodies in its order on the carried values."""

import logging
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch.utils import _pytree as pytree

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.models.deepseek_v41 import draft_step_start as dss

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _commit(*a):
    return a


def _carry(held=True, layout="L1", rows=4, num_rows=3, shares="0=1"):
    t = lambda *s: torch.zeros(s, dtype=torch.int32)  # noqa: E731
    step_args = (
        t(rows, 7),
        t(rows),
        num_rows,
        t(rows),
        t(rows),
        9,
        4,
        t(rows),
        (1, 2, 3),
    )
    relay_args = (t(rows, 5), t(rows), (t(rows), 7)) if held else None
    return dss.StepStartCarry(
        relay_args=relay_args,
        relay_key=(_commit, 2) if held else None,
        shares=shares if held else "",
        step_args=step_args,
        draft_buffers=(t(rows * 4), t(rows * 4, 2)),
        draft_layout=layout,
    )


def test_pytree_round_trip_keeps_values_and_statics():
    carry = _carry()
    leaves, spec = pytree.tree_flatten(carry)
    assert all(isinstance(x, torch.Tensor) for x in leaves)
    back = pytree.tree_unflatten(leaves, spec)
    assert back.held and back.layout == "L1" and back.shares == "0=1"
    s0, s1 = carry.step_args(), back.step_args()
    assert [type(a) for a in s0] == [type(a) for a in s1]
    assert s1[2] == 3 and s1[5] == 9 and s1[6] == 4 and s1[8] == (1, 2, 3)
    assert all(a is b for a, b in zip(s0, s1) if isinstance(a, torch.Tensor))
    r = back.relay_args()
    assert isinstance(r[2], tuple) and r[2][1] == 7


def test_no_relay_carry():
    carry = _carry(held=False)
    assert not carry.held and carry.relay_args() is None
    back = pytree.tree_unflatten(*pytree.tree_flatten(carry))
    assert not back.held


def test_relay_args_and_key_come_together():
    with pytest.raises(ValueError):
        dss.StepStartCarry(
            relay_args=(torch.zeros(1),),
            relay_key=None,
            shares="",
            step_args=(),
            draft_buffers=(),
            draft_layout="L",
        )


def test_key_separates_every_traced_difference():
    base = dss.key(_carry())
    assert dss.key(_carry()) == base  # deterministic, rank-identical inputs only
    assert dss.key(None) != base
    assert dss.key(_carry(held=False)) != base
    assert dss.key(_carry(layout="L2")) != base  # baked layout (AB:1544)
    assert dss.key(_carry(num_rows=5)) != base  # a static step argument
    assert dss.key(_carry(rows=8)) != base  # tensor shapes
    assert dss.key(_carry(shares="")) != base
    hash(base)


def test_expand_runs_the_separate_op_bodies_in_order():
    """relay (decode_relay_step on the unshared args) → select_step_rows_packed →
    the draft row fields on the draft block's positions / slots, with the carried
    buffers and layout."""
    carry = _carry()
    calls = []
    block = SimpleNamespace(positions="P", cache_locs="C")
    start = SimpleNamespace(draft_inputs=block)

    def relay_body(*args):
        calls.append(("relay", len(args)))
        return ("H", "S", "T")

    def step_body(*args):
        calls.append(("step", args[2], args[5], args[6]))
        return start

    def fields(pos, locs, buffers, layout):
        calls.append(("fields", pos, locs, len(buffers), layout))
        return "F"

    from sglang_tpu.experimental.speculative import relay_pad, spec_ops

    fake_op = SimpleNamespace(__wrapped__=relay_body)
    with (
        mock.patch.object(relay_pad, "decode_relay_op", return_value=fake_op) as op,
        mock.patch.object(spec_ops.select_step_rows_packed, "__wrapped__", step_body),
    ):
        out = dss.expand(carry, fields)
    op.assert_called_once_with(_commit, 2)
    assert [c[0] for c in calls] == ["relay", "step", "fields"]
    # The relay got its three kept args plus the shared step arg back (shares "0=1").
    assert calls[0] == ("relay", 4)
    assert calls[1] == ("step", 3, 9, 4)
    assert calls[2] == ("fields", "P", "C", 2, "L1")
    assert (
        out.relayed == ("H", "S", "T")
        and out.start is start
        and out.draft_fields == "F"
    )


def test_expand_without_relay_skips_it():
    carry = _carry(held=False)
    from sglang_tpu.experimental.speculative import relay_pad, spec_ops

    start = SimpleNamespace(draft_inputs=SimpleNamespace(positions=0, cache_locs=0))
    with (
        mock.patch.object(relay_pad, "decode_relay_op") as op,
        mock.patch.object(
            spec_ops.select_step_rows_packed, "__wrapped__", lambda *a: start
        ),
    ):
        out = dss.expand(carry, lambda *a: "F")
    op.assert_not_called()
    assert out.relayed is None and out.start is start


def test_jax_pytree_with_keys_round_trip():
    """The metadata pytree path: JAX keyed flatten (GetAttr / Sequence keys only),
    hashable aux, identical carry back."""
    jtu = pytest.importorskip("jax").tree_util
    carry = _carry()
    leaves_with_path, treedef = jtu.tree_flatten_with_path(carry)
    for path, leaf in leaves_with_path:
        assert isinstance(leaf, torch.Tensor)
        assert all(isinstance(k, (jtu.GetAttrKey, jtu.SequenceKey)) for k in path)
    hash(treedef)
    back = jtu.tree_unflatten(treedef, [leaf for _, leaf in leaves_with_path])
    assert back.static() == carry.static()
    assert dss.key(back) == dss.key(carry)
    # Same structure, other carry: same treedef; another layout: another treedef.
    assert jtu.tree_structure(_carry()) == treedef
    assert jtu.tree_structure(_carry(layout="L2")) != treedef


# --- the attention backend's deferred rows and the draft wrapper -----------------


def _tables(ratios=(4, 128)):
    t = lambda *s: torch.zeros(s, dtype=torch.int32)  # noqa: E731
    return SimpleNamespace(
        full_pages_device=t(2, 3),
        swa_pages=t(2, 12),
        index_pages={r: t(2, 1) for r in ratios},
    )


def _row_out(seed, n_ratios=2, swa=True):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randint(0, 99, s, generator=g, dtype=torch.int32)  # noqa: E731
    low = tuple((r(8), r(2)) for _ in range(n_ratios))
    return (
        r(8),
        r(8),
        r(8),
        r(8).bool(),
        r(8).bool(),
        r(8),
        r(2, 12) if swa else None,
        low,
        r(3),
        r(2),
    )


@pytest.mark.parametrize("swa", [True, False])
def test_fill_row_fields_matches_the_compiled_rows_mapping(swa):
    """Deferred build + in-trace fill == _compiled_rows_metadata on the same outputs."""
    from sglang_tpu.models.deepseek_v41 import attention_backend as ab

    tables, ratios = _tables(), (4, 128)
    out = _row_out(1, swa=swa)
    want = ab._compiled_rows_metadata(tables, ratios, out)
    got = ab._compiled_rows_metadata(tables, ratios, ab._DEFERRED_ROW_FIELDS(2))
    assert got.positions is None and got.low_ratio[4].out_loc is None
    ab.fill_row_fields(got, out)
    for f in (
        "positions",
        "token_rows",
        "token_req_pool",
        "valid",
        "compress_valid",
        "out_cache_loc",
        "swa_pages",
        "query_start_loc",
        "swa_minimum",
        "full_pages",
    ):
        assert getattr(got, f) is getattr(want, f), f
    for r in ratios:
        assert got.low_ratio[r].out_loc is want.low_ratio[r].out_loc
        assert got.low_ratio[r].lengths is want.low_ratio[r].lengths
        assert got.low_ratio[r].index_pages is want.low_ratio[r].index_pages


def test_deferred_rows_metadata_carries_the_step_start_and_runs_no_row_op():
    from sglang_tpu.models.deepseek_v41 import attention_backend as ab

    c = _carry()
    fb = SimpleNamespace(
        tpu_step_start=(c.relay_args(), c.relay_key, c.shares, c.step_args())
    )
    bufs = (torch.zeros(16, dtype=torch.int32),)
    with mock.patch.object(
        ab, "_row_fields_op", side_effect=AssertionError("row op ran")
    ):
        md = ab._deferred_rows_metadata(fb, _tables(), (4, 128), bufs, "LAYOUT")
    assert md.step_start.layout == "LAYOUT" and md.step_start.draft_buffers == bufs
    assert md.step_start.held and md.positions is None


def test_carried_draft_never_falls_back_to_the_host_build():
    from sglang_tpu.models.deepseek_v41 import attention_backend as ab

    fb = SimpleNamespace(tpu_step_start=("x",))
    tables = SimpleNamespace(swa_pages=None)
    with pytest.raises(RuntimeError, match="STEP_START_IN_DRAFT"):
        ab._device_row_metadata(
            fb,
            req_pool_indices=None,
            tables=tables,
            request_window=None,
            swa_ring_valid_from=None,
            device="cpu",
        )
    # Without a carry the same gate returns None (the host build), as before.
    assert (
        ab._device_row_metadata(
            SimpleNamespace(),
            req_pool_indices=None,
            tables=tables,
            request_window=None,
            swa_ring_valid_from=None,
            device="cpu",
        )
        is None
    )


def test_draft_wrapper_expands_fills_substitutes_and_returns_the_rows():
    from sglang_tpu.models.deepseek_v41 import attention_backend as ab
    from sglang_tpu.models.deepseek_v41 import compile_policy as cp
    from sglang_tpu.models.deepseek_v41 import draft_step_start as d
    from sglang_tpu.models.deepseek_v41 import draft_verify_tokens as dvt

    block = SimpleNamespace(
        input_ids="IDS",
        positions="POS",
        cache_locs="LOC",
        seq_lens="SL",
        extend_prefix_lens="EP",
        extend_seq_lens="ES",
    )
    start = SimpleNamespace(draft_inputs=block)
    md = SimpleNamespace(step_start="CARRY")
    seen = {}

    def fn(input_ids, positions, forward_batch):
        seen.update(
            ids=input_ids,
            pos=positions,
            loc=forward_batch.out_cache_loc,
            sl=forward_batch.seq_lens,
            ep=forward_batch.extend_prefix_lens,
        )
        return "OUT"

    fb = SimpleNamespace()
    ctx = SimpleNamespace(attn_backend=SimpleNamespace(forward_metadata=md))
    with (
        mock.patch.object(cp, "get_forward_context", return_value=ctx),
        mock.patch.object(
            d, "expand", return_value=d.Expanded("REL", start, "FIELDS")
        ) as ex,
        mock.patch.object(ab, "fill_row_fields") as fill,
        mock.patch.object(dvt, "with_step_start", side_effect=lambda out, v: (out, v)),
    ):
        out = cp._with_step_start(fn)("p_ids", "p_pos", fb)
    ex.assert_called_once_with("CARRY", ab._row_fields_tensors)
    fill.assert_called_once_with(md, "FIELDS")
    assert seen == dict(ids="IDS", pos="POS", loc="LOC", sl="SL", ep="EP")
    assert out == ("OUT", ("REL", start))


def test_draft_wrapper_without_a_carry_runs_the_plain_forward():
    from sglang_tpu.models.deepseek_v41 import compile_policy as cp

    ctx = SimpleNamespace(
        attn_backend=SimpleNamespace(forward_metadata=SimpleNamespace())
    )
    with mock.patch.object(cp, "get_forward_context", return_value=ctx):
        assert cp._with_step_start(lambda a, b, c: (a, b))("i", "p", None) == ("i", "p")


def test_with_step_start_keeps_the_verify_tokens():
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang_tpu.models.deepseek_v41 import draft_verify_tokens as dvt

    base = dvt.DSparkDraftOutput(next_token_logits=None, dsv41_verify_tokens="VT")
    out = dvt.with_step_start(base, "SS")
    assert out.dsv41_verify_tokens == "VT" and dvt.step_start_of(out) == "SS"
    plain = dvt.with_step_start(LogitsProcessorOutput(next_token_logits=None), "SS")
    assert dvt.step_start_of(plain) == "SS"
    assert dvt.step_start_of(LogitsProcessorOutput(next_token_logits=None)) is None


# --- verify side: rows built in the verify program --------------------------------


def _rows(layout="VL", n=8):
    t = lambda *s: torch.zeros(s, dtype=torch.int32)  # noqa: E731
    return dss.RowsInTrace(t(n), t(n), (t(32), t(16, 2)), layout)


def test_rows_in_trace_pytrees_and_key():
    jtu = pytest.importorskip("jax").tree_util
    rows = _rows()
    leaves_with_path, treedef = jtu.tree_flatten_with_path(rows)
    assert all(isinstance(l, torch.Tensor) for _, l in leaves_with_path)
    for path, _ in leaves_with_path:
        assert all(isinstance(k, (jtu.GetAttrKey, jtu.SequenceKey)) for k in path)
    back = jtu.tree_unflatten(treedef, [l for _, l in leaves_with_path])
    assert back.layout == "VL" and back.positions is rows.positions
    assert dss.rows_key(rows) == dss.rows_key(_rows())
    assert dss.rows_key(rows) != dss.rows_key(_rows(layout="VL2"))
    assert dss.rows_key(rows) != dss.rows_key(_rows(n=16))
    assert dss.rows_key(None) == (None,)
    back_t = pytree.tree_unflatten(*pytree.tree_flatten(rows))
    assert back_t.layout == "VL"


def test_in_trace_rows_metadata_launches_no_row_op_and_bind_fills_the_fields():
    """Verify: the host build carries the row op inputs (no op); bind_forward_metadata
    (inside the verify program) runs _row_fields_tensors on them and fills the fields
    exactly as _compiled_rows_metadata would."""
    from sglang_tpu.models.deepseek_v41 import attention_backend as ab

    fb = SimpleNamespace(
        positions=torch.zeros(8, dtype=torch.int32),
        out_cache_loc=torch.ones(8, dtype=torch.int32),
        tpu_rows_in_trace=True,
    )
    bufs = (torch.zeros(16, dtype=torch.int32),)
    with mock.patch.object(
        ab, "_row_fields_op", side_effect=AssertionError("row op ran")
    ):
        md = ab._in_trace_rows_metadata(fb, _tables(), (4, 128), bufs, "VLAYOUT")
    assert md.rows_in_trace.positions is fb.positions and md.positions is None
    out = _row_out(5)
    want = ab._compiled_rows_metadata(_tables(), (4, 128), out)
    calls = []

    def fake_fields(pos, loc, buffers, layout):
        calls.append(
            (pos is fb.positions, loc is fb.out_cache_loc, buffers == bufs, layout)
        )
        return out

    backend = object.__new__(ab.DSV41TPUAttnBackend)
    with (
        mock.patch.object(ab, "_row_fields_tensors", fake_fields),
        mock.patch(
            "sglang.srt.layers.attention.base_attn_backend.AttentionBackend.bind_forward_metadata"
        ) as base,
    ):
        import contextlib

        base.return_value = contextlib.nullcontext()
        with backend.bind_forward_metadata(md, None):
            pass
    assert calls == [(True, True, True, "VLAYOUT")]
    assert md.rows_in_trace is None
    assert (
        md.positions is want.positions
        and md.low_ratio[4].out_loc is want.low_ratio[4].out_loc
    )


# --- the worker: deferred start, landing, step() ----------------------------------


def _worker():
    from sglang_tpu.experimental.speculative import block_spec_worker as bsw

    w = object.__new__(bsw.TpuBlockSpecWorker)
    w.device = "cpu"
    w._step_start_in_draft = True
    w._relay_at_step_start = True
    w._step_start_ring = False
    w.num_verify_rows = 4
    w._mask_token_id = 9
    w._draft_block_width = 4
    return w, bsw


def test_deferred_step_start_without_and_with_a_held_relay():
    w, bsw = _worker()
    t = torch.zeros(2, dtype=torch.int32)
    relay = SimpleNamespace(held=lambda: None)
    from sglang_tpu.experimental.speculative import relay_pad

    with mock.patch.object(relay_pad, "served_map", return_value=relay):
        d = w._deferred_step_start(
            t, t, bonus_tokens=t, live_mask=t.bool(), req_pool_indices=t
        )
    assert isinstance(d, bsw.DeferredStepStart) and d.rows is None and d.relay is None
    assert d.carry[:3] == (None, None, "")

    owner = SimpleNamespace()
    held = (owner, "COMMIT", 3, ("args",))
    relay2 = SimpleNamespace(
        held=lambda: held,
        relay_inputs=lambda o, a: (t, t),
        require_device=lambda *a: None,
    )
    with (
        mock.patch.object(relay_pad, "served_map", return_value=relay2),
        mock.patch.object(relay_pad, "share_step_args", return_value=(("R",), "1=1")),
    ):
        d = w._deferred_step_start(
            t, t, bonus_tokens=t, live_mask=t.bool(), req_pool_indices=t
        )
    assert (
        d.relay is relay2
        and d.carry[0] == ("R",)
        and d.carry[1] == ("COMMIT", 3)
        and d.carry[2] == "1=1"
    )
    assert relay2.held() is held  # still held: taken only after the draft launch


def test_land_draft_step_start_takes_the_relay_once_and_rebinds():
    from sglang_tpu.models.deepseek_v41 import draft_verify_tokens as dvt

    w, bsw = _worker()
    owner = SimpleNamespace(history="OLD")
    taken = []
    from sglang_tpu.experimental.speculative.relay_pad import DeferredRelay

    held = DeferredRelay(owner, None, 0, ())
    relay = SimpleNamespace(
        held=lambda: held, _take_held=lambda: taken.append(1) or held
    )
    w._step_start = bsw.DeferredStepStart(("R", ("C", 0), "", ()), relay=relay)
    start = SimpleNamespace(rows="ROWS")
    out = SimpleNamespace()
    with mock.patch.object(
        dvt, "step_start_of", return_value=(("H", "SB", "TB"), start)
    ):
        w._land_draft_step_start(out)
    assert taken == [1] and owner.history == "H"
    assert relay.new_seq_lens_buf == "SB" and relay.output_tokens_buf == "TB"
    assert w._step_start is start


def test_land_draft_step_start_without_outputs_or_mismatched_relay_raises():
    from sglang_tpu.models.deepseek_v41 import draft_verify_tokens as dvt

    w, bsw = _worker()
    w._step_start = bsw.DeferredStepStart((None, None, "", ()), relay=None)
    with mock.patch.object(dvt, "step_start_of", return_value=None):
        with pytest.raises(RuntimeError, match="no step-start outputs"):
            w._land_draft_step_start(object())
    with mock.patch.object(
        dvt, "step_start_of", return_value=(("H", "S", "T"), "START")
    ):
        with pytest.raises(RuntimeError, match="do not match"):
            w._land_draft_step_start(object())


def test_land_draft_step_start_raises_if_the_relay_landed_early():
    """A held relay landed between the step start and the draft launch (its
    pending_write ran) would run twice: fail loudly instead."""
    from sglang_tpu.models.deepseek_v41 import draft_verify_tokens as dvt

    w, bsw = _worker()
    relay = SimpleNamespace(held=lambda: None, _take_held=lambda: 1 / 0)
    w._step_start = bsw.DeferredStepStart(("R", ("C", 0), "", ()), relay=relay)
    with mock.patch.object(
        dvt, "step_start_of", return_value=(("H", "S", "T"), "START")
    ):
        with pytest.raises(RuntimeError, match="landed before the draft launch"):
            w._land_draft_step_start(object())


def _select_worker(frozen, warm):
    w, bsw = _worker()
    w._step_start_in_draft_frozen = frozen
    w._step_start_in_draft_warm = set(warm)
    w._relay_at_step_start = False
    w._step_start_row_fields = False
    return w, bsw


def _commit_a():
    pass


def _commit_b():
    pass


def test_carry_step_key_tells_forms_apart():
    _, bsw = _worker()
    t = torch.zeros(2, dtype=torch.int32)
    plain = (None, None, "", (t, t, 3))
    held = ((t,), (_commit_a, 0), "0=1", (t, t, 3))
    key = bsw._carry_step_key
    assert key(plain) == key((None, None, "", (t.clone(), t.clone(), 3)))
    assert key(plain) != key((None, None, "", (t, t, 4)))
    assert key(plain) != key((None, None, "", (t[:1], t, 3)))
    assert key(held) == key(((t.clone(),), (_commit_a, 0), "0=1", (t, t, 3)))
    assert key(held) != key(((t,), (_commit_b, 0), "0=1", (t, t, 3)))
    assert key(held) != key(((t,), (_commit_a, 1), "0=1", (t, t, 3)))
    assert key(held) != key(((t,), (_commit_a, 0), "", (t, t, 3)))
    assert key(held) != key(plain)


@pytest.mark.parametrize(
    "frozen,warmed,deferred_out",
    [(False, False, True), (True, True, True), (True, False, False)],
)
def test_select_busy_step_start_defers_only_warmed_forms(
    caplog, frozen, warmed, deferred_out
):
    """After the startup freeze, an unwarmed carry form takes the separate
    step-start op (warmed as with the flag off) instead of compiling a draft."""
    t = torch.zeros(2, dtype=torch.int32)
    carry = (None, None, "", (t, t, 3))
    _, bsw = _worker()
    warm = [bsw._carry_step_key(carry)] if warmed else []
    w, bsw = _select_worker(frozen, warm)
    deferred = bsw.DeferredStepStart(carry, relay=None)
    apart = SimpleNamespace(rows="ROWS")
    bsw._STEP_START_IN_DRAFT_UNWARMED.clear()
    with (
        caplog.at_level(logging.WARNING),
        mock.patch.object(
            w, "_deferred_step_start", return_value=deferred, create=True
        ),
        mock.patch.object(
            w, "_select_step_start_rows", return_value=apart, create=True
        ),
    ):
        got = w._select_busy_step_start_rows(
            t, t, bonus_tokens=t, live_mask=t.bool(), req_pool_indices=t
        )
    assert got is (deferred if deferred_out else apart)
    unwarmed = [r for r in caplog.records if "reason=unwarmed" in r.getMessage()]
    assert len(unwarmed) == (0 if deferred_out else 1)


def test_serving_steps_are_counted_and_logged(caplog):
    """The pair's engagement signal without spans: the first serving step and
    every LOG_EVERY steps after log carried / held / apart counts."""
    _, bsw = _worker()
    with (
        mock.patch.object(bsw, "_STEP_START_IN_DRAFT_COUNTS", [0, 0, 0]),
        mock.patch.object(bsw, "_STEP_START_IN_DRAFT_LOG_EVERY", 4),
        caplog.at_level(logging.INFO),
    ):
        for carried, held in [
            (True, False),
            (True, True),
            (False, True),
            (True, False),
        ]:
            bsw._count_step_start_in_draft(carried, held)
        counts = list(bsw._STEP_START_IN_DRAFT_COUNTS)
    lines = [
        r.getMessage() for r in caplog.records if "served steps=" in r.getMessage()
    ]
    assert counts == [3, 1, 1]
    assert lines == [
        "[dsv41] site=step_start_in_draft served steps=1 carried=1 carried_held=0 apart=0",
        "[dsv41] site=step_start_in_draft served steps=4 carried=3 carried_held=1 apart=1",
    ]


def _forward_batch():
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.forward_mode import ForwardMode

    t = torch.zeros(4, dtype=torch.int64)
    return ForwardBatch(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=1,
        input_ids=t,
        req_pool_indices=t[:1],
        seq_lens=t[:1],
        out_cache_loc=t,
        seq_lens_sum=0,
        positions=t,
    )


def test_eager_load_batch_copy_drops_then_the_hook_carries_the_attrs():
    """EagerRunner.load_batch returns dataclasses.replace(batch),
    which drops non-field attributes, so the draft's metadata saw no carry (the
    plain draft program ran and returned no step-start outputs). The AFTER hook
    puts both step-start-in-draft attributes back on the copy."""
    from sglang.srt.model_executor.runner.eager_runner import EagerRunner

    fb = _forward_batch()
    fb.tpu_step_start = ("CARRY",)
    fb.tpu_rows_in_trace = True
    runner = SimpleNamespace(_eager_registry=None)
    copy = EagerRunner.load_batch(runner, fb)
    assert copy is not fb
    # The reproduction: the copy has lost both.
    assert getattr(copy, "tpu_step_start", None) is None
    assert getattr(copy, "tpu_rows_in_trace", None) is None
    assert dss.carry_batch_attrs(copy, runner, fb) is copy
    assert copy.tpu_step_start == ("CARRY",) and copy.tpu_rows_in_trace is True
    # Other batches pass through untouched.
    plain = _forward_batch()
    plain_copy = EagerRunner.load_batch(runner, plain)
    assert dss.carry_batch_attrs(plain_copy, runner, plain) is plain_copy
    assert getattr(plain_copy, "tpu_step_start", None) is None
    assert dss.carry_batch_attrs(fb, runner, fb) is fb


def test_the_carry_hook_is_registered_on_eager_load_batch():
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.hooks import experimental_spec

    specs = experimental_spec.hook_specs()
    assert (
        "sglang.srt.model_executor.runner.eager_runner.EagerRunner.load_batch",
        dss.carry_batch_attrs,
        HookType.AFTER,
    ) in [tuple(spec[:3]) for spec in specs]


def _non_field_batch_attrs() -> set:
    """Every non-field attribute the spec worker files assign on a ForwardBatch
    (EagerRunner.load_batch's dataclasses.replace copy drops them)."""
    import dataclasses
    import pathlib
    import re

    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang_tpu.experimental.speculative import base_spec_worker

    fields = {f.name for f in dataclasses.fields(ForwardBatch)} | set(dir(ForwardBatch))
    root = pathlib.Path(base_spec_worker.__file__).parent
    pat = re.compile(
        r"\b(?:forward_batch|fb|verify_forward_batch)\.([A-Za-z_]\w*)\s*=(?!=)"
    )
    names = (
        "base_spec_worker.py",
        "block_spec_worker.py",
        "draft_forward.py",
        "host_verify_rows.py",
        "mixed_step.py",
    )
    found = set()
    for name in names:
        path = root / name
        if path.exists():
            found |= {a for a in pat.findall(path.read_text()) if a not in fields}
    return found


def _carried_elsewhere() -> set:
    """Non-field attributes another load_batch hook carries (the fused mixed
    step's, where that mode exists)."""
    try:
        from sglang_tpu.experimental.speculative import mixed_step
    except ImportError:
        return set()
    return set(getattr(mixed_step, "_MIXED_ATTRS", ()))


def test_every_non_field_batch_attribute_survives_load_batch():
    """The load_batch carry invariant: each non-field
    ForwardBatch attribute the spec worker sets is either one stage C carries
    (draft_step_start.CARRIED_ATTRS) or carried by another hook. A new one must
    be added to CARRIED_ATTRS (or its own hook) or it silently vanishes."""
    found = _non_field_batch_attrs()
    assert {"tpu_step_start", "tpu_rows_in_trace"} <= found  # the scan sees ours
    missing = found - set(dss.CARRIED_ATTRS) - _carried_elsewhere()
    assert not missing, sorted(missing)


def test_registered_load_batch_hooks_carry_stage_c_attrs_through_the_real_copy():
    """Through the real EagerRunner.load_batch copy and every AFTER hook
    experimental_spec registers on it (in order): both attributes reach the
    batch the model runs."""
    from sglang.srt.model_executor.runner.eager_runner import EagerRunner
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.hooks import experimental_spec

    target = "sglang.srt.model_executor.runner.eager_runner.EagerRunner.load_batch"
    afters = [
        spec[1]
        for spec in experimental_spec.hook_specs()
        if spec[0] == target and spec[2] == HookType.AFTER
    ]
    assert dss.carry_batch_attrs in afters
    fb = _forward_batch()
    fb.tpu_step_start = ("CARRY",)
    fb.tpu_rows_in_trace = True
    runner = SimpleNamespace(_eager_registry=None)
    result = EagerRunner.load_batch(runner, fb)
    for hook in afters:
        result = hook(result, runner, fb)
    assert result is not fb
    assert result.tpu_step_start == ("CARRY",) and result.tpu_rows_in_trace is True


def test_placeholders_come_only_from_warmup():
    w, _ = _worker()
    with pytest.raises(RuntimeError, match="not warmed"):
        w._draft_block_placeholders(4, 4)
    block = SimpleNamespace(
        draft_inputs=(torch.ones(16), torch.ones(4, dtype=torch.int32))
    )
    w._remember_draft_placeholders(4, 4, block)
    ph = w._draft_block_placeholders(4, 4)
    assert torch.equal(ph[0], torch.zeros(16)) and ph[1].dtype == torch.int32


def test_step_takes_rows_from_the_draft_and_marks_the_verify():
    """With a deferred start, step() passes rows=None to draft(), then hands the draft
    program's rows to verify / commit and marks the verify batch for in-trace rows."""
    w, bsw = _worker()
    w._step_start_rows = True
    w._accept_in_writer = False
    w._target_has_linear_attn = False
    seen = {}
    real_rows = SimpleNamespace(name="ROWS")

    def select(*a, **k):
        return bsw.DeferredStepStart((None, None, "", ()), relay=None)

    def draft(batch, bucket, rows, vi):
        seen["draft_rows"] = rows
        w._step_start = SimpleNamespace(rows=real_rows)
        return "DR"

    def verify(batch, bucket, rows, dr, vi, grammar_barrier=None):
        seen["verify_rows"] = rows
        seen["mark"] = w._rows_in_trace_step
        return "LO", "ACC"

    def commit(batch, state, rows, vi, lo, acc):
        seen["commit_rows"] = rows
        return SimpleNamespace(accept=None)

    bucket = SimpleNamespace(
        state=SimpleNamespace(seq_lens=None, bonus_tokens=None, req_pool_indices=None),
        live_mask=None,
    )
    vi = SimpleNamespace(verify_window_packed=torch.zeros(1))
    import contextlib

    from sglang_tpu.experimental.speculative import host_input_memo

    with (
        mock.patch.object(w, "_select_busy_step_start_rows", select, create=True),
        mock.patch.object(w, "draft", draft, create=True),
        mock.patch.object(w, "verify", verify, create=True),
        mock.patch.object(w, "commit", commit, create=True),
        mock.patch.object(w, "_new_step_host_rows", lambda **k: None, create=True),
        mock.patch.object(
            host_input_memo, "step_scope", lambda vi: contextlib.nullcontext()
        ),
    ):
        bsw.TpuBlockSpecWorker.step(w, None, bucket, vi)
    assert seen == dict(
        draft_rows=None, verify_rows=real_rows, mark=True, commit_rows=real_rows
    )
    assert w._rows_in_trace_step is False and w._step_start is None


def _resolve(root, path):
    """direct_compile's leaf resolution: getattr for GetAttrKey, [] for sequence keys."""
    jtu = pytest.importorskip("jax").tree_util
    obj = root
    for k in path:
        if isinstance(k, jtu.GetAttrKey):
            obj = getattr(obj, k.name)
        elif isinstance(k, jtu.SequenceKey):
            obj = obj[k.idx]
        elif isinstance(k, jtu.DictKey):
            obj = obj[k.key]
        else:
            raise TypeError(k)
    return obj


@pytest.mark.parametrize("held", [True, False])
def test_every_leaf_path_resolves_on_the_carry(held):
    """Each keyed path must resolve on the live object (direct_compile)."""
    jtu = pytest.importorskip("jax").tree_util
    carry = _carry(held=held)
    for path, leaf in jtu.tree_flatten_with_path(carry)[0]:
        assert _resolve(carry, path) is leaf, jtu.keystr(path)
    rows = _rows()
    for path, leaf in jtu.tree_flatten_with_path(rows)[0]:
        assert _resolve(rows, path) is leaf, jtu.keystr(path)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
