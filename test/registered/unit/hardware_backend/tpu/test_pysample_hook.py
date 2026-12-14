"""Opt-in run_batch stack sampler (sglang_tpu/hooks/pysample.py)."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

import json
import os
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch


class _Mode:
    def __init__(self, extend):
        self._extend = extend

    def is_extend(self):
        return self._extend


def _batch(n=1, extend=False):
    return SimpleNamespace(reqs=[object()] * n, forward_mode=_Mode(extend))


def busy_python_work(ms):
    t = time.perf_counter() + ms / 1e3
    x = 0
    while time.perf_counter() < t:
        x += 1
    return x


def blocked_in_c(ms):
    time.sleep(ms / 1e3)


def _reset(ps, hz=200, on=0, off=0, out=None, flush=0.2, loop=0):
    ps._TID[0] = None
    ps._IN_RB[0] = 0
    ps._TICKS[0] = 0
    ps._SAMPLES.clear()
    ps._CYCLES.clear()
    ps._LOOP_CYCLES.clear()
    ps._LIVE[0] = 0
    ps._LAST[0] = None
    ps._FAILED[0] = False
    ps._CFG.update(
        hz=hz,
        loop=loop,
        on=on,
        off=off,
        out=out or tempfile.mkdtemp(),
        flush=flush,
        t0=0,
    )


def _plan(batch):
    return SimpleNamespace(batch_to_run=batch)


def _iteration(ps, sched, batch, seen, last=None):
    """One event_loop_overlap iteration: ingest, plan, run_batch, process last result."""
    ps.sampled_ingest_requests(lambda s: seen.append(("ingest", ps._IN_RB[0])), sched)
    ps.sampled_get_next_batch_to_run(
        lambda s, running_batch, last_batch: (
            seen.append(("plan", ps._IN_RB[0])) or _plan(batch)
        ),
        sched,
        running_batch=None,
        last_batch=None,
    )
    if batch is not None:
        ps.sampled_run_batch(
            lambda s, b: seen.append(("rb", ps._IN_RB[0])), sched, batch
        )
    if last is not None:
        ps.sampled_process_batch_result(
            lambda s, b, r: seen.append(("pbr", ps._IN_RB[0])), sched, last, None
        )


class TestPySample(unittest.TestCase):
    def setUp(self):
        import gc

        self._gc = patch.object(gc, "callbacks", [])
        self._gc.start()

    def tearDown(self):
        self._gc.stop()
        from sglang_tpu.hooks import pysample as ps

        ps._GEN[0] += 1  # retire threads
        ps._CFG["loop"] = 0  # never leak loop mode into the next test

    def test_gc_callbacks_disable_sampler(self):
        import gc

        from sglang_tpu.hooks import pysample as ps

        _reset(ps)

        def jax_like(*a):
            return None

        jax_like.__module__ = "jax._src.lib"
        gc.callbacks.append(jax_like)  # allowed
        gc.callbacks.append(lambda *a: None)  # not allowed
        sched = SimpleNamespace(tp_rank=0, dp_rank=0)
        self.assertEqual(ps.sampled_run_batch(lambda s, b: 5, sched, _batch(1)), 5)
        self.assertTrue(ps._FAILED[0])
        self.assertIsNone(ps._TID[0])

    def test_bad_duty_disables_without_breaking_import(self):
        from sglang_tpu.hooks import pysample as ps

        with patch.dict(
            os.environ,
            {
                "SGLANG_TPU_DSV41_PYSAMPLE_HZ": "50",
                "SGLANG_TPU_DSV41_PYSAMPLE_DUTY": "x,y",
            },
        ):
            self.assertEqual(ps.hook_specs(), [])

    def test_cycle_tags_by_request_count(self):
        from sglang_tpu.hooks import pysample as ps

        _reset(ps)
        sched = SimpleNamespace(tp_rank=0, dp_rank=0)
        for b in (_batch(2), _batch(12), _batch(3, extend=True), _batch(0)):
            ps.sampled_run_batch(lambda s, b: None, sched, b)
        self.assertEqual([c[3] for c in list(ps._CYCLES)[-4:]], [2, 8, 9, 10])

    def test_nested_result_processing_restores_outer_tag(self):
        from sglang_tpu.hooks import pysample as ps

        _reset(ps)
        sched = SimpleNamespace(tp_rank=0, dp_rank=0)
        seen = []

        def outer(s, b):
            ps.sampled_process_batch_result(
                lambda s2, b2, r: seen.append(ps._IN_RB[0]), s, _batch(1), None
            )
            seen.append(ps._IN_RB[0])

        ps.sampled_run_batch(outer, sched, _batch(2))
        self.assertEqual(seen, [21, 2])
        self.assertEqual(ps._IN_RB[0], 0)
        self.assertEqual([c[3] for c in list(ps._CYCLES)[-2:]], [21, 2])

    def test_record_failure_never_replaces_result(self):
        from sglang_tpu.hooks import pysample as ps

        _reset(ps)
        sched = SimpleNamespace(tp_rank=0, dp_rank=0)
        ps.sampled_run_batch(lambda s, b: None, sched, _batch(1))

        class Boom:
            def append(self, x):
                raise RuntimeError("boom")

        with patch.object(ps, "_CYCLES", Boom()):
            self.assertEqual(ps.sampled_run_batch(lambda s, b: 9, sched, _batch(1)), 9)

    def test_off_registers_nothing(self):
        from sglang_tpu.hooks import pysample as ps

        with patch.dict(os.environ, {"SGLANG_TPU_DSV41_PYSAMPLE_HZ": "0"}):
            self.assertEqual(ps.hook_specs(), [])

    def test_on_registers_run_batch(self):
        from sglang_tpu.hooks import pysample as ps

        with patch.dict(os.environ, {"SGLANG_TPU_DSV41_PYSAMPLE_HZ": "100"}):
            specs = ps.hook_specs()
        self.assertEqual(
            [s[0] for s in specs],
            [
                "sglang.srt.managers.scheduler.Scheduler.run_batch",
                "sglang.srt.managers.scheduler.Scheduler.process_batch_result",
            ],
        )

    def test_loop_flag_off_registers_and_records_nothing_new(self):
        from sglang_tpu.hooks import pysample as ps

        with patch.dict(
            os.environ,
            {
                "SGLANG_TPU_DSV41_PYSAMPLE_HZ": "100",
                "SGLANG_TPU_DSV41_PYSAMPLE_LOOP": "0",
            },
        ):
            names = [s[0] for s in ps.hook_specs()]
        self.assertEqual(len(names), 2)  # run_batch + process_batch_result only
        with patch.dict(
            os.environ,
            {
                "SGLANG_TPU_DSV41_PYSAMPLE_HZ": "0",
                "SGLANG_TPU_DSV41_PYSAMPLE_LOOP": "1",
            },
        ):
            self.assertEqual(ps.hook_specs(), [])  # LOOP needs HZ > 0
        # off: run_batch / process_batch_result keep their tags; no glue state or records
        _reset(ps)
        sched = SimpleNamespace(tp_rank=0, dp_rank=0)
        for b in (_batch(1), _batch(2), _batch(0)):
            ps.sampled_run_batch(lambda s, b: None, sched, b)
            ps.sampled_process_batch_result(lambda s, b, r: None, sched, b, None)
        self.assertEqual([c[3] for c in ps._CYCLES], [1, 21, 2, 22, 10, 30])
        self.assertIsNone(ps._LAST[0])
        self.assertEqual(len(ps._LOOP_CYCLES), 0)

    def test_loop_flag_on_registers_loop_methods(self):
        from sglang_tpu.hooks import pysample as ps

        with patch.dict(
            os.environ,
            {
                "SGLANG_TPU_DSV41_PYSAMPLE_HZ": "100",
                "SGLANG_TPU_DSV41_PYSAMPLE_LOOP": "1",
            },
        ):
            names = [s[0] for s in ps.hook_specs()]
        self.assertEqual(
            names,
            [
                "sglang.srt.managers.scheduler.Scheduler.run_batch",
                "sglang.srt.managers.scheduler.Scheduler.process_batch_result",
                "sglang.srt.managers.scheduler.Scheduler.get_next_batch_to_run",
                "sglang.srt.managers.scheduler.Scheduler.ingest_requests",
                "sglang.srt.managers.scheduler_components.dp_attn.exchange_sync_rows",
            ],
        )
        ps._CFG["loop"] = 0

    def test_loop_phases_carry_live_tag(self):
        from sglang_tpu.hooks import pysample as ps

        _reset(ps, loop=1)
        sched = SimpleNamespace(tp_rank=0, dp_rank=0)
        seen = []
        b1, b3 = _batch(1), _batch(3)
        _iteration(ps, sched, b1, seen)  # before any batch: L = 11
        _iteration(ps, sched, b1, seen, last=b1)
        _iteration(ps, sched, b3, seen, last=b1)
        _iteration(ps, sched, None, seen, last=b3)  # no batch -> L = 11 afterwards
        _iteration(ps, sched, None, seen)
        self.assertEqual(
            seen,
            [
                ("ingest", 71), ("plan", 51), ("rb", 1),
                ("ingest", 61), ("plan", 41), ("rb", 1), ("pbr", 21),
                ("ingest", 61), ("plan", 41), ("rb", 3), ("pbr", 21),
                ("ingest", 63), ("plan", 43), ("pbr", 23),
                ("ingest", 71), ("plan", 51),
            ],
        )  # fmt: skip
        # old tags unchanged and only in "cycles"; loop phases + glue in _LOOP_CYCLES
        self.assertEqual([c[3] for c in ps._CYCLES], [1, 1, 21, 3, 21, 23])
        loop = [c[3] for c in ps._LOOP_CYCLES]
        self.assertEqual(
            loop,
            [
                71, 91, 51, 91,  # it 1 (no batch yet, L 11): ingest, glue, plan, glue
                81, 61, 81, 41, 81, 81,  # it 2: glue(rb->ingest), ..., glue(rb->pbr)
                81, 61, 81, 41, 81, 83,  # it 3: rb sets L=3; gap rb->pbr is 83
                83, 63, 83, 43, 91,  # it 4: no batch -> L 11; gap plan->pbr is 91
                91, 71, 91, 51,
            ],
        )  # fmt: skip
        # glue rows are contiguous gaps between top-level calls
        rows = sorted(list(ps._CYCLES) + list(ps._LOOP_CYCLES))
        for a, b in zip(rows, rows[1:]):
            self.assertEqual(a[1], b[0])

    def test_loop_idle_dp_rank_and_exchange_records(self):
        from sglang_tpu.hooks import pysample as ps

        _reset(ps, loop=1)
        sched = SimpleNamespace(tp_rank=0, dp_rank=1)
        seen = []
        idle = _batch(0)  # DP attention: a rank with no request runs the idle batch

        def plan(s, running_batch, last_batch):
            seen.append(("plan", ps._IN_RB[0]))
            ps.recorded_exchange_sync_rows(
                lambda flat, row, group: seen.append(("xchg", ps._IN_RB[0])),
                None,
                None,
                group=None,
            )
            return _plan(idle)

        for _ in range(3):
            ps.sampled_ingest_requests(
                lambda s: seen.append(("ingest", ps._IN_RB[0])), sched
            )
            ps.sampled_get_next_batch_to_run(
                plan, sched, running_batch=None, last_batch=None
            )
            ps.sampled_run_batch(
                lambda s, b: seen.append(("rb", ps._IN_RB[0])), sched, idle
            )
        # iteration 1 has no batch yet (L 11); then the idle rank's loop is L = 10
        self.assertEqual(
            seen,
            [
                ("ingest", 71), ("plan", 51), ("xchg", 51), ("rb", 10),
                ("ingest", 70), ("plan", 50), ("xchg", 50), ("rb", 10),
                ("ingest", 70), ("plan", 50), ("xchg", 50), ("rb", 10),
            ],
        )  # fmt: skip
        # exchange rows: tag 100 + L, 7th field = the enclosing phase tag; samples untagged
        xchg = [c for c in ps._LOOP_CYCLES if c[3] > 100]
        self.assertEqual(
            [(c[3], c[6]) for c in xchg], [(111, 51), (110, 50), (110, 50)]
        )
        self.assertTrue(all(c[1] >= c[0] for c in xchg))
        self.assertEqual([c[3] for c in ps._CYCLES], [10, 10, 10])
        self.assertEqual(
            [c[3] for c in ps._LOOP_CYCLES if c[3] < 100],
            [71, 91, 51, 91, 90, 70, 90, 50, 90, 90, 70, 90, 50, 90],
        )

    def test_exchange_record_passes_through_when_off_thread(self):
        import threading

        from sglang_tpu.hooks import pysample as ps

        _reset(ps, loop=1)
        out = []
        # before the sampler runs (no _LAST): pass through, no record
        self.assertEqual(ps.recorded_exchange_sync_rows(lambda: 4), 4)
        sched = SimpleNamespace(tp_rank=0, dp_rank=0)
        ps.sampled_ingest_requests(lambda s: None, sched)
        t = threading.Thread(
            target=lambda: out.append(ps.recorded_exchange_sync_rows(lambda: 5))
        )
        t.start()
        t.join()
        self.assertEqual(out, [5])
        self.assertFalse([c for c in ps._LOOP_CYCLES if c[3] > 100])

    def test_exchange_record_keeps_mlp_sync_list_rows(self):
        """SGLANG_TPU_DSV41_MLP_SYNC_PYINTS keeps its list rows under this wrapper:
        the hook names it as a pass-through on exchange_sync_rows, and the recording
        wrapper returns the gathered rows untouched."""
        import threading

        from sglang.srt.plugins.hook_registry import HookType, _wrap_fn
        from sglang_tpu.hooks import dp_sync_shm, mlp_sync_pyints
        from sglang_tpu.hooks import pysample as ps

        chain = _wrap_fn(
            _wrap_fn(
                lambda *a, **k: None, dp_sync_shm.exchange_sync_rows, HookType.AROUND
            ),
            ps.recorded_exchange_sync_rows,
            HookType.AROUND,
        )
        names = mlp_sync_pyints._chain_hooks(chain)
        self.assertEqual(
            names,
            [
                "sglang_tpu.hooks.pysample.recorded_exchange_sync_rows",
                "sglang_tpu.hooks.dp_sync_shm.exchange_sync_rows",
            ],
        )
        self.assertLessEqual(set(names), mlp_sync_pyints._LIST_SAFE_EXCHANGE_HOOKS)
        _reset(ps, loop=1)
        ps._LAST[0] = 0
        ps._TID[0] = threading.get_ident()
        row = [1] * 15
        gathered = [list(row) for _ in range(8)]
        seen = []

        def exchange(flat, local_row, group):
            seen.append(local_row)
            return gathered

        out = ps.recorded_exchange_sync_rows(exchange, None, row, group=None)
        self.assertIs(out, gathered)
        self.assertEqual(seen, [row])
        self.assertIs(seen[0], row)
        self.assertEqual(len([c for c in ps._LOOP_CYCLES if c[3] > 100]), 1)

    def test_loop_nesting_restores_outer_tag(self):
        from sglang_tpu.hooks import pysample as ps

        _reset(ps, loop=1)
        sched = SimpleNamespace(tp_rank=0, dp_rank=0)
        ps.sampled_run_batch(lambda s, b: None, sched, _batch(2))  # L = 2
        seen = []

        def plan(s, running_batch, last_batch):
            seen.append(ps._IN_RB[0])
            ps.sampled_process_batch_result(
                lambda s2, b2, r: seen.append(ps._IN_RB[0]), s, _batch(1), None
            )
            seen.append(ps._IN_RB[0])
            ps.sampled_ingest_requests(lambda s2: seen.append(ps._IN_RB[0]), s)
            seen.append(ps._IN_RB[0])
            return _plan(_batch(2))

        def ingest(s):
            seen.append(ps._IN_RB[0])
            ps.sampled_get_next_batch_to_run(
                plan, s, running_batch=None, last_batch=None
            )
            seen.append(ps._IN_RB[0])

        ps.sampled_ingest_requests(ingest, sched)
        self.assertEqual(seen, [62, 42, 21, 42, 62, 42, 62])
        self.assertEqual(ps._IN_RB[0], 0)
        # nested calls add no glue rows: one glue gap (rb -> outer ingest) only
        self.assertEqual(sum(1 for c in ps._LOOP_CYCLES if c[3] >= 80), 1)

    def test_loop_samples_glue_and_phases_with_live_tag(self):
        from sglang_tpu.hooks import pysample as ps

        out = tempfile.mkdtemp()
        _reset(ps, hz=200, out=out, loop=1)
        sched = SimpleNamespace(tp_rank=0, dp_rank=0)

        def plan_work(s, running_batch, last_batch):
            busy_python_work(40)
            return _plan(_batch(1))

        def ingest_work(s):
            busy_python_work(40)

        ps.sampled_run_batch(lambda s, b: None, sched, _batch(1))
        for _ in range(4):
            ps.sampled_ingest_requests(ingest_work, sched)
            ps.sampled_get_next_batch_to_run(
                plan_work, sched, running_batch=None, last_batch=None
            )
            busy_python_work(40)  # glue
            ps.sampled_run_batch(lambda s, b: None, sched, _batch(1))
        time.sleep(0.8)
        path = os.path.join(out, f"pysample-{os.getpid()}.jsonl")
        recs = [json.loads(l) for l in open(path)]
        samples = [s for r in recs for s in r["samples"]]
        by = lambda tag, fn: [s for s in samples if s[0] == tag and fn in s[1]]
        self.assertTrue(by(61, "ingest_work"))
        self.assertTrue(by(41, "plan_work"))
        self.assertTrue(by(81, "busy_python_work"))  # the glue between calls
        self.assertTrue(all(s[4] == 0 for s in samples if s[0] == 81))  # frac unknown
        # glue samples never hold a wrapped call's frames (TOCTOU discard)
        self.assertFalse(by(81, "ingest_work") + by(81, "plan_work"))
        self.assertFalse(by(61, "plan_work") + by(41, "ingest_work"))
        loop = [c for r in recs for c in r.get("loop_cycles", [])]
        self.assertEqual(sum(1 for c in loop if c[3] == 61), 4)
        self.assertEqual(sum(1 for c in loop if c[3] == 41), 4)
        cycles = [c for r in recs for c in r["cycles"]]
        self.assertEqual([c[3] for c in cycles], [1] * 5)
        ps._CFG["loop"] = 0

    def test_prepare_only_registers_only_prepare_for_extend(self):
        from sglang_tpu.hooks import pysample as ps

        saved = dict(ps._CFG)
        self.addCleanup(ps._CFG.update, saved)
        with patch.dict(
            os.environ,
            {
                "SGLANG_TPU_DSV41_PYSAMPLE_HZ": "100",
                "SGLANG_TPU_DSV41_PYSAMPLE_LOOP": "1",
                "SGLANG_TPU_DSV41_PYSAMPLE_PREPARE_ONLY": "1",
            },
        ):
            names = [s[0] for s in ps.hook_specs()]
        self.assertEqual(
            names,
            ["sglang.srt.managers.schedule_batch.ScheduleBatch.prepare_for_extend"],
        )
        self.assertEqual(ps._CFG["loop"], 0)  # prepare-only wins over LOOP
        with patch.dict(
            os.environ,
            {
                "SGLANG_TPU_DSV41_PYSAMPLE_HZ": "0",
                "SGLANG_TPU_DSV41_PYSAMPLE_PREPARE_ONLY": "1",
            },
        ):
            self.assertEqual(ps.hook_specs(), [])  # needs HZ > 0
        from sglang.srt.managers.schedule_batch import ScheduleBatch

        self.assertTrue(callable(ScheduleBatch.prepare_for_extend))  # target exists

    def _prepare_mode(self, ps, out):
        _reset(ps, hz=500, out=out)
        ps._CFG["prepare_only"] = 1

        def done():
            ps._CFG["prepare_only"] = 0
            ps._GEN[0] += 1  # retire this test's sampler / drain threads

        self.addCleanup(done)

    def _records(self, out):
        with open(os.path.join(out, f"pysample-{os.getpid()}.jsonl")) as fh:
            return [json.loads(l) for l in fh]

    def test_prepare_only_tags_and_samples_only_inside_short_calls(self):
        """Short all-Python prepares get samples and work outside prepare gets none;
        the GIL switch interval is lowered only while inside a sampled prepare."""
        from sglang_tpu.hooks import pysample as ps

        out = tempfile.mkdtemp()
        self._prepare_mode(ps, out)
        before = sys.getswitchinterval()
        for n in (1, 3, 12) * 50:
            result = ps.sampled_prepare_for_extend(
                lambda b: busy_python_work(2) and "prepared", _batch(n, extend=True)
            )
            self.assertEqual(result, "prepared")
            busy_python_work(2)  # outside prepare
        self.assertEqual(sys.getswitchinterval(), before)  # restored
        seen = []
        ps.sampled_prepare_for_extend(
            lambda b: seen.append(sys.getswitchinterval()), _batch(1)
        )
        self.assertEqual(len(seen), 1)  # lowered only inside prepare (stored in us)
        self.assertAlmostEqual(seen[0], ps._PREPARE_SWITCH_S, places=9)
        broken = SimpleNamespace(reqs=None)
        ps.sampled_prepare_for_extend(lambda b: None, broken)
        time.sleep(0.8)
        recs = self._records(out)
        cycles = [c for r in recs for c in r["cycles"]]
        self.assertEqual(sorted({c[3] for c in cycles}), [121, 123, 128, 129])
        samples = [s for r in recs for s in r["samples"]]
        inside = sum(s[2] for s in samples if s[0] in (121, 123, 128))
        self.assertGreater(inside, 20)  # 150 x 2 ms calls at 500 Hz
        self.assertTrue(all(120 <= s[0] <= 129 for s in samples))  # nothing outside
        self.assertTrue(all("loop_cycles" not in r for r in recs))

    def test_prepare_only_failures_pass_through(self):
        from sglang_tpu.hooks import pysample as ps

        out = tempfile.mkdtemp()
        self._prepare_mode(ps, out)

        def boom(b):
            raise ValueError("prepare failed")

        with self.assertRaisesRegex(ValueError, "prepare failed"):
            ps.sampled_prepare_for_extend(boom, _batch(2, extend=True))
        self.assertEqual(ps._IN_RB[0], 0)
        calls = []
        with patch.object(ps.time, "thread_time_ns", side_effect=OSError("clock")):
            ps.sampled_prepare_for_extend(lambda b: calls.append(b), _batch(1))
        self.assertEqual(len(calls), 1)  # a failing entry clock still runs it once

    def test_switch_interval_only_lowered_and_concurrent_writer_kept(self):
        from sglang_tpu.hooks import pysample as ps

        out = tempfile.mkdtemp()
        self._prepare_mode(ps, out)
        before = sys.getswitchinterval()
        self.addCleanup(sys.setswitchinterval, before)
        sys.setswitchinterval(0.0001)  # already below the prepare value: untouched
        seen = []
        ps.sampled_prepare_for_extend(
            lambda b: seen.append(sys.getswitchinterval()), _batch(1)
        )
        self.assertAlmostEqual(seen[0], 0.0001, places=9)
        self.assertAlmostEqual(sys.getswitchinterval(), 0.0001, places=9)
        sys.setswitchinterval(0.005)
        ps.sampled_prepare_for_extend(lambda b: sys.setswitchinterval(0.009), _batch(1))
        self.assertAlmostEqual(sys.getswitchinterval(), 0.009, places=9)  # kept
        sys.setswitchinterval(0.005)

        def nested(b):
            ps.sampled_prepare_for_extend(lambda bb: None, b)
            seen.append(sys.getswitchinterval())

        ps.sampled_prepare_for_extend(nested, _batch(1))
        self.assertAlmostEqual(
            seen[-1], ps._PREPARE_SWITCH_S, places=9
        )  # inner left it
        self.assertAlmostEqual(sys.getswitchinterval(), 0.005, places=9)

    def test_after_fork_handler_resets_the_init_lock(self):
        from sglang_tpu.hooks import pysample as ps

        held = ps._START_LOCK
        held.acquire()  # as if another thread forked during _start
        try:
            ps._after_fork_in_child()
            self.assertIsNot(ps._START_LOCK, held)
            self.assertTrue(ps._START_LOCK.acquire(blocking=False))
            ps._START_LOCK.release()
            self.assertIsNone(ps._TID[0])
        finally:
            held.release()

    def test_fork_reset_drops_parent_records(self):
        from sglang_tpu.hooks import pysample as ps

        out = tempfile.mkdtemp()
        self._prepare_mode(ps, out)
        ps.sampled_prepare_for_extend(lambda b: None, _batch(1))
        ps._CYCLES.append((0, 1, 0, 121, 0, 1))  # a parent record still pending
        ps._IN_RB[0] = 121
        ps._PID[0] = -1  # as seen from a forked child
        ps.sampled_prepare_for_extend(lambda b: None, _batch(1))
        self.assertEqual(ps._IN_RB[0], 0)
        self.assertTrue(all(c[0] != 0 for c in ps._CYCLES))

    def test_samples_attribute_busy_vs_blocked_and_flush(self):
        from sglang_tpu.hooks import pysample as ps

        out = tempfile.mkdtemp()
        _reset(ps, hz=200, out=out)
        sched = SimpleNamespace(tp_rank=0, dp_rank=0)

        def body(work):
            return lambda s, b: work(40)

        for _ in range(5):
            ps.sampled_run_batch(body(busy_python_work), sched, _batch(1))
            ps.sampled_run_batch(body(blocked_in_c), sched, _batch(1))
        ps.sampled_run_batch(body(busy_python_work), sched, _batch(4, extend=True))
        time.sleep(0.8)  # let the drain thread flush
        path = os.path.join(out, f"pysample-{os.getpid()}.jsonl")
        recs = [json.loads(l) for l in open(path)]
        samples = [s for r in recs for s in r["samples"]]
        cycles = [c for r in recs for c in r["cycles"]]
        self.assertEqual(len(cycles), 11)
        self.assertFalse(
            [r for r in recs if "loop_cycles" in r]
        )  # LOOP off: old format
        self.assertEqual(sum(1 for c in cycles if c[3] == 1), 10)
        self.assertEqual(sum(1 for c in cycles if c[3] == 9), 1)  # the extend batch
        self.assertTrue(all(c[4] >= 0 for c in cycles))
        busy = [s for s in samples if s[0] == 1 and "busy_python_work" in s[1]]
        blocked = [s for s in samples if s[0] == 1 and "blocked_in_c" in s[1]]
        self.assertTrue(busy and blocked)
        frac = lambda rows: sum(s[3] for s in rows) / max(1, sum(s[4] for s in rows))
        self.assertGreater(frac(busy), 0.5)  # call-so-far share: busy calls read high
        self.assertLess(frac(blocked), 0.4)  # blocked calls read low
        # stacks are root-first and stop at the scheduler thread's frames
        self.assertTrue(all(";" in s[1] or s[1] for s in samples))

    def test_duty_off_phase_takes_no_samples(self):
        from sglang_tpu.hooks import pysample as ps

        _reset(ps, hz=200, on=1, off=1000)
        ps._CFG["t0"] = time.perf_counter_ns() - 5 * 10**9  # now inside the off phase
        ps._TID[0] = None
        sched = SimpleNamespace(tp_rank=0, dp_rank=0)
        # start threads, then force t0 into an off phase
        ps.sampled_run_batch(lambda s, b: None, sched, _batch(1))
        ps._CFG["t0"] = time.perf_counter_ns() - 5 * 10**9
        n0 = ps._TICKS[0]
        ps.sampled_run_batch(lambda s, b: busy_python_work(60), sched, _batch(1))
        self.assertEqual(ps._TICKS[0], n0)
        self.assertEqual(ps._CYCLES[-1][5] if ps._CYCLES else 0, 0)

    def test_other_threads_and_failures_pass_through(self):
        import threading

        from sglang_tpu.hooks import pysample as ps

        _reset(ps)
        sched = SimpleNamespace(tp_rank=0, dp_rank=0)
        ps.sampled_run_batch(lambda s, b: None, sched, _batch(1))
        out = []
        t = threading.Thread(
            target=lambda: out.append(
                ps.sampled_run_batch(lambda s, b: 7, sched, _batch(1))
            )
        )
        t.start()
        t.join()
        self.assertEqual(out, [7])
        # a start failure disables the sampler and still runs the call once
        _reset(ps, out="/proc/forbidden/dir")
        calls = []
        self.assertEqual(
            ps.sampled_run_batch(lambda s, b: calls.append(1) or 3, sched, _batch(1)), 3
        )
        self.assertEqual(calls, [1])
        self.assertTrue(ps._FAILED[0])


if __name__ == "__main__":
    unittest.main()
