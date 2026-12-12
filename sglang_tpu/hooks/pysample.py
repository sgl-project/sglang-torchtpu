# SPDX-License-Identifier: Apache-2.0
"""In-process Python stack sampler for the scheduler thread's run_batch (opt-in diagnostic).

Why: c4 1-live run_batch is ~95 % host thread CPU; attributing it by
     function needs a sampler, and py-spy can't attach (no ptrace) and has hung TPU servers.
How: with SGLANG_TPU_DSV41_PYSAMPLE_HZ > 0, AROUND Scheduler.run_batch flags "inside run_batch"
     (with a cycle tag: 1-8 = that many requests, not extend (8 = 8+); 9 = extend; 10 = no request)
     and likewise AROUND Scheduler.process_batch_result with tag + 20 (result delivery) and appends one record per call
     (wall start/end, thread-CPU delta, tag, sampler ticks seen, duty phase) to a deque.
     A daemon sampler thread wakes HZ times a second; while the flag is set it reads
     sys._current_frames() for the scheduler thread only, plus that thread's CPU clock
     (pthread_getcpuclockid), and appends (wall, cpu, tag, code-object stack) to a deque.
     It takes no lock shared with the scheduler and does no logging or I/O (deque.append
     is atomic). A second daemon thread drains both deque objects every FLUSH seconds into
     <out>/pysample-<pid>.jsonl (plain file writes, no logging lock).
     Each sample also carries the scheduler thread's on-CPU share of the current run_batch
     call so far (thread CPU since call entry / wall since call entry), which bounds how
     much of any frame's time can be spent blocked rather than spinning.
     SGLANG_TPU_DSV41_PYSAMPLE_DUTY="on_s,off_s" samples only in "on" phases, so the
     per-cycle cost of sampling can be measured on the same run (cycle records carry
     the phase).
Loop phases (SGLANG_TPU_DSV41_PYSAMPLE_LOOP=1, only with HZ > 0; off = unchanged): also
     samples the rest of each scheduler-loop iteration, so the loop time outside run_batch
     is attributed by frame. Wrapped (AROUND, same mechanism) in both event_loop_overlap
     (the TPU/DSV4.1 loop: use_overlap_streams is off, so dispatch_event_loop calls it
     directly) and event_loop_normal: Scheduler.ingest_requests (recv_requests + DP/TP
     request broadcast + process_input_requests) and Scheduler.get_next_batch_to_run
     (incl. maybe_prepare_mlp_sync_batch, the DP-attention MLP-sync exchange). Anything
     else on the scheduler thread between wrapped calls is "glue" (war barrier,
     batch.copy, on_idle, launch_batch_sample_if_needed, ...).
     Tag = phase offset + live tag L. L = the tag of the most recently launched run_batch
     (1-8 requests, 9 extend, 10 = run_batch with no request on this rank: under DP
     attention an idle rank still runs the idle batch its peers' MLP sync needs), or
     11 = the planner returned no batch (whole server idle; also before the first batch):
        1-10    run_batch                  (L of this batch; unchanged)
        21-30   process_batch_result       (20 + this batch's tag; unchanged)
        41-51   get_next_batch_to_run      (40 + L)
        61-71   ingest_requests            (60 + L)
        81-91   glue (no wrapped call)     (80 + L)
        101-111 exchange_sync_rows         (100 + L; call records only, see below)
     So an idle DP rank's loop is tags 50 / 70 / 90 (+ 10, 30), split by phase.
     ingest / get_next_batch_to_run of an iteration precede its run_batch, so they carry
     the previous iteration's L (in a 1-live stretch, L = 1 throughout). Nested calls
     restore the outer tag. Call records of the loop phases (and one glue record per gap
     between top-level wrapped calls, frac unknown) go to a separate "loop_cycles" key,
     same row layout as "cycles"; "cycles" keeps run_batch / process_batch_result only.
     MLP-sync / DP-attention gather wait: AROUND dp_attn.exchange_sync_rows appends one
     loop_cycles row per call (tag 100 + L, plus a 7th field = the enclosing tag, e.g.
     40 + L inside get_next_batch_to_run) without retagging samples, so the enclosing
     phase's records and samples stay consistent; its samples are found by the
     exchange_sync_rows frame (the blocking gather is the leaf under it).
     The sampler starts on a rank's first wrapped call, so in loop mode every rank
     (also ones that never get a request) is sampled from its first ingest_requests.
Prepare only (SGLANG_TPU_DSV41_PYSAMPLE_PREPARE_ONLY=1, with HZ > 0; LOOP is forced
     off): only ScheduleBatch.prepare_for_extend is wrapped (tag 120 + min(requests, 8),
     128 = 8+, 129 = request count unreadable; cycle records in "cycles"), so stacks
     are taken only inside the extend-boundary prepare. Inside a sampled prepare
     the GIL switch interval is lowered to _PREPARE_SWITCH_S (restored on exit unless
     another thread changed it) so short calls get sampler ticks. Sample shares find
     candidate functions; they can be position-biased, so confirm a shortlisted
     function with targeted timing before pricing it. The
     sampler thread keeps waking (it takes no stack outside prepare) and the drain
     writes every FLUSH seconds. The label is the torch.distributed rank when known,
     else "tp=?" (map the pid with the server log). Not with other gc.callbacks users
     (e.g. SGLANG_LOG_GC): _start refuses. PYSAMPLE_DUTY measures the
     sampler-tick cost only; the wrapper's fixed cost needs an HZ=0 run.
Upstream PR or issue: none (diagnostic).
Remove when: no longer needed for scheduler host-loop profiling.
"""

from __future__ import annotations

import collections
import json
import os
import sys
import threading
import time

_TID = [None]
_IN_RB = [0]  # 0 outside run_batch, else the cycle tag
_INV = [0]  # run_batch invocation id
_ENTRY = [(0, 0)]  # (perf_counter_ns, thread_time_ns) at the current call's entry
_TICKS = [0]
# loop mode: live tag (1-10) of the latest run_batch; 11 after a plan with no batch
_LIVE = [0]
_LAST = [None]  # loop mode: (perf_ns, thread_ns, ticks) at the last top-level exit
_LOOP_CYCLES: collections.deque = collections.deque(maxlen=50_000)
_SAMPLES: collections.deque = collections.deque(maxlen=20_000)
_CYCLES: collections.deque = collections.deque(maxlen=50_000)
_DRAINS: collections.deque = collections.deque(
    maxlen=10_000
)  # (start_ns, end_ns) of drain passes
_CFG = {
    "hz": 0,
    "loop": 0,
    "prepare_only": 0,
    "on": 0,
    "off": 0,
    "out": "/tmp",
    "flush": 10.0,
    "depth": 48,
    "t0": 0,
}
_FAILED = [False]
_START_LOCK = threading.Lock()  # cold path only: the first wrapped call per process
# Prepare-only: GIL switch interval while inside a sampled prepare. CPython's default
# 5 ms lets short all-Python calls go unsampled and biases ticks toward GIL-releasing
# code; 200 us samples short calls more often.
_PREPARE_SWITCH_S = 0.0002


def _after_fork_in_child() -> None:
    # A fork while another thread held the init lock would leave it locked forever.
    global _START_LOCK
    _START_LOCK = threading.Lock()
    _TID[0] = None
    _IN_RB[0] = 0


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)
_GEN = [0]  # a restart (tests) retires the previous threads
_PID = [0]


def _duty_on(t_ns: int) -> bool:
    on, off = _CFG["on"], _CFG["off"]
    if on <= 0 or off <= 0:
        return True
    return ((t_ns - _CFG["t0"]) // 1_000_000_000) % (on + off) < on


def _sampler(tid: int, gen: int) -> None:
    period = 1.0 / _CFG["hz"]
    depth = _CFG["depth"]
    loop = _CFG["loop"]
    try:
        clk = time.pthread_getcpuclockid(tid)
    except Exception:  # noqa: BLE001
        clk = None
    get_frames = sys._current_frames
    while _GEN[0] == gen:
        now = time.perf_counter_ns()
        if not _duty_on(now):
            # off phase: sleep to the next "on" boundary so the baseline has no sampler wakeups
            on, off = _CFG["on"], _CFG["off"]
            into = ((now - _CFG["t0"]) / 1e9) % (on + off)
            time.sleep(min(0.5, max(0.001, on + off - into)))
            continue
        time.sleep(period)
        if _GEN[0] != gen:
            break
        if not _IN_RB[0] and not (loop and _LAST[0] is not None):
            continue  # loop mode: between wrapped calls = glue
        if not _duty_on(time.perf_counter_ns()):
            continue
        inv = _INV[0]
        f = None
        try:
            tag = _IN_RB[0]
            glue = loop and not tag
            if glue:
                tag = 80 + (_LIVE[0] or 11)
            w0, c0 = _ENTRY[
                0
            ]  # this call's entry (wall, thread CPU), written by the scheduler
            f = get_frames().get(tid)
            c1 = time.clock_gettime_ns(clk) if clk is not None else -1
            w1 = time.perf_counter_ns()
            stack = []
            while f is not None and len(stack) < depth:
                stack.append(f.f_code)
                f = f.f_back
            if glue:
                if _INV[0] != inv or _IN_RB[0]:
                    continue  # a wrapped call ran while reading: discard (TOCTOU)
                frac = -1.0  # no call entry to measure from
            else:
                if _INV[0] != inv or not _IN_RB[0]:
                    continue  # left run_batch while reading: discard (TOCTOU)
                # on-CPU share of this run_batch call so far (call entry -> this sample)
                frac = (c1 - c0) / (w1 - w0) if (clk is not None and w1 > w0) else -1.0
            _SAMPLES.append((w1, frac, tag, inv, tuple(stack)))
            _TICKS[0] += 1
        except Exception:  # noqa: BLE001
            pass
        finally:
            f = None  # never keep a scheduler frame (and its locals) alive across sleeps


def _name(co) -> str:
    return f"{os.path.basename(co.co_filename)}:{co.co_name}:{co.co_firstlineno}"


def _drain(pid: int, label: str, gen: int) -> None:
    path = os.path.join(_CFG["out"], f"pysample-{pid}.jsonl")
    names: dict = {}
    window = 0
    while _GEN[0] == gen:
        time.sleep(_CFG["flush"])
        if _GEN[0] != gen:
            break
        d0 = time.perf_counter_ns()
        try:
            agg: dict = {}
            n = 0
            while _SAMPLES:
                wall, frac, tag, inv, stack = _SAMPLES.popleft()
                n += 1
                frac = max(0.0, min(1.0, frac)) if frac >= 0 else None
                e = agg.setdefault((tag, stack), [0, 0.0, 0])
                e[0] += 1
                if frac is not None:
                    e[1] += frac
                    e[2] += 1
            cycles = []
            while _CYCLES:
                cycles.append(_CYCLES.popleft())
            loop_cycles = []
            while _LOOP_CYCLES:
                loop_cycles.append(_LOOP_CYCLES.popleft())
            drains = []
            while _DRAINS:
                drains.append(_DRAINS.popleft())
            if not n and not cycles and not loop_cycles:
                for d in drains:  # keep earlier drain spans for the next written record
                    _DRAINS.append(d)
                _DRAINS.append((d0, time.perf_counter_ns()))
                continue
            out = []
            for (tag, stack), v in agg.items():
                key = names.get(stack)
                if key is None:
                    key = names[stack] = ";".join(_name(c) for c in reversed(stack))
                out.append([tag, key, v[0], round(v[1], 3), v[2]])
            window += 1
            rec = {
                "label": label,
                "pid": pid,
                "window": window,
                "wall_ns": time.time_ns(),
                "mono_ns": time.perf_counter_ns(),
                "hz": _CFG["hz"],
                "duty": [_CFG["on"], _CFG["off"]],
                "samples": out,
                # cycle: [t0_ns, t1_ns, cpu_ns, tag, ticks, duty (1 on, 0 off, 2 mixed)]
                "cycles": cycles,
                # earlier drain passes [start_ns, end_ns]: exclude overlapping cycles
                "drains": drains,
            }
            if _CFG["loop"]:
                # loop-phase calls (41-51, 61-71), glue gaps (81-91), exchanges (101-111)
                rec["loop_cycles"] = loop_cycles
            with open(path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        except Exception:  # noqa: BLE001 - a diagnostic must never touch serving
            pass
        _DRAINS.append((d0, time.perf_counter_ns()))


def _start(scheduler) -> None:
    import gc

    # A GC triggered by the sampler's allocations runs gc.callbacks on the sampler thread;
    # a callback that logs or takes a Python lock the scheduler also uses could stall it.
    # Only jax's native cache collector (jax._src.lib._xla_gc_callback, no Python locks)
    # is allowed; anything else disables the sampler.
    unknown = [
        cb
        for cb in gc.callbacks
        if not (getattr(cb, "__module__", "") or "").startswith("jax")
    ]
    if unknown:
        raise RuntimeError(
            f"pysample: non-jax gc.callbacks present ({unknown!r}); sampler disabled"
        )
    tid = threading.get_ident()
    _CFG["t0"] = time.perf_counter_ns()
    try:
        label = f"tp={scheduler.tp_rank} dp={getattr(scheduler, 'dp_rank', None)}"
    except Exception:  # noqa: BLE001
        label = "tp=?"
        try:
            import torch.distributed as dist

            if dist.is_initialized():
                label = f"rank={dist.get_rank()}"
        except Exception:  # noqa: BLE001
            pass
    pid = os.getpid()
    os.makedirs(_CFG["out"], exist_ok=True)
    _GEN[0] += 1
    gen = _GEN[0]
    threading.Thread(
        target=_sampler, args=(tid, gen), name="pysample", daemon=True
    ).start()
    try:
        threading.Thread(
            target=_drain, args=(pid, label, gen), name="pysample-drain", daemon=True
        ).start()
    except Exception:
        _GEN[0] += 1  # retire the sampler that already started
        raise
    _PID[0] = os.getpid()
    _TID[0] = tid  # published only after both threads started


def sampled_run_batch(original, scheduler, batch, *args, **kwargs):
    """AROUND Scheduler.run_batch."""
    return _sampled(0, original, scheduler, batch, args, kwargs)


def sampled_process_batch_result(original, scheduler, batch, *args, **kwargs):
    """AROUND Scheduler.process_batch_result: the same tags + 20 (result delivery, lagged drains)."""
    return _sampled(20, original, scheduler, batch, args, kwargs)


def sampled_get_next_batch_to_run(original, scheduler, *args, **kwargs):
    """AROUND Scheduler.get_next_batch_to_run (loop mode): tag 40 + live tag."""
    plan = _sampled_loop(40, original, scheduler, args, kwargs)
    if plan is None or getattr(plan, "batch_to_run", 0) is None:
        _LIVE[0] = 11  # no batch this iteration: the rest of the loop is not a cycle
    return plan


def recorded_exchange_sync_rows(original, *args, **kwargs):
    """AROUND dp_attn.exchange_sync_rows (loop mode): one wall record, tag 100 + L."""
    if _LAST[0] is None or threading.get_ident() != _TID[0]:
        return original(*args, **kwargs)
    t0 = time.perf_counter_ns()
    c0 = time.thread_time_ns()
    k0 = _TICKS[0]
    try:
        return original(*args, **kwargs)
    finally:
        try:
            t1 = time.perf_counter_ns()
            _LOOP_CYCLES.append(
                (
                    t0,
                    t1,
                    time.thread_time_ns() - c0,
                    100 + (_LIVE[0] or 11),
                    _TICKS[0] - k0,
                    _duty_code(t0, t1),
                    _IN_RB[0],
                )
            )
        except Exception:  # noqa: BLE001 - the collective's result must stand
            pass


def sampled_ingest_requests(original, scheduler, *args, **kwargs):
    """AROUND Scheduler.ingest_requests (loop mode): tag 60 + live tag."""
    return _sampled_loop(60, original, scheduler, args, kwargs)


def sampled_prepare_for_extend(original, batch, *args, **kwargs):
    """AROUND ScheduleBatch.prepare_for_extend (prepare-only mode): tag 120 + requests."""
    if not _ready(None):
        return original(batch, *args, **kwargs)
    try:
        tag = 120 + min(len(batch.reqs), 8)
    except Exception:  # noqa: BLE001
        tag = 129
    # Only lower it (never raise a smaller interval, nested calls change nothing), and
    # restore only if nobody else changed it meanwhile.
    old = mine = None
    try:
        cur = sys.getswitchinterval()
        if cur > _PREPARE_SWITCH_S:
            sys.setswitchinterval(_PREPARE_SWITCH_S)
            old, mine = cur, sys.getswitchinterval()
    except Exception:  # noqa: BLE001 - sample with the current interval
        old = None
    try:
        return _run_tagged(tag, _CYCLES, original, (batch,) + args, kwargs)
    finally:
        if old is not None:
            try:
                if sys.getswitchinterval() == mine:
                    sys.setswitchinterval(old)
            except Exception:  # noqa: BLE001
                pass


def _sampled_loop(base, original, scheduler, args, kwargs):
    if not _ready(scheduler):
        return original(scheduler, *args, **kwargs)
    return _run_tagged(
        base + (_LIVE[0] or 11), _LOOP_CYCLES, original, (scheduler,) + args, kwargs
    )


def _ready(scheduler) -> bool:
    """True on the sampled (scheduler) thread once the sampler threads run."""
    tid = _TID[0]
    if tid is not None and _PID[0] != os.getpid():
        tid = _TID[0] = None  # forked after start: the threads did not survive
        _LAST[0] = None  # nor the parent's loop state or records
        _LIVE[0] = 0
        _IN_RB[0] = 0
        for q in (_SAMPLES, _CYCLES, _LOOP_CYCLES, _DRAINS):
            q.clear()
    if tid is None:
        if _FAILED[0]:
            return False
        try:
            with _START_LOCK:
                if _TID[0] is None:
                    _start(scheduler)
        except Exception as e:  # noqa: BLE001
            _FAILED[0] = True
            try:
                import logging

                logging.getLogger(__name__).warning("pysample disabled: %s", e)
            except Exception:  # noqa: BLE001
                pass
            return False
        tid = _TID[0]
    return threading.get_ident() == tid


def _sampled(base, original, scheduler, batch, args, kwargs):
    if not _ready(scheduler):
        return original(scheduler, batch, *args, **kwargs)
    try:
        n = len(batch.reqs)
        tag = 9 if batch.forward_mode.is_extend() else (min(n, 8) if n else 10)
    except Exception:  # noqa: BLE001
        tag = 10
    return _run_tagged(
        tag + base,
        _CYCLES,
        original,
        (scheduler, batch) + args,
        kwargs,
        live=tag if base == 0 else 0,
    )


def _duty_code(t0: int, t1: int) -> int:
    d0, d1 = _duty_on(t0), _duty_on(t1)
    short = min(_CFG["on"], _CFG["off"])
    mixed = d0 != d1 or (short > 0 and t1 - t0 >= short * 1_000_000_000)
    return 2 if mixed else int(d0)


def _run_tagged(tag, records, original, args, kwargs, live=0):
    try:
        t0 = time.perf_counter_ns()
        c0 = time.thread_time_ns()
    except Exception:  # noqa: BLE001 - a failing clock must not skip the call
        return original(*args, **kwargs)
    k0 = _TICKS[0]
    outer = (
        _IN_RB[0],
        _ENTRY[0],
    )  # nested call (e.g. a result processed inside run_batch)
    if not outer[0] and _LAST[0] is not None:
        # loop mode, top-level entry: the gap since the last top-level exit was glue
        try:
            g = _LAST[0]
            _LOOP_CYCLES.append(
                (
                    g[0],
                    t0,
                    c0 - g[1],
                    80 + (_LIVE[0] or 11),
                    k0 - g[2],
                    _duty_code(g[0], t0),
                )
            )
        except Exception:  # noqa: BLE001
            pass
    if live:  # after the glue record: the gap before run_batch is the old cycle's
        _LIVE[0] = live
    _ENTRY[0] = (t0, c0)
    _INV[0] += 1
    _IN_RB[0] = tag
    try:
        return original(*args, **kwargs)
    finally:
        # Bump on every exit, top level too: a sample whose tag was read before
        # this call (or inside it) must not be filed as glue afterwards.
        _INV[0] += 1
        if outer[0]:
            _ENTRY[0] = outer[1]
        _IN_RB[0] = outer[0]
        try:
            t1 = time.perf_counter_ns()
            c1 = time.thread_time_ns()
            k1 = _TICKS[0]
            records.append((t0, t1, c1 - c0, tag, k1 - k0, _duty_code(t0, t1)))
            if _CFG["loop"] and not outer[0]:
                _LAST[0] = (t1, c1, k1)
        except Exception:  # noqa: BLE001 - never replace the call's result
            pass


def configure() -> int:
    from sglang_tpu.envs import envs as tpu_envs

    try:
        hz = int(tpu_envs.SGLANG_TPU_DSV41_PYSAMPLE_HZ.get() or 0)
        if hz <= 0:
            return 0
        _CFG["loop"] = 1 if tpu_envs.SGLANG_TPU_DSV41_PYSAMPLE_LOOP.get() else 0
        _CFG["prepare_only"] = (
            1 if tpu_envs.SGLANG_TPU_DSV41_PYSAMPLE_PREPARE_ONLY.get() else 0
        )
        if _CFG["prepare_only"]:
            _CFG["loop"] = 0
        duty = (tpu_envs.SGLANG_TPU_DSV41_PYSAMPLE_DUTY.get() or "0,0").split(",")
        _CFG.update(
            hz=min(hz, 500),
            on=int(duty[0]) if duty and duty[0] else 0,
            off=int(duty[1]) if len(duty) > 1 and duty[1] else 0,
            out=tpu_envs.SGLANG_TPU_DSV41_PYSAMPLE_OUT.get()
            or os.path.join(os.environ.get("CDK_OUTPUT_DIR", "/tmp"), "pysample"),
        )
        return hz
    except Exception:  # noqa: BLE001 - a bad diagnostic setting must not break the hooks import
        return 0


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType

    if not configure():
        return []  # default: nothing registered
    if _CFG["prepare_only"]:
        return [
            (
                "sglang.srt.managers.schedule_batch.ScheduleBatch.prepare_for_extend",
                sampled_prepare_for_extend,
                HookType.AROUND,
            )
        ]
    return [
        (
            "sglang.srt.managers.scheduler.Scheduler.run_batch",
            sampled_run_batch,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler.process_batch_result",
            sampled_process_batch_result,
            HookType.AROUND,
        ),
    ] + (
        [
            (
                "sglang.srt.managers.scheduler.Scheduler.get_next_batch_to_run",
                sampled_get_next_batch_to_run,
                HookType.AROUND,
            ),
            (
                "sglang.srt.managers.scheduler.Scheduler.ingest_requests",
                sampled_ingest_requests,
                HookType.AROUND,
            ),
            (
                "sglang.srt.managers.scheduler_components.dp_attn.exchange_sync_rows",
                recorded_exchange_sync_rows,
                HookType.AROUND,
            ),
        ]
        if _CFG["loop"]
        else []
    )
