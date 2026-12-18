# SPDX-License-Identifier: Apache-2.0
"""CPU bit-exactness tests & micro-benchmarks for SGLANG_TPU_DSV41_HOST3_FAST
and the mega-v5a bundle fix (zero Pallas file edits)."""

from __future__ import annotations

import ast
import dataclasses
import pathlib
import statistics
import time
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.plugins.hook_registry import _wrap_fn
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu import compile_cache
from sglang_tpu.compilation import kv_handback, slot_metadata
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.envs import host3_fast_enabled, mega_v4_bitwise_flag
from sglang_tpu.experimental.sampling.sampling_batch_info import HostPaddedSamplingInfo
from sglang_tpu.experimental.speculative import (
    host_input_memo,
    relay_pad,
    spec_utils,
)
from sglang_tpu.hooks import cpu_pinning, lean_forward_isolation as lfi
from sglang_tpu.models.deepseek_v41 import (
    attention_backend as ab,
    draft_step_start,
    lean_verify,
)

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _read_env_host_launch() -> set[str]:
    src = (
        pathlib.Path(compile_cache.__file__).parent
        / "compilation"
        / "lowered_graph_cache.py"
    ).read_text()
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "ENV_HOST_LAUNCH":
                    assert isinstance(node.value, ast.Call)
                    return set(ast.literal_eval(node.value.args[0]))
    raise AssertionError("ENV_HOST_LAUNCH not found")


def test_host3_flag_default_off_and_unkeyed_in_both_caches():
    assert tpu_envs.SGLANG_TPU_DSV41_HOST3_FAST.get() is False
    assert host3_fast_enabled() is False
    assert "SGLANG_TPU_DSV41_HOST3_FAST" in compile_cache._ENV_FIELDS_NOT_KEYED
    assert "SGLANG_TPU_DSV41_HOST3_FAST" in _read_env_host_launch()
    with tpu_envs.SGLANG_TPU_DSV41_HOST3_FAST.override(True):
        assert host3_fast_enabled() is True


def test_mega_v5a_bundle_excludes_regressions_and_restores_v2_logic():
    restored = (
        tpu_envs.SGLANG_TPU_DSV41_DENSE_LIVE_PAGES_ONLY_WITH_SKIP,
        tpu_envs.SGLANG_TPU_DSV41_CSA2_SINK_IN_SMEM,
        tpu_envs.SGLANG_TPU_DSV41_SPARSE_LOGITS_PAIRED_STORE,
        tpu_envs.SGLANG_TPU_TWOSHOT_PER_PEER_READY,
        tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS_10,
    )
    # Default off
    for f in restored:
        assert f.get() is False

    # Bundle on: 5 V2_LOGIC_ENV flags turn on; explicit =0 disables.
    with tpu_envs.SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE.override(True):
        for f in restored:
            assert f.get() is True, f.name
            with f.override(False):
                assert f.get() is False, f.name


def test_host3_cpu_pinning_propagates_early_threads_and_local_numa_for_tp6():
    tp6_cpus = set(range(84, 98)) | set(range(196, 210))
    placed: dict[int, set[int]] = {}
    numa_calls: list[int] = []

    class _FakeLibNuma:
        def numa_available(self):
            return 0

        def numa_set_preferred(self, node_c):
            numa_calls.append(int(node_c.value))

    fake_parallel = SimpleNamespace(tp_size=8, tp_rank=6, nnodes=1, pp_size=1)
    orig_called: list[int] = []

    def _orig_set_affinity(rank_id: int):
        orig_called.append(rank_id)
        return "ok"

    with (
        tpu_envs.SGLANG_TPU_DSV41_HOST3_FAST.override(True),
        mock.patch(
            "sglang.srt.runtime_context.get_parallel", return_value=fake_parallel
        ),
        mock.patch.object(
            cpu_pinning.os,
            "sched_getaffinity",
            return_value=set(tp6_cpus),
            create=True,
        ),
        mock.patch.object(cpu_pinning.os, "cpu_count", return_value=224),
        mock.patch.object(
            cpu_pinning.os,
            "listdir",
            side_effect=lambda p: (
                ["500", "501", "502", "503"]
                if p == "/proc/self/task"
                else ["node1", "topology"]
            ),
        ),
        mock.patch.object(
            cpu_pinning.os,
            "sched_setaffinity",
            side_effect=lambda tid, cpus: placed.__setitem__(tid, set(cpus)),
            create=True,
        ),
        mock.patch.object(cpu_pinning.threading, "get_native_id", return_value=500),
        mock.patch(
            "sglang.srt.utils.numa_utils.get_libnuma", return_value=_FakeLibNuma()
        ),
        mock.patch("sglang.srt.utils.numa_utils._can_set_mempolicy", return_value=True),
    ):
        ret = cpu_pinning.bind_rank_cpu_set(_orig_set_affinity, 0)

    assert ret == "ok"
    assert orig_called == [6]
    # Main thread keeps its full disjoint 14p+14s mask (not narrowed before cpu_pin.py).
    assert 500 not in placed
    # All 3 early worker threads receive TP6's exact disjoint mask.
    assert placed == {501: tp6_cpus, 502: tp6_cpus, 503: tp6_cpus}
    # Socket 1 / NUMA node 1 preferred memory policy applied for TP6.
    assert numa_calls == [1]


def test_host3_pin_scheduler_main_thread_avoids_vfio_irq_core():
    allowed = {84, 85, 86, 196, 197, 198}
    placed: dict[int, set[int]] = {}
    with (
        tpu_envs.SGLANG_TPU_ENABLE_SCHEDULER_THREAD_PINNING.override(True),
        tpu_envs.SGLANG_TPU_DSV41_HOST3_FAST.override(True),
        mock.patch.object(
            cpu_pinning.os, "sched_getaffinity", return_value=set(allowed), create=True
        ),
        mock.patch.object(cpu_pinning.os, "cpu_count", return_value=224),
        mock.patch.object(cpu_pinning.os, "listdir", return_value=["100", "101"]),
        mock.patch.object(
            cpu_pinning.os,
            "sched_setaffinity",
            side_effect=lambda tid, cpus: placed.__setitem__(tid, set(cpus)),
            create=True,
        ),
        mock.patch.object(cpu_pinning.threading, "get_native_id", return_value=100),
        mock.patch.object(cpu_pinning, "_core_of", side_effect=lambda c: {c, c + 112}),
        mock.patch.object(cpu_pinning, "_active_vfio_irq_cpus", return_value={84, 197}),
    ):
        cpu_pinning.pin_scheduler_main_thread(object())
    # Core 84 (IRQ on 84) and core 85 (IRQ on sibling 197) skipped -> core 86 chosen!
    assert placed[0] == {86}
    assert placed[101] == {84, 85, 196, 197}


def test_host3_sampling_info_copy_for_forward_bitwise():
    class _FakeOrch:
        is_required = False

    info = HostPaddedSamplingInfo(
        temperatures=torch.ones((1, 1)),
        top_ps=torch.ones((1,)),
        top_ks=torch.ones((1,), dtype=torch.int32),
        min_ps=torch.zeros((1,)),
        is_all_greedy=True,
        is_any_greedy=True,
        need_top_k_sampling=False,
        need_top_p_sampling=False,
        need_min_p_sampling=False,
        npu_top_k_top_p_eligible=True,
        vocab_size=129280,
        grammars=None,
        penalizer_orchestrator=_FakeOrch(),
        host_pad_bs=lambda b: b,
        real_batch_size=1,
    )
    with tpu_envs.SGLANG_TPU_DSV41_HOST3_FAST.override(False):
        ref = info.copy_for_forward()
    with tpu_envs.SGLANG_TPU_DSV41_HOST3_FAST.override(True):
        fast = info.copy_for_forward()

    assert type(fast) is type(ref) is HostPaddedSamplingInfo
    assert fast.penalizer_orchestrator is None
    assert fast.__dict__.keys() == ref.__dict__.keys()
    for k in ref.__dict__:
        rv, fv = ref.__dict__[k], fast.__dict__[k]
        if isinstance(rv, torch.Tensor):
            assert fv is rv
        else:
            assert fv == rv, (k, fv, rv)


def test_host3_lean_forward_isolation_exact_equivalence():
    names = [f.name for f in dataclasses.fields(ScheduleBatch)]

    class _Algo:
        def is_none(self):
            return False

    class _SI:
        def __init__(self, tag):
            self.tag = tag

        def copy_for_forward(self):
            return _SI(self.tag + "/fwd")

    def _make_batch():
        b = object.__new__(ScheduleBatch)
        for i, n in enumerate(names):
            object.__setattr__(b, n, f"v{i}")
        b.spec_algorithm = _Algo()
        b.sampling_info = _SI("s0")
        return b

    def _make_sched():
        s = object.__new__(Scheduler)
        s.batch_record_ct = 0
        s.batch_record_buf = [None, None]
        s.uocr_runtime = None
        return s

    with tpu_envs.SGLANG_TPU_LEAN_FORWARD_ISOLATION.override(True):
        ((target, hook, kind),) = lfi.hook_specs()
    wrapped = _wrap_fn(Scheduler._forward_isolation, hook, kind)

    b0, s0 = _make_batch(), _make_sched()
    b1, s1 = _make_batch(), _make_sched()

    with tpu_envs.SGLANG_TPU_DSV41_HOST3_FAST.override(False):
        with wrapped(s0, b0, overlap=True):
            assert b0.sampling_info.tag == "s0/fwd"
            b0.input_ids = "mutated_ids"
            b0.out_cache_loc = "mutated_loc"
    with tpu_envs.SGLANG_TPU_DSV41_HOST3_FAST.override(True):
        with wrapped(s1, b1, overlap=True):
            assert b1.sampling_info.tag == "s0/fwd"
            b1.input_ids = "mutated_ids"
            b1.out_cache_loc = "mutated_loc"

    assert b0.__dict__.keys() == b1.__dict__.keys()
    for k in names:
        v0, v1 = getattr(b0, k), getattr(b1, k)
        if k == "sampling_info":
            assert v0.tag == v1.tag == "s0"
        elif k != "spec_algorithm":
            assert v0 == v1
    assert s0.batch_record_ct == s1.batch_record_ct == 1
    assert len(s0.batch_record_buf[1][1]) == len(s1.batch_record_buf[1][1]) == len(names)
    for k, r0, r1 in zip(names, s0.batch_record_buf[1][1], s1.batch_record_buf[1][1]):
        if k == "sampling_info":
            assert r0.tag == r1.tag == "s0/fwd"
        elif k != "spec_algorithm":
            assert r0 == r1


def test_host3_padded_stage_window_numpy_fast_bit_exact():
    out_fast = np.zeros((4, 13), dtype=np.int32)
    out_ref = np.zeros((4, 13), dtype=np.int32)
    prev_bs = 0
    for bs in (4, 2, 1, 3, 1, 2):
        rows = np.arange(bs * 12, dtype=np.int64).reshape(bs, 12) + bs * 100
        col = np.arange(bs, dtype=np.int64) + 70000
        spec_utils._stage_window_numpy(out_ref, rows, col)
        prev_bs = spec_utils._stage_window_numpy_fast(out_fast, rows, col, prev_bs)
        assert np.array_equal(out_fast, out_ref), f"mismatch at bs={bs}"

    # Overflow raises ValueError identically.
    bad = np.array([[1 << 40] * 12], dtype=np.int64)
    with pytest.raises(ValueError, match="out of range"):
        spec_utils._stage_window_numpy_fast(out_fast, bad, np.array([1], dtype=np.int64), prev_bs)


def test_host3_max_kv_len_and_row_plan_stale_exact():
    vi = SimpleNamespace(
        seq_lens_cpu=torch.tensor([66048, 66100], dtype=torch.int64),
        host_len_slack=6,
    )
    with tpu_envs.SGLANG_TPU_SPEC_HOST_INPUT_MEMO.override(True):
        with host_input_memo.step_scope(vi):
            t_pad, _ = host_input_memo.kv_lens_after_rows(vi, 6, 4)
            mx = host_input_memo.max_kv_len_after_rows(vi, 6, 4)
            assert mx == int(t_pad.max()) == 66112

    full_dev = torch.zeros((4, 256), dtype=torch.int32)
    full_host = torch.zeros((4, 256), dtype=torch.int32)
    buf = torch.zeros((24,), dtype=torch.int32)
    swa = torch.zeros((8,), dtype=torch.int32)
    tables = SimpleNamespace(
        req_pool_indices=torch.tensor([1, 2, 0, 0], dtype=torch.int64),
        full_pages=full_host,
        full_pages_device=full_dev,
        swa_pages=None,
        index_pages={},
        bound_tokens=70000,
    )
    plan = ab._RowPlan(
        tables=tables,
        table_versions=ab._slot_table_versions(tables),
        layout=None,
        buffers=(buf,),
        buffer_versions=(buf._version,),
        layout_str="k",
        rows_key=(),
        ratios=(),
        ring_gate_tokens=68000,
        swa=swa,
        swa_version=swa._version,
        swa_values=(0, 0, 0, 0),
    )
    fb = ab._LeanRowFields(torch.tensor([66112, 66060, 0, 0], dtype=torch.int64), None)
    why_ref, _ = ab._row_plan_stale(plan, fb, tables, swa, (1, 2, 0, 0))
    why_fast, _ = ab._row_plan_stale(
        plan, ab._LeanRowFields(None, None), tables, swa, (1, 2, 0, 0), longest_kv=66112
    )
    assert why_ref is None and why_fast is None

    # Exceeds ring_gate_tokens -> kv_bound on both
    fb_hi = ab._LeanRowFields(torch.tensor([69000, 66060, 0, 0], dtype=torch.int64), None)
    assert ab._row_plan_stale(plan, fb_hi, tables, swa, (1, 2, 0, 0))[0] == "kv_bound"
    assert (
        ab._row_plan_stale(
            plan, ab._LeanRowFields(None, None), tables, swa, (1, 2, 0, 0), longest_kv=69000
        )[0]
        == "kv_bound"
    )

    # In-place mutation detected identically
    buf.add_(1)
    assert ab._row_plan_stale(plan, fb, tables, swa, (1, 2, 0, 0))[0] == "written"


def test_host3_share_step_args_and_lean_verify_getter_exact():
    t0, t1, t2, t3 = (torch.zeros(2) for _ in range(4))
    step_args = (t0, t1, 5, t2, True)
    relay_args = (t3, t1, "x", t0, t2, 9)
    with tpu_envs.SGLANG_TPU_DSV41_HOST3_FAST.override(False):
        r0, s0 = relay_pad.share_step_args(relay_args, step_args)
    with tpu_envs.SGLANG_TPU_DSV41_HOST3_FAST.override(True):
        r1, s1 = relay_pad.share_step_args(relay_args, step_args)
    assert s0 == s1 == "1=1,3=0,4=3"
    assert len(r0) == len(r1) and all(a is b for a, b in zip(r0, r1))

    # Specialized _getter across 0, 1, 2, 3-step paths
    roots = (
        t0,
        SimpleNamespace(a=t1, seq=(t2, SimpleNamespace(z=t3))),
        [None, SimpleNamespace(k=[t0, t1])],
    )
    paths = [
        (0, ()),
        (1, (("a", "a"),)),
        (1, (("a", "seq"), ("i", 0))),
        (1, (("a", "seq"), ("i", 1), ("a", "z"))),
        (2, (("i", 1), ("a", "k"), ("i", 1))),
        (2, (("i", 0), ("a", "missing"))),
        (2, (("i", 9),)),
    ]
    expected = [t0, t1, t2, t3, t1, None, None]
    for src, exp in zip(paths, expected):
        g = lean_verify._getter(src)
        assert g.source == src
        assert g(roots) is exp


def test_host3_kv_handback_lean_refcount_swap_exact():
    class _Pool:
        supports_kv_swap = True

        def __init__(self, n=40):
            self.tensors = [torch.full((4,), float(i)) for i in range(n)]

        def get_state(self):
            return list(self.tensors)

        def set_state(self, state):
            self.tensors = list(state)

    pool = _Pool(40)
    hb = kv_handback.KVHandback(pool, lean=True, defer_drop=False)
    for step in range(4):
        state = pool.get_state()
        updates = [torch.full((4,), float(step * 100 + i)) for i in range(40)]
        hb(state, updates)
        assert hb.copied == 0
        assert hb.swapped == 40 * (step + 1)
    assert hb.fast_checks == 40 * 3
    for i, t in enumerate(pool.tensors):
        assert torch.equal(t, torch.full((4,), float(300 + i)))


def test_host3_cpu_microbenchmarks_report():
    """Measure before (HOST3_FAST=0) vs after (HOST3_FAST=1) on every host3 cut."""
    N = 400

    def _bench(fn, n=N):
        # warmup
        for _ in range(20):
            fn()
        samples = []
        for _ in range(5):
            t0 = time.perf_counter_ns()
            for _ in range(n):
                fn()
            samples.append((time.perf_counter_ns() - t0) / 1e3 / n)
        return statistics.median(samples)

    # 1. HostPaddedSamplingInfo.copy_for_forward
    class _FakeOrch:
        is_required = False

    si = HostPaddedSamplingInfo(
        temperatures=torch.ones((1, 1)),
        top_ps=torch.ones((1,)),
        top_ks=torch.ones((1,), dtype=torch.int32),
        min_ps=torch.zeros((1,)),
        is_all_greedy=True,
        is_any_greedy=True,
        need_top_k_sampling=False,
        need_top_p_sampling=False,
        need_min_p_sampling=False,
        npu_top_k_top_p_eligible=True,
        vocab_size=129280,
        grammars=None,
        penalizer_orchestrator=_FakeOrch(),
        host_pad_bs=lambda b: b,
        real_batch_size=1,
    )
    with tpu_envs.SGLANG_TPU_DSV41_HOST3_FAST.override(False):
        t_si_off = _bench(si.copy_for_forward)
    with tpu_envs.SGLANG_TPU_DSV41_HOST3_FAST.override(True):
        t_si_on = _bench(si.copy_for_forward)

    # 2. lean_forward_isolation
    names = [f.name for f in dataclasses.fields(ScheduleBatch)]

    class _Algo:
        def is_none(self):
            return False

    b = object.__new__(ScheduleBatch)
    for i, name in enumerate(names):
        object.__setattr__(b, name, f"v{i}")
    b.spec_algorithm = _Algo()
    b.sampling_info = si
    s = object.__new__(Scheduler)
    s.batch_record_ct = 0
    s.batch_record_buf = [None, None]
    s.uocr_runtime = None
    with tpu_envs.SGLANG_TPU_LEAN_FORWARD_ISOLATION.override(True):
        ((_, hook, kind),) = lfi.hook_specs()
    wrapped = _wrap_fn(Scheduler._forward_isolation, hook, kind)

    def _run_iso():
        with wrapped(s, b, overlap=True):
            b.input_ids = "x"
            b.out_cache_loc = "y"

    with tpu_envs.SGLANG_TPU_DSV41_HOST3_FAST.override(False):
        t_iso_off = _bench(_run_iso)
    with tpu_envs.SGLANG_TPU_DSV41_HOST3_FAST.override(True):
        t_iso_on = _bench(_run_iso)

    # 3. Direct-compile tuple pack (1300 model inputs + 80 kv + 20 leaves)
    m_in = tuple(range(1300))
    kv_in = list(range(80))
    lv_in = list(range(20))
    t_pack_off = _bench(lambda: m_in + tuple(kv_in) + tuple(lv_in))
    t_pack_on = _bench(lambda: (*m_in, *kv_in, *lv_in))

    # 4. share_step_args
    ts = [torch.zeros(2) for _ in range(10)]
    step_a = tuple(ts[:6]) + (5, True)
    relay_a = (ts[6], ts[1], ts[7], ts[0], ts[3], ts[8], ts[2], ts[9])
    with tpu_envs.SGLANG_TPU_DSV41_HOST3_FAST.override(False):
        t_share_off = _bench(lambda: relay_pad.share_step_args(relay_a, step_a))
    with tpu_envs.SGLANG_TPU_DSV41_HOST3_FAST.override(True):
        t_share_on = _bench(lambda: relay_pad.share_step_args(relay_a, step_a))

    # 5. _row_plan_stale with longest_kv vs padded_kv_lens_after_rows tensor alloc
    vi = SimpleNamespace(
        seq_lens_cpu=torch.tensor([66048], dtype=torch.int64),
        host_len_slack=6,
    )
    full_dev = torch.zeros((1, 256), dtype=torch.int32)
    full_host = torch.zeros((1, 256), dtype=torch.int32)
    bufs = tuple(torch.zeros((6,), dtype=torch.int32) for _ in range(6))
    swa = torch.zeros((8,), dtype=torch.int32)
    tables = SimpleNamespace(
        req_pool_indices=torch.tensor([1], dtype=torch.int64),
        full_pages=full_host,
        full_pages_device=full_dev,
        swa_pages=None,
        index_pages={},
        bound_tokens=70000,
    )
    plan = ab._RowPlan(
        tables=tables,
        table_versions=ab._slot_table_versions(tables),
        layout=None,
        buffers=bufs,
        buffer_versions=tuple(t._version for t in bufs),
        layout_str="k",
        rows_key=(),
        ratios=(),
        ring_gate_tokens=68000,
        swa=swa,
        swa_version=swa._version,
        swa_values=(0,),
    )
    with tpu_envs.SGLANG_TPU_SPEC_HOST_INPUT_MEMO.override(True):
        with host_input_memo.step_scope(vi):
            t_rp_off = _bench(
                lambda: ab._row_plan_stale(
                    plan,
                    ab._LeanRowFields(
                        host_input_memo.kv_lens_after_rows(vi, 6, 1)[0], None
                    ),
                    tables,
                    swa,
                    (1,),
                )
            )
            t_rp_on = _bench(
                lambda: ab._row_plan_stale(
                    plan,
                    ab._LeanRowFields(None, None),
                    tables,
                    swa,
                    (1,),
                    longest_kv=host_input_memo.max_kv_len_after_rows(vi, 6, 1),
                )
            )

    print(
        f"\n[HOST3_MICROBENCH us/call] "
        f"copy_for_forward: {t_si_off:.2f} -> {t_si_on:.2f} | "
        f"lean_isolation: {t_iso_off:.2f} -> {t_iso_on:.2f} | "
        f"tuple_pack_1400: {t_pack_off:.2f} -> {t_pack_on:.2f} | "
        f"share_step_args: {t_share_off:.2f} -> {t_share_on:.2f} | "
        f"row_plan_stale+kv: {t_rp_off:.2f} -> {t_rp_on:.2f}"
    )
    assert t_si_on < t_si_off
    assert t_iso_on < t_iso_off
    assert t_rp_on < t_rp_off


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
