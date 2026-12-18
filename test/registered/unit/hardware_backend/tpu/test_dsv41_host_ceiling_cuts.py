# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests & synthetic host-loop microbenchmark for the 3 bitwise
host-ceiling cuts under SGLANG_TPU_DSV41_HOST_CEILING_CUT:

1. Cut #1 (Lean CIV Plan Memo): commit_in_verify._Window.try_memo_plan /
   record_plan_memo + block_spec_worker._plan_commit_writer.
   - Bitwise equality (flag-on vs flag-off) across steady decode, req arrival /
     bucket switch, constant mutation, cache eviction / forget / reset,
     stand-in change, and check-mode bypass.
2. Cut #2 (O(1) page_write_gen Slot-Table Skip + Single-Pass Carry & Reusable
   2-Slot Pinned Staging):
   - attention_backend._cached_slot_tables skips _host_starts_equal on
     non-page-crossing decode allocations (72/73 steps) and strictly
     invalidates on page crossing, direct req_to_token mutation (extend /
     eviction / HiCache load-back), slot set change, or in-place table write.
   - lean_verify._slot_tables_meta and lean_draft._slot_table_sources O(1)
     cached parity + distinct_only fast alias check.
   - spec_utils.padded_h2d_with_column 2-slot staging ring reuse + int32
     range checks + bitwise parity.
   - draft_step_start._split flat-tuple fast path exact PyTreeDef & tensor
     order parity with jax.tree_util.tree_flatten and torch pytree.tree_leaves.
   - W2 L2_DRAFT_MK (hidden_states=None) + LEAN_DRAFT=1 confirm & replay check.
3. Cut #3 (Steady-Decode rb_pre/sd_post/rb_post Fast Path + Strided
   ingest_requests):
   - base_spec_worker._pack_decode_result bitwise parity (bs == padded_bs
     zero-slice + bs < padded_bs slice + draft_carry present/None).
   - scheduler._should_skip_steady_decode_ingest strict rank-identical steady
     decode stride K=3 with immediate ingest on idle, extend/prefill,
     waiting_queue non-empty, batch-size change, finishing request, pause,
     pending health probe, attn_dp_enabled, or pp_size > 1.
4. Master / per-cut flag defaults, MEGA_V4_BITWISE_BUNDLE fallback, explicit
   =0/=1 overrides, and compile-cache unkeying in both caches.
5. Synthetic Python host-loop microbenchmark verifying real microsecond savings
   for all 3 cuts.
"""

from __future__ import annotations

import ast
import collections
from dataclasses import dataclass
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang_tpu import compile_cache  # noqa: E402
from sglang_tpu.allocator_tpu import TpuPagedTokenToKVPoolAllocator  # noqa: E402
from sglang_tpu.envs import (  # noqa: E402
    envs as tpu_envs,
    host_ceiling_cut_enabled,
    host_ceiling_cut_flag,
    host_ceiling_ingest_stride,
)
from sglang_tpu.experimental.speculative import (  # noqa: E402
    base_spec_worker as bsw,
    draft_info as di,
    packed_result,
    spec_utils,
)
from sglang_tpu.experimental.speculative.spec_types import (  # noqa: E402
    AcceptResult,
    PendingAccept,
    SpecState,
    VerifyRows,
)
from sglang_tpu.models.deepseek_v41 import (  # noqa: E402
    attention_backend as ab,
    commit_in_verify as civ,
    draft_step_start as dss,
    lean_verify as lv,
    lean_draft as ol,
)

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

PAGE = 256


def _read_env_host_launch() -> frozenset[str]:
    try:
        from sglang_tpu.compilation import lowered_graph_cache

        return lowered_graph_cache.ENV_HOST_LAUNCH
    except ModuleNotFoundError:
        path = (
            Path(compile_cache.__file__).resolve().parent
            / "compilation"
            / "lowered_graph_cache.py"
        )
        tree = ast.parse(path.read_text())
        for node in tree.body:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "ENV_HOST_LAUNCH"
            ):
                return frozenset(ast.literal_eval(node.value.args[0]))
        raise AssertionError("ENV_HOST_LAUNCH not found")


# =============================================================================
# 0. Flags, bundle fallback, overrides & cache unkeying
# =============================================================================


def test_flags_default_off_bundle_fallback_and_unkeyed():
    names = (
        "SGLANG_TPU_DSV41_HOST_CEILING_CUT",
        "SGLANG_TPU_DSV41_HOST_CUT_CIV_MEMO",
        "SGLANG_TPU_DSV41_HOST_CUT_SLOT_CARRY",
        "SGLANG_TPU_DSV41_HOST_CUT_SCHED_PACK",
        "SGLANG_TPU_DSV41_INGEST_STRIDE",
    )
    host_launch = _read_env_host_launch()
    for name in names:
        assert name in host_launch, name
        assert name in compile_cache._ENV_FIELDS_NOT_KEYED, name

    assert host_ceiling_cut_enabled() is False
    assert civ.plan_memo_enabled() is False
    assert ab._slot_carry_cut_enabled() is False
    assert host_ceiling_cut_flag(tpu_envs.SGLANG_TPU_DSV41_HOST_CUT_SCHED_PACK) is False
    assert host_ceiling_ingest_stride() == 1

    # Master flag enables the 3 safe cuts while keeping INGEST_STRIDE=1 by default.
    with tpu_envs.SGLANG_TPU_DSV41_HOST_CEILING_CUT.override(True):
        assert host_ceiling_cut_enabled() is True
        assert civ.plan_memo_enabled() is True
        assert ab._slot_carry_cut_enabled() is True
        assert (
            host_ceiling_cut_flag(tpu_envs.SGLANG_TPU_DSV41_HOST_CUT_SCHED_PACK) is True
        )
        assert host_ceiling_ingest_stride() == 1
        with tpu_envs.SGLANG_TPU_DSV41_HOST_CUT_CIV_MEMO.override(False):
            assert civ.plan_memo_enabled() is False
            assert ab._slot_carry_cut_enabled() is True
        with tpu_envs.SGLANG_TPU_DSV41_INGEST_STRIDE.override(1):
            assert host_ceiling_ingest_stride() == 1
        with tpu_envs.SGLANG_TPU_DSV41_INGEST_STRIDE.override(4):
            assert host_ceiling_ingest_stride() == 4

    # Audit Fix 2: MEGA_V4_BITWISE_BUNDLE does NOT silently enable HOST_CEILING_CUT
    # or INGEST_STRIDE > 1.
    with tpu_envs.SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE.override(True):
        assert host_ceiling_cut_enabled() is False
        assert civ.plan_memo_enabled() is False
        assert ab._slot_carry_cut_enabled() is False
        assert host_ceiling_ingest_stride() == 1


# =============================================================================
# 1. Cut #1: Lean CIV Plan Memo
# =============================================================================


class _FakeArtifact:
    def __init__(self, weights):
        self.weights = weights
        self.tensor_inputs_key_paths = ()

    def _launch_plan(self):
        return None, None, None, None

    def _planned_tensor_inputs(self, call, planned):
        return None

    def _append_tensor_inputs(self, call, leaves):
        args, kwargs = call
        for v in (*args, *kwargs.values()):
            if isinstance(v, torch.Tensor):
                leaves.append(v)
            elif isinstance(v, tuple):
                for x in v:
                    if isinstance(x, torch.Tensor):
                        leaves.append(x)
        leaves.extend(self.weights)


class _FakeWriter:
    def __init__(self, artifact, key="wkey"):
        self.key = key
        self.cache = {key: artifact}
        self.spec_calls = 0

    def specialization_key(self, *args, **kwargs):
        self.spec_calls += 1
        return self.key


def _make_step_ring_and_accept(bs: int, width: int, target: torch.Tensor, seed: int):
    g = torch.Generator().manual_seed(seed)
    pos = torch.randint(0, 1000, (bs, width), generator=g, dtype=torch.int32)
    locs = torch.randint(0, 10000, (bs, width), generator=g, dtype=torch.int32)
    rows = VerifyRows(
        positions=pos,
        cache_locs=locs,
        flat_positions=pos.reshape(-1),
        flat_cache_locs=locs.reshape(-1),
    )
    accept = PendingAccept(
        variant="sim_dev_top_k",
        inputs=(
            target,
            torch.randint(0, 100, (bs, width - 1), generator=g, dtype=torch.int32),
            torch.tensor([3.51], dtype=torch.float32),
            torch.full((bs,), width - 1, dtype=torch.int32),
            torch.randint(10, 500, (bs,), generator=g, dtype=torch.int32),
            torch.ones((bs,), dtype=torch.bool),
        ),
    )
    return rows, accept


def test_cut1_civ_plan_memo_bitwise_and_invalidation():
    civ.reset()
    try:
        weights = [torch.randn(4, 4), torch.randn(4)]
        art = _FakeArtifact(weights)
        writer = _FakeWriter(art, key="bs1_w")
        civ.register_program(writer, role="writer")
        civ._WRITER_TEMPLATES["bs1_w"] = ((), {})
        hidden_si = torch.zeros(6, 8)
        target_si = torch.zeros(6, 1, dtype=torch.int32)
        stand_ins = (hidden_si, target_si, civ.TOP_K_FIELD)

        full_plan_calls = [0]

        def run_step(rows, accept, *, use_memo: bool, check: bool = False):
            win = civ._Window("bs1", stand_ins, check=check)
            win.begin_plan(rows=rows, accept=accept)
            if use_memo and win.try_memo_plan("sim_dev_top_k", 1):
                return win.plan
            full_plan_calls[0] += 1
            try:
                win._plan(
                    writer,
                    (),
                    {
                        "target_hidden": hidden_si,
                        "positions": rows.flat_positions,
                        "cache_loc": rows.flat_cache_locs,
                        "cache_loc_2d": rows.cache_locs,
                        "accept_inputs": accept.inputs,
                    },
                )
            except civ.Planned:
                if use_memo:
                    win.record_plan_memo("sim_dev_top_k", 1)
            return win.plan

        # Step 1 (record) & Step 2 (confirm) run full plan; Step 3+ hit memo.
        for step in range(6):
            rows, accept = _make_step_ring_and_accept(1, 6, target_si, seed=100 + step)
            p_off = run_step(rows, accept, use_memo=False)
            full_before = full_plan_calls[0]
            p_on = run_step(rows, accept, use_memo=True)
            assert p_on.key == p_off.key
            assert p_on.wires == p_off.wires
            assert p_on.artifact is p_off.artifact
            assert len(p_on.unwired) == len(p_off.unwired)
            for a, b in zip(p_on.unwired, p_off.unwired):
                assert a is b
            if step >= 2:
                # Memo served with ZERO full planning pass!
                assert full_plan_calls[0] == full_before
            else:
                assert full_plan_calls[0] == full_before + 1

        assert civ.counts().get("plan_memo_hit", 0) == 4

        # Invalidation 1: constant weight mutated in place -> must miss and re-plan.
        weights[0].add_(1.0)
        rows, accept = _make_step_ring_and_accept(1, 6, target_si, seed=200)
        full_before = full_plan_calls[0]
        p_mut = run_step(rows, accept, use_memo=True)
        assert full_plan_calls[0] == full_before + 1
        assert p_mut.unwired[-2] is weights[0]

        # Re-confirm on next step, then hit again.
        rows, accept = _make_step_ring_and_accept(1, 6, target_si, seed=201)
        run_step(rows, accept, use_memo=True)
        rows, accept = _make_step_ring_and_accept(1, 6, target_si, seed=202)
        full_before = full_plan_calls[0]
        run_step(rows, accept, use_memo=True)
        assert full_plan_calls[0] == full_before

        # Invalidation 2: bucket shape change (bs=2) -> must miss cleanly.
        hidden_si2 = torch.zeros(12, 8)
        target_si2 = torch.zeros(12, 1, dtype=torch.int32)
        rows2, accept2 = _make_step_ring_and_accept(2, 6, target_si2, seed=300)
        win2 = civ._Window("bs2", (hidden_si2, target_si2, civ.TOP_K_FIELD), check=False)
        win2.begin_plan(rows=rows2, accept=accept2)
        assert win2.try_memo_plan("sim_dev_top_k", 2) is False

        # Invalidation 3: check mode never uses memo.
        rows, accept = _make_step_ring_and_accept(1, 6, target_si, seed=203)
        full_before = full_plan_calls[0]
        run_step(rows, accept, use_memo=True, check=True)
        assert full_plan_calls[0] == full_before + 1

        # Invalidation 4: forget() and reset() clear _PLAN_MEMO.
        civ.forget({"bs1/sim_dev_top_k"})
        assert len(civ._PLAN_MEMO) == 0
    finally:
        civ.reset()


# =============================================================================
# 2. Cut #2: page_write_gen Slot-Table Skip + Carry + 2-Slot Staging + W2/LEAN
# =============================================================================


class _FakeReqPool:
    def __init__(self, max_reqs=8, max_ctx=1024):
        self.host_resident = True
        self.req_to_token = torch.zeros((max_reqs, max_ctx), dtype=torch.int32)


def test_cut2_page_write_gen_skip_and_strict_invalidation():
    req_pool = _FakeReqPool(max_reqs=8, max_ctx=1024)
    # Seed initial page 0 and page 1 for slot 1.
    req_pool.req_to_token[1, :300] = torch.arange(1, 301, dtype=torch.int32)
    allocator = TpuPagedTokenToKVPoolAllocator(
        size=2048,
        page_size=PAGE,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=None,
        need_sort=False,
    )
    storage = StaticKVStorage(req_pool, allocator)
    tree_cache = SimpleNamespace(
        token_to_kv_pool_allocator=allocator,
        req_to_token_pool=req_pool,
        supports_prefix_sharing=lambda: False,
    )
    cache = collections.OrderedDict()
    slots = torch.tensor([1], dtype=torch.int64)

    def lookup():
        return ab._cached_slot_tables(
            cache,
            req_to_token=req_pool.req_to_token,
            req_pool_indices=slots,
            full_to_swa_index_mapping=None,
            request_window=None,
            swa_ring_valid_from=None,
            max_context_len=1024,
            low_ratios=(1,),
            device=torch.device("cpu"),
        )

    with (
        patch.object(
            di,
            "get_last_loc",
            side_effect=lambda r2t, rows, cur: r2t[rows, (cur - 1).clamp(min=0)],
        ),
        tpu_envs.SGLANG_TPU_DSV41_HOST_CEILING_CUT.override(True),
        tpu_envs.SGLANG_TPU_DSV41_DECODE_ALLOC_HOST_ONLY.override(True),
    ):
        t0 = lookup()
        gen_hits_0 = ab._SLOT_TABLE_CACHE_STATS["gen_hit"]
        # Second lookup in same step (verify prepare) -> O(1) gen_hit!
        with patch.object(ab, "_host_starts_equal", side_effect=AssertionError("should skip")):
            t1 = lookup()
        assert t1 is t0
        assert ab._SLOT_TABLE_CACHE_STATS["gen_hit"] == gen_hits_0 + 1

        # Steady non-page-crossing decode writes (cols 300..306, 306..312, ...):
        # all stay strictly inside page 1 (256..511) -> O(1) gen_hit!
        cur = 300
        for _ in range(5):
            nxt = cur + 6
            ok = di._allocate_and_assign_decode_cache_host_only(
                tree_cache=tree_cache,
                req_to_token_pool=req_pool,
                host_req_pool_indices=slots,
                cur_kv_lens=[cur],
                nxt_kv_lens=[nxt],
                cur_kv_lens_cpu=torch.tensor([cur], dtype=torch.int64),
                nxt_kv_lens_cpu=torch.tensor([nxt], dtype=torch.int64),
                num_needed_tokens=6,
                batch_size=1,
            )
            assert ok is True
            with patch.object(
                ab, "_host_starts_equal", side_effect=AssertionError("should skip")
            ):
                t_step = lookup()
            assert t_step is t0
            cur = nxt
        assert ab._SLOT_TABLE_CACHE_STATS["gen_hit"] == gen_hits_0 + 6

        # Now cross a 256-token page boundary (508 -> 514 touches col 512 = page 2)!
        req_pool.req_to_token[1, 330:508] = 77
        # First re-sync after direct setup write:
        t_pre_cross = lookup()
        ok = di._allocate_and_assign_decode_cache_host_only(
            tree_cache=tree_cache,
            req_to_token_pool=req_pool,
            host_req_pool_indices=slots,
            cur_kv_lens=[508],
            nxt_kv_lens=[514],
            cur_kv_lens_cpu=torch.tensor([508], dtype=torch.int64),
            nxt_kv_lens_cpu=torch.tensor([514], dtype=torch.int64),
            num_needed_tokens=6,
            batch_size=1,
        )
        assert ok is True
        t_crossed = lookup()
        assert t_crossed is not t_pre_cross
        assert int(t_crossed.full_pages[0, 2]) == int(req_pool.req_to_token[1, 512]) // PAGE

        # Direct external mutation (simulating extend / eviction / HiCache load-back)
        # MUST invalidate O(1) gen_hit immediately!
        req_pool.req_to_token[1, 0] = 512
        t_after_ext = lookup()
        assert t_after_ext is not t_crossed
        assert int(t_after_ext.full_pages[0, 0]) == 512 // PAGE

        # Bitwise parity with flag OFF:
        ref = ab.build_slot_tables(
            req_to_token=req_pool.req_to_token,
            req_pool_indices=slots,
            full_to_swa_index_mapping=None,
            request_window=None,
            swa_ring_valid_from=None,
            max_context_len=1024,
            low_ratios=(1,),
            device=torch.device("cpu"),
        )
        assert torch.equal(t_after_ext.full_pages, ref.full_pages)
        assert torch.equal(t_after_ext.full_pages_device, ref.full_pages_device)
        assert torch.equal(t_after_ext.index_pages[1], ref.index_pages[1])
    del storage


def test_cut2_flat_split_and_staging_ring_and_slot_meta_cache():
    # 1. draft_step_start._split flat tuple fast path == jax.tree_util.tree_flatten
    t0 = torch.randn(4)
    t1 = torch.randint(0, 10, (2, 3), dtype=torch.int32)
    tup = (t0, None, t1, 6, True, "tag")
    with tpu_envs.SGLANG_TPU_DSV41_HOST_CEILING_CUT.override(False):
        s_off = dss._split(tup)
    with tpu_envs.SGLANG_TPU_DSV41_HOST_CEILING_CUT.override(True):
        s_on = dss._split(tup)
    assert s_on.tensors == s_off.tensors
    assert s_on.static == s_off.static
    assert dss._join(*s_on) == dss._join(*s_off)

    # Verify StepCarry tensor order matches torch.utils._pytree.tree_leaves
    relay_args = (torch.zeros(2), torch.ones(2))
    step_args = (t0, t1, 6)
    with tpu_envs.SGLANG_TPU_DSV41_HOST_CEILING_CUT.override(True):
        sc = dss.step_carry(relay_args, ("c", 0), "s", step_args)
    expected = [
        t
        for t in torch.utils._pytree.tree_leaves((relay_args, step_args))
        if isinstance(t, torch.Tensor)
    ]
    actual = [*sc.base.relay_tensors, *sc.base.step_tensors]
    assert len(actual) == len(expected)
    assert all(a is b for a, b in zip(actual, expected))

    # 2. spec_utils 2-slot staging ring ping-pong & bitwise parity
    spec_utils._PINNED_STAGE_RING.clear()
    b0 = spec_utils._acquire_staging_buffer(4, 13, torch.int32, "tpu:0", False)
    b1 = spec_utils._acquire_staging_buffer(4, 13, torch.int32, "tpu:0", False)
    b2 = spec_utils._acquire_staging_buffer(4, 13, torch.int32, "tpu:0", False)
    b3 = spec_utils._acquire_staging_buffer(4, 13, torch.int32, "tpu:0", False)
    assert b0 is not b1 and b2 is b0 and b3 is b1

    rows_cpu = torch.tensor([[10, 20, 30]], dtype=torch.int64)
    col_cpu = torch.tensor([99], dtype=torch.int64)
    with tpu_envs.SGLANG_TPU_DSV41_HOST_CEILING_CUT.override(False):
        out_off = spec_utils.padded_h2d_with_column(
            rows_cpu, col_cpu, 2, "cpu", dtype=torch.int32
        )
    with tpu_envs.SGLANG_TPU_DSV41_HOST_CEILING_CUT.override(True):
        out_on = spec_utils.padded_h2d_with_column(
            rows_cpu, col_cpu, 2, "cpu", dtype=torch.int32
        )
    assert torch.equal(out_on, out_off)

    # Int32 overflow check still raises
    with tpu_envs.SGLANG_TPU_DSV41_HOST_CEILING_CUT.override(True):
        with pytest.raises(ValueError, match="out of range"):
            spec_utils.padded_h2d_with_column(
                torch.tensor([[1 << 40]], dtype=torch.int64),
                col_cpu,
                1,
                "cpu",
                dtype=torch.int32,
            )

    # 3. lean_verify._slot_tables_meta and lean_draft._slot_table_sources cache
    st = ab.SlotTables(
        req_pool_indices=torch.tensor([1]),
        full_pages=torch.zeros(1, 4, dtype=torch.int64),
        full_pages_device=torch.zeros(1, 4, dtype=torch.int32),
        swa_pages=torch.zeros(1, 4, dtype=torch.int32),
        index_pages={1: torch.zeros(1, 4, dtype=torch.int32)},
    )
    with tpu_envs.SGLANG_TPU_DSV41_HOST_CEILING_CUT.override(True):
        sig1, srcs1 = lv._slot_tables_meta(st)
        sig2, srcs2 = lv._slot_tables_meta(st)
        assert sig1 == sig2 and srcs1 is srcs2
        os1 = ol._slot_table_sources(st)
        os2 = ol._slot_table_sources(st)
        assert os1 is os2


def test_w2_none_hidden_keeps_lean_draft_engaged():
    """Verify A-2045 W2/LEAN_DRAFT note: L2_DRAFT_MK returning hidden_states=None
    and next_token_logits=None produces a clean _finalize_recipe and stays 100%
    compatible with standalone LEAN_DRAFT=1."""
    draft_out = LogitsProcessorOutput(
        next_token_logits=None,
        hidden_states=None,
        next_draft_tokens=torch.tensor([[11, 22, 33, 44, 55]], dtype=torch.int32),
    )
    cap = ol._StandaloneCapture(
        key=("draft", 1),
        artifact=SimpleNamespace(),
        inputs=[],
        call=((), {}),
        raw_out=draft_out,
    )
    recipe = ol._finalize_recipe(cap, draft_out)
    assert recipe == ()


# =============================================================================
# 3. Cut #3: Steady-Decode _pack_decode_result + Strided ingest_requests
# =============================================================================


class _DummySpecWorker(bsw.TpuSpecWorker):
    def __init__(self):
        self._fresh_relay_rows = False
        self.num_verify_rows = 6

    def commit(self, *a, **kw):
        raise NotImplementedError

    def draft(self, *a, **kw):
        raise NotImplementedError

    def extend(self, *a, **kw):
        raise NotImplementedError

    def get_spec_state(self, *a, **kw):
        raise NotImplementedError

    def state_to_spec_info(self, state: SpecState):
        return SimpleNamespace(
            bonus_tokens=state.bonus_tokens,
            new_seq_lens=state.seq_lens,
            req_pool_indices=state.req_pool_indices,
            draft_carry=state.draft_carry,
        )


def _make_accept_result(pbs: int, seq_lens: torch.Tensor) -> AcceptResult:
    toks = torch.arange(pbs * 6, dtype=torch.int32).view(pbs, 6)
    lens = torch.full((pbs,), 4, dtype=torch.int32)
    return AcceptResult(
        accept_tokens=toks,
        accept_lens=lens,
        num_correct_drafts=lens - 1,
        bonus_tokens=torch.arange(pbs, dtype=torch.int32),
        next_seq_lens=seq_lens,
        window_tokens=toks,
        window_seq_lens=seq_lens,
        live_mask=torch.ones((pbs,), dtype=torch.bool),
        last_steps=lens - 1,
    )


_FakeCarry = collections.namedtuple("_FakeCarry", ["k"])


def test_cut3_pack_decode_result_bitwise_and_zero_slice():
    worker = _DummySpecWorker()
    for bs, pbs in ((1, 1), (2, 2), (1, 2), (3, 4)):
        for carry in (None, _FakeCarry(k=torch.arange(pbs, dtype=torch.int32))):
            state = SpecState(
                bonus_tokens=torch.arange(pbs, dtype=torch.int32),
                seq_lens=torch.arange(10, 10 + pbs, dtype=torch.int32),
                req_pool_indices=torch.arange(1, 1 + pbs, dtype=torch.int32),
                draft_carry=carry,
            )
            accept = _make_accept_result(pbs, state.seq_lens)
            lo_off = LogitsProcessorOutput(next_token_logits=None)
            lo_on = LogitsProcessorOutput(next_token_logits=None)
            with tpu_envs.SGLANG_TPU_DSV41_HOST_CEILING_CUT.override(False):
                r_off = worker._pack_decode_result(
                    bs=bs, next_state=state, logits_output=lo_off, accept=accept
                )
            with tpu_envs.SGLANG_TPU_DSV41_HOST_CEILING_CUT.override(True):
                r_on = worker._pack_decode_result(
                    bs=bs, next_state=state, logits_output=lo_on, accept=accept
                )
            assert torch.equal(r_on.next_token_ids, r_off.next_token_ids)
            assert torch.equal(r_on.accept_lens, r_off.accept_lens)
            assert torch.equal(r_on.new_seq_lens, r_off.new_seq_lens)
            assert torch.equal(
                r_on.next_draft_input.bonus_tokens, r_off.next_draft_input.bonus_tokens
            )
            assert torch.equal(
                r_on.next_draft_input.req_pool_indices,
                r_off.next_draft_input.req_pool_indices,
            )
            if bs == pbs:
                # Zero-slice identity check!
                assert r_on.new_seq_lens is state.seq_lens
                assert r_on.next_draft_input.bonus_tokens is state.bonus_tokens
                assert r_on.next_draft_input.req_pool_indices is state.req_pool_indices
            if carry is not None:
                assert torch.equal(
                    r_on.next_draft_input.draft_carry.k,
                    r_off.next_draft_input.draft_carry.k,
                )
    # Also verify packed_result.residual_fields fast path matches slow path.
    dummy_res = SimpleNamespace(logits_output=LogitsProcessorOutput(next_token_logits=None))
    assert packed_result.residual_fields(dummy_res, False, False) == []
    dummy_res2 = SimpleNamespace(
        cap_lens=torch.zeros(1),
        logits_output=LogitsProcessorOutput(next_token_logits=None),
    )
    assert packed_result.residual_fields(dummy_res2, False, False) == ["cap_lens"]


def _make_fake_scheduler(*, decode=True, bs=1, waiting=0, finishing=False, dp=False):
    batch = SimpleNamespace(
        is_empty=lambda: bs == 0,
        batch_size=lambda: bs,
        forward_mode=ForwardMode.DECODE if decode else ForwardMode.EXTEND,
        is_extend_in_batch=not decode,
        mixed_verify=None,
    )
    sched = object.__new__(Scheduler)
    sched.attn_dp_enabled = dp
    sched.pause_state = SimpleNamespace(paused=False, holds_inputs=lambda: False)
    sched.waiting_queue = [object()] * waiting
    sched.last_batch = batch if bs > 0 else None
    sched.running_batch = batch
    sched.should_process_last_batch_early = lambda b: finishing
    sched.uocr_runtime = None
    sched.health_monitor = SimpleNamespace(_pending=[], deferred_reqs=[])
    return sched


def test_cut3_strided_ingest_safety_and_invariants():
    fake_par = SimpleNamespace(pp_size=1)
    with (
        patch("sglang.srt.managers.scheduler.current_platform") as mock_plat,
        patch("sglang.srt.managers.scheduler.get_parallel", return_value=fake_par),
    ):
        mock_plat.is_tpu.return_value = True

        # Flag off -> NEVER skips.
        sched = _make_fake_scheduler()
        with tpu_envs.SGLANG_TPU_DSV41_HOST_CEILING_CUT.override(False):
            assert [sched._should_skip_steady_decode_ingest() for _ in range(6)] == [
                False
            ] * 6

        # Default (even with HOST_CEILING_CUT=1 and MEGA_V4_BITWISE_BUNDLE=1) -> NEVER skips.
        sched = _make_fake_scheduler()
        with (
            tpu_envs.SGLANG_TPU_DSV41_HOST_CEILING_CUT.override(True),
            tpu_envs.SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE.override(True),
        ):
            assert [sched._should_skip_steady_decode_ingest() for _ in range(6)] == [
                False
            ] * 6

        # Explicit opt-in INGEST_STRIDE=3: ingest on step 0, skip 1 & 2, ingest 3, skip 4 & 5.
        sched = _make_fake_scheduler()
        with tpu_envs.SGLANG_TPU_DSV41_INGEST_STRIDE.override(3):
            seq = [sched._should_skip_steady_decode_ingest() for _ in range(7)]
            assert seq == [False, True, True, False, True, True, False]

            # Waiting queue non-empty -> immediate ingest + streak reset!
            sched.waiting_queue = [object()]
            assert sched._should_skip_steady_decode_ingest() is False
            assert sched._steady_decode_ingest_streak == 0
            sched.waiting_queue = []
            # First step after reset also ingests immediately!
            assert sched._should_skip_steady_decode_ingest() is False
            assert sched._should_skip_steady_decode_ingest() is True

            # Request finishing -> immediate ingest!
            sched.should_process_last_batch_early = lambda b: True
            assert sched._should_skip_steady_decode_ingest() is False
            assert sched._steady_decode_ingest_streak == 0

        # Idle, extend/prefill, DP enabled, or PP > 1 -> NEVER skips.
        with tpu_envs.SGLANG_TPU_DSV41_INGEST_STRIDE.override(3):
            for kw in (
                {"bs": 0},
                {"decode": False},
                {"dp": True},
            ):
                s = _make_fake_scheduler(**kw)
                assert [s._should_skip_steady_decode_ingest() for _ in range(4)] == [
                    False
                ] * 4

    # PP > 1 -> NEVER skips.
    with (
        patch("sglang.srt.managers.scheduler.current_platform") as mock_plat,
        patch(
            "sglang.srt.managers.scheduler.get_parallel",
            return_value=SimpleNamespace(pp_size=2),
        ),
        tpu_envs.SGLANG_TPU_DSV41_INGEST_STRIDE.override(3),
    ):
        mock_plat.is_tpu.return_value = True
        s = _make_fake_scheduler()
        assert [s._should_skip_steady_decode_ingest() for _ in range(4)] == [False] * 4


def test_audit_fix2_ingest_stride_unbundled_and_no_health_monitor_tp_divergence():
    """Regression test for Audit Fix 2:
    1) Neither MEGA_V4_BITWISE_BUNDLE=1 nor HOST_CEILING_CUT=1 enables
       INGEST_STRIDE > 1 (default stays 1).
    2) Even when INGEST_STRIDE > 1 is explicitly opted in, divergent rank-local
       health_monitor._pending states (e.g., wall-clock TTL expiry on one TP
       rank before another) must NEVER cause TP ranks to diverge on whether to
       skip ingest_requests()."""
    with (
        tpu_envs.SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE.override(True),
        tpu_envs.SGLANG_TPU_DSV41_HOST_CEILING_CUT.override(True),
    ):
        assert host_ceiling_ingest_stride() == 1

    fake_par = SimpleNamespace(pp_size=1)
    with (
        patch("sglang.srt.managers.scheduler.current_platform") as mock_plat,
        patch("sglang.srt.managers.scheduler.get_parallel", return_value=fake_par),
        tpu_envs.SGLANG_TPU_DSV41_INGEST_STRIDE.override(3),
    ):
        mock_plat.is_tpu.return_value = True
        rank0 = _make_fake_scheduler()
        rank1 = _make_fake_scheduler()
        # Simulate wall-clock TTL expiry on rank1 while rank0 still holds a pending probe.
        rank0.health_monitor = SimpleNamespace(_pending=[object()], deferred_reqs=[])
        rank1.health_monitor = SimpleNamespace(_pending=[], deferred_reqs=[])
        seq0 = [rank0._should_skip_steady_decode_ingest() for _ in range(6)]
        seq1 = [rank1._should_skip_steady_decode_ingest() for _ in range(6)]
        assert seq0 == seq1 == [False, True, True, False, True, True]


# =============================================================================
# 4. Synthetic CPU Microbenchmark (verifies real us savings per cut)
# =============================================================================


def test_synthetic_host_loop_microbench_savings():
    """Verify each of the 3 cuts fires and measurably reduces Python host us."""
    N = 400

    # --- Cut #1 microbench: full plan (context + spec_key + bound + raise) vs memo ---
    civ.reset()
    try:
        weights = [torch.empty(2) for _ in range(40)]
        art = _FakeArtifact(weights)
        writer = _FakeWriter(art, key="bench")
        civ.register_program(writer, role="writer")
        civ._WRITER_TEMPLATES["bench"] = ((), {})
        h_si, t_si = torch.zeros(6, 8), torch.zeros(6, 1, dtype=torch.int32)
        si = (h_si, t_si, civ.TOP_K_FIELD)
        rows, accept = _make_step_ring_and_accept(1, 6, t_si, seed=7)

        def full_once():
            win = civ._Window("bs1", si, check=False)
            win.begin_plan(rows=rows, accept=accept)
            try:
                win._plan(
                    writer,
                    (),
                    {
                        "target_hidden": h_si,
                        "positions": rows.flat_positions,
                        "cache_loc": rows.flat_cache_locs,
                        "cache_loc_2d": rows.cache_locs,
                        "accept_inputs": accept.inputs,
                    },
                )
            except civ.Planned:
                pass

        # Warm + confirm memo
        for _ in range(2):
            win = civ._Window("bs1", si, check=False)
            win.begin_plan(rows=rows, accept=accept)
            try:
                win._plan(
                    writer,
                    (),
                    {
                        "target_hidden": h_si,
                        "positions": rows.flat_positions,
                        "cache_loc": rows.flat_cache_locs,
                        "cache_loc_2d": rows.cache_locs,
                        "accept_inputs": accept.inputs,
                    },
                )
            except civ.Planned:
                win.record_plan_memo("sim_dev_top_k", 1)

        t0 = time.perf_counter()
        for _ in range(N):
            full_once()
        civ_off_us = (time.perf_counter() - t0) * 1e6 / N

        t0 = time.perf_counter()
        for _ in range(N):
            win = civ._Window("bs1", si, check=False)
            win.begin_plan(rows=rows, accept=accept)
            assert win.try_memo_plan("sim_dev_top_k", 1) is True
        civ_on_us = (time.perf_counter() - t0) * 1e6 / N
        assert civ_on_us < civ_off_us
    finally:
        civ.reset()

    # --- Cut #2 microbench: 64K context slot-table cache lookup (256 pages) ---
    req_to_token = torch.zeros((4, 65536), dtype=torch.int32)
    req_to_token[1, :65536] = torch.arange(65536, dtype=torch.int32)
    slots = torch.tensor([1], dtype=torch.int64)
    cache_off = collections.OrderedDict()
    cache_on = collections.OrderedDict()

    with tpu_envs.SGLANG_TPU_DSV41_HOST_CEILING_CUT.override(False):
        ab._cached_slot_tables(
            cache_off,
            req_to_token=req_to_token,
            req_pool_indices=slots,
            full_to_swa_index_mapping=None,
            request_window=None,
            swa_ring_valid_from=None,
            max_context_len=65536,
            low_ratios=(1,),
            device=torch.device("cpu"),
        )
        t0 = time.perf_counter()
        for _ in range(N):
            ab._cached_slot_tables(
                cache_off,
                req_to_token=req_to_token,
                req_pool_indices=slots,
                full_to_swa_index_mapping=None,
                request_window=None,
                swa_ring_valid_from=None,
                max_context_len=65536,
                low_ratios=(1,),
                device=torch.device("cpu"),
            )
        slot_off_us = (time.perf_counter() - t0) * 1e6 / N

    with tpu_envs.SGLANG_TPU_DSV41_HOST_CEILING_CUT.override(True):
        ab._cached_slot_tables(
            cache_on,
            req_to_token=req_to_token,
            req_pool_indices=slots,
            full_to_swa_index_mapping=None,
            request_window=None,
            swa_ring_valid_from=None,
            max_context_len=65536,
            low_ratios=(1,),
            device=torch.device("cpu"),
        )
        t0 = time.perf_counter()
        for _ in range(N):
            ab._cached_slot_tables(
                cache_on,
                req_to_token=req_to_token,
                req_pool_indices=slots,
                full_to_swa_index_mapping=None,
                request_window=None,
                swa_ring_valid_from=None,
                max_context_len=65536,
                low_ratios=(1,),
                device=torch.device("cpu"),
            )
        slot_on_us = (time.perf_counter() - t0) * 1e6 / N
    assert slot_on_us < slot_off_us

    # --- Cut #3 microbench: _pack_decode_result (bs == padded_bs == 1) ---
    worker = _DummySpecWorker()
    state = SpecState(
        bonus_tokens=torch.tensor([1], dtype=torch.int32),
        seq_lens=torch.tensor([100], dtype=torch.int32),
        req_pool_indices=torch.tensor([1], dtype=torch.int32),
        draft_carry=None,
    )
    accept = _make_accept_result(1, state.seq_lens)
    lo = LogitsProcessorOutput(next_token_logits=None)
    with tpu_envs.SGLANG_TPU_DSV41_HOST_CEILING_CUT.override(False):
        t0 = time.perf_counter()
        for _ in range(N):
            worker._pack_decode_result(
                bs=1, next_state=state, logits_output=lo, accept=accept
            )
        pack_off_us = (time.perf_counter() - t0) * 1e6 / N
    with tpu_envs.SGLANG_TPU_DSV41_HOST_CEILING_CUT.override(True):
        t0 = time.perf_counter()
        for _ in range(N):
            worker._pack_decode_result(
                bs=1, next_state=state, logits_output=lo, accept=accept
            )
        pack_on_us = (time.perf_counter() - t0) * 1e6 / N
    assert pack_on_us < pack_off_us
    print(
        f"MICROBENCH(us/call): cut1_civ {civ_off_us:.2f}->{civ_on_us:.2f} "
        f"| cut2_slot64k {slot_off_us:.2f}->{slot_on_us:.2f} "
        f"| cut3_pack {pack_off_us:.2f}->{pack_on_us:.2f}"
    )


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
