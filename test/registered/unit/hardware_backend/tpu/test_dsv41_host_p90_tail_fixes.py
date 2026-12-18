# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the 6-row host p90 tail fixes:

1. SGLANG_TPU_DSV41_LEAN_VERIFY_TABLE_SOURCES (lean_verify.py):
   Includes prepared backend._slot_tables device tensors (and their packed
   upload bases under LIFT_PACKED_VIEWS) as per-step sources so lean verify
   stays lean across KV page-boundary slot-table refreshes (0 full:tables
   fallbacks, 0 repeated first-launch info logs, 100% bitwise parity with/without
   COMMIT_IN_VERIFY and LIFT_PACKED_VIEWS, check-mode + mutant + structural
   fallback guards, and flag-off invariance).

2. SGLANG_TPU_DSV41_DECODE_ALLOC_HOST_ONLY (draft_info.py):
   Keeps paged decode KV reservation indices on host (return_host=True, zero
   unused H2D upload) and writes contiguous CPU row slices into req_to_token
   (100% bitwise parity of req_to_token and allocator state across single/multi-
   request page crossings, fallback guards, and flag-off invariance).

3. SGLANG_TPU_DEFER_DECODE_GC (defer_decode_gc.py):
   Disables automatic CPython cyclic GC after post-warmup handle_freeze_gc,
   runs deterministic lockstep gen0/gen1/gen2 collections in process_batch_result
   and full collections in on_idle, and restores GC on handle_shutdown (zero
   automatic GC during decode, zero leaked cyclic objects, zero gc.callbacks
   installed, already-disabled GC respected, and flag-off invariance).
"""

from __future__ import annotations

import ast
import gc
import logging
from pathlib import Path
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import test_dsv41_lean_verify as LVT  # noqa: E402

from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage  # noqa: E402
from sglang_tpu import compile_cache, defer_decode_gc  # noqa: E402
from sglang_tpu.allocator_tpu import TpuPagedTokenToKVPoolAllocator  # noqa: E402
from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.experimental.speculative import draft_info as di  # noqa: E402
from sglang_tpu.experimental.speculative.block_info import (  # noqa: E402
    HostPaddedBlockDraftInput,
)
from sglang_tpu.models.deepseek_v41 import attention_backend as ab  # noqa: E402
from sglang_tpu.models.deepseek_v41 import lean_verify as lv  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

PAGE = 256
W = 6


# =============================================================================
# 0. Flag defaults and cache unkeying
# =============================================================================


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
                and isinstance(node.value, ast.Call)
                and len(node.value.args) == 1
            ):
                return frozenset(ast.literal_eval(node.value.args[0]))
        raise AssertionError("ENV_HOST_LAUNCH not found in lowered_graph_cache.py")


def test_new_flags_default_off_and_unkeyed_in_both_caches():
    flags = (
        "SGLANG_TPU_DSV41_LEAN_VERIFY_TABLE_SOURCES",
        "SGLANG_TPU_DSV41_DECODE_ALLOC_HOST_ONLY",
        "SGLANG_TPU_DEFER_DECODE_GC",
        "SGLANG_TPU_DSV41_C4_HOST_TAIL_BUNDLE",
    )
    host_launch = _read_env_host_launch()
    for name in flags:
        field = getattr(tpu_envs, name)
        assert field.get() is False, f"{name} must default to False"
        assert name in host_launch, name
        assert name in compile_cache._ENV_FIELDS_NOT_KEYED, name


def test_c4_host_tail_bundle_enables_three_winners_only_and_respects_overrides():
    from sglang_tpu.compilation import slot_metadata
    from sglang_tpu.experimental.speculative import draft_info
    from sglang_tpu.models.deepseek_v41 import extend_host_rows, lean_verify

    winning_flags = (
        tpu_envs.SGLANG_TPU_DSV41_LEAN_VERIFY_TABLE_SOURCES,
        tpu_envs.SGLANG_TPU_DSV41_DECODE_ALLOC_HOST_ONLY,
        tpu_envs.SGLANG_TPU_DEFER_DECODE_GC,
    )
    held_slot_flags = (
        tpu_envs.SGLANG_TPU_DSV41_SLOT_TABLE_MIRROR,
        tpu_envs.SGLANG_TPU_DSV41_SLOT_TABLE_REVALIDATE_MEMO,
        tpu_envs.SGLANG_TPU_DSV41_SLOT_TABLE_DRAFT_LEAN,
    )

    def _revalidate_active() -> bool:
        with slot_metadata.shared_validation():
            return slot_metadata.validation_scope() is not None

    def _defer_gc_active() -> bool:
        class _DummySched:
            def handle_freeze_gc(self, *a, **kw):
                return None

            def process_batch_result(self, *a, **kw):
                return None

            def on_idle(self, *a, **kw):
                return None

        return defer_decode_gc.install(_DummySched)

    winning_checks = (
        lean_verify.table_sources_enabled,
        draft_info._decode_alloc_host_only,
        _defer_gc_active,
    )
    held_checks = (
        extend_host_rows.slot_mirror_on,
        _revalidate_active,
        extend_host_rows.slot_draft_lean_on,
    )

    for fn in (*winning_checks, *held_checks):
        assert fn() is False

    with tpu_envs.SGLANG_TPU_DSV41_C4_HOST_TAIL_BUNDLE.override(True):
        for fn in winning_checks:
            assert fn() is True
        for fn in held_checks:
            assert fn() is False

        for idx, flag in enumerate(winning_flags):
            with flag.override(False):
                for j, fn in enumerate(winning_checks):
                    assert fn() is (j != idx), (flag.name, j)
                for fn in held_checks:
                    assert fn() is False

        for idx, flag in enumerate(held_slot_flags):
            with flag.override(True):
                for j, fn in enumerate(held_checks):
                    assert fn() is (j == idx), (flag.name, j)

    all_flags = (*winning_flags, *held_slot_flags)
    all_checks = (*winning_checks, *held_checks)
    for idx, flag in enumerate(all_flags):
        with flag.override(True):
            for j, fn in enumerate(all_checks):
                assert fn() is (j == idx), (flag.name, j)


def test_mega_v4_bitwise_bundle_keyed_default_off_and_overrides():
    from sglang_tpu.envs import mega_v4_bitwise_flag
    from sglang_tpu.kernels.deepseek_v41.index_selection import block_topk_maxima
    from sglang_tpu.kernels.deepseek_v41.index_selection.fp8 import (
        fused_topk,
        sparse_logits,
    )
    from sglang_tpu.models.deepseek_v41 import (
        attention_backend,
        engram_hbm,
        l2_verify_mk,
        sc_wait_fills,
        vocab_parallel_head,
    )

    name = "SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE"
    assert tpu_envs.SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE.get() is False
    # Bundle switches compiled kernels -> must stay KEYED in both caches (F-0086).
    assert name not in _read_env_host_launch()
    assert name not in compile_cache._ENV_FIELDS_NOT_KEYED

    bundle_flags = (
        tpu_envs.SGLANG_TPU_DSV41_SC_WAIT_FILLS,
        tpu_envs.SGLANG_TPU_DSV41_L20_DUAL_SC_TOPK,
        tpu_envs.SGLANG_TPU_DSV41_HEAD_TOP1_PALLAS,
        tpu_envs.SGLANG_TPU_DSV41_MAIN_RECORDS_PIPELINED,
        tpu_envs.SGLANG_TPU_DSV41_VERIFY_ROPE_DEDUP,
        tpu_envs.SGLANG_TPU_DSV41_VERIFY_META_PREP_FUSED,
        tpu_envs.SGLANG_TPU_DSV41_IDX_BLOCK_TOPK_PAR,
        tpu_envs.SGLANG_TPU_DSV41_IDX_FUSED_TOPK_INTERLEAVE,
        tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_L01_PARITY,
        tpu_envs.SGLANG_TPU_DSV41_GATHER_GROUPS_PER_FORWARD,
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_GATHER_V1,
    )
    restored_flags = (
        tpu_envs.SGLANG_TPU_DSV41_CSA2_SINK_IN_SMEM,
        tpu_envs.SGLANG_TPU_DSV41_SPARSE_LOGITS_PAIRED_STORE,
        tpu_envs.SGLANG_TPU_TWOSHOT_PER_PEER_READY,
        tpu_envs.SGLANG_TPU_DSV41_DENSE_LIVE_PAGES_ONLY_WITH_SKIP,
        tpu_envs.SGLANG_TPU_DSV41_MHC_SIX_ROWS_10,
    )

    for flag in bundle_flags:
        assert mega_v4_bitwise_flag(flag) is False, flag.name
    for flag in restored_flags:
        assert flag.get() is False, flag.name

    with tpu_envs.SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE.override(True):
        for flag in bundle_flags:
            assert mega_v4_bitwise_flag(flag) is True, flag.name
            with flag.override(False):
                assert mega_v4_bitwise_flag(flag) is False, flag.name
        for flag in restored_flags:
            assert flag.get() is True, flag.name
            with flag.override(False):
                assert flag.get() is False, flag.name
        assert sc_wait_fills.enabled() is True
        assert engram_hbm.engram_hbm_gather_v1_enabled() is True
        assert attention_backend._verify_rope_dedup_enabled() is True
        assert attention_backend._verify_meta_prep_fused_enabled() is True
        assert block_topk_maxima._par_enabled() is True
        assert fused_topk._use_interleave_topk() is True
        assert sparse_logits._resolve_interleave_topk(None) == "radix2_epilogue"
        assert vocab_parallel_head._top1_pallas(world=8, tp=8, local_rows=True) is True

        # Hook ordering safety: with SC_WAIT_FILLS + ENGRAM_EXIT_FUSED, wait_fills
        # registers before skip_applied_engram so skip_applied_engram runs outer.
        with (
            tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK.override("segment"),
            tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_ENGRAM_EXIT_FUSED.override(True),
        ):
            specs = l2_verify_mk.hook_specs()
            engram_hooks = [
                fn for target, fn, _ in specs if target.endswith("Engram.forward")
            ]
            assert engram_hooks == [
                sc_wait_fills.engram_forward_hook,
                l2_verify_mk.skip_applied_engram,
            ], engram_hooks

    with tpu_envs.SGLANG_TPU_DSV41_SC_WAIT_FILLS.override(True):
        x = torch.zeros((6, 16))
        fake_layer = SimpleNamespace(layer_id=2)
        out_x, fill = sc_wait_fills.before_index_prepare(
            SimpleNamespace(layers=[]),
            fake_layer,
            x,
            SimpleNamespace(),
            engram_exit_fused_active=True,
        )
        assert out_x is x
        assert fill is None
        assert sc_wait_fills._ENGRAM_STASH == {}


def test_mega_v4_bitwise_bundle_enables_gather_groups_per_forward_for_l2_verify_mk():
    """When MEGA_V4_BITWISE_BUNDLE=1 is set and GATHER_GROUPS_PER_FORWARD is
    unset, verify forwards use full gather_groups so L2 verify MK segments
    20-23..36-39 engage cleanly while decoder-replay extends keep split groups."""
    from sglang_tpu.envs import mega_v4_bitwise_flag
    from sglang_tpu.models.deepseek_v41 import l2_verify_mk

    ratios = [0, 0] + [2] * 18 + [1] * 20
    index_layers = (2, 8, 14, 20, 24, 28, 32, 36)
    full = ab.main_gather_groups(
        compress_ratios=ratios,
        index_source_layer_ids=index_layers,
        source_layer_of=lambda i: (
            20 if ratios[i] == 1 else max(s for s in (2, 8, 14) if s <= i)
        ),
        layer_ids=range(40),
    )
    _, split = ab._decoder_tail_sets(
        low_ratios=(1, 2),
        compress_ratios=ratios,
        num_hidden_layers=40,
        gather_groups=full,
        late=20,
        decoder_replay=True,
    )
    verify_md = SimpleNamespace(
        tail_rows=None,
        swa_window_plan=None,
        positions=torch.zeros(6, dtype=torch.int32),
        gathered_main={},
    )
    replay_md = SimpleNamespace(
        tail_rows=0,
        swa_window_plan=None,
        positions=torch.zeros(6, dtype=torch.int32),
        gathered_main={},
    )
    model = SimpleNamespace(end_layer=40)

    def _make_backend():
        be = object.__new__(ab.DSV41TPUAttnBackend)
        be.gather_groups = full
        be.replay_gather_groups = split
        be.decoder_stop_layer = None
        be.gather_groups_per_forward = bool(
            mega_v4_bitwise_flag(tpu_envs.SGLANG_TPU_DSV41_GATHER_GROUPS_PER_FORWARD)
        )
        be.get_or_create_metadata = lambda fb: verify_md
        return be

    with tpu_envs.SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE.override(True):
        be = _make_backend()
        assert be.gather_groups_per_forward is True
        assert be.gather_groups_for(verify_md) is full
        assert be.gather_groups_for(replay_md) is split
        with patch(
            "sglang.srt.model_executor.forward_context.get_attn_backend",
            return_value=be,
        ):
            for first in (20, 24, 28, 32, 36):
                seg = tuple(range(first, first + 4))
                why = l2_verify_mk._forward_reason(model, seg, None, 6, leads=True)
                assert why is None, (seg, why)

        with tpu_envs.SGLANG_TPU_DSV41_GATHER_GROUPS_PER_FORWARD.override(False):
            be_off = _make_backend()
            assert be_off.gather_groups_per_forward is False
            assert be_off.gather_groups_for(verify_md) is split
            with patch(
                "sglang.srt.model_executor.forward_context.get_attn_backend",
                return_value=be_off,
            ):
                why_off = l2_verify_mk._forward_reason(
                    model, (20, 21, 22, 23), None, 6, leads=True
                )
                assert why_off == "gather_groups=[20, 21, 22, 23]", why_off


def test_l2_verify_mk_index_entry_engram_exit_fused_rows_gate():
    """Regression for T-599 NameError: `_index_entry` must gate
    `engram_exit_fused_active` via `_engram_max_rows()` (<= 12 True, > 12 False)."""
    import contextlib

    from sglang.srt.models import deepseek_v4_mhc as mhc
    from sglang_tpu.models.deepseek_v41 import l2_mk_program as prog
    from sglang_tpu.models.deepseek_v41 import l2_verify_mk, sc_wait_fills

    seen_flags: list[tuple[int, bool]] = []
    orig_plan = list(l2_verify_mk._PLAN)
    orig_model = list(l2_verify_mk._MODEL)
    orig_built = list(l2_verify_mk._EXIT_ENGRAM_BUILT)

    class _FakeAttn:
        compress_ratio = 2

        def maybe_use_decode_attn_tp(self, _fb):
            return contextlib.nullcontext()

        def _forward_prepare(self, x, _positions, _fb, _backend):
            r = x.shape[0]
            return (
                torch.zeros((r, 64), dtype=x.dtype),
                torch.zeros((r, prog.HEAD_DIM), dtype=x.dtype),
            )

    class _FakeBackend:
        def gather_main_group(self, **_kwargs):
            return None

    class _FakeState:
        def __init__(self, rows: int):
            self.residual = torch.zeros((rows, prog.MULT * 16), dtype=torch.bfloat16)
            self.stats = (
                torch.zeros((rows, prog.MULT), dtype=torch.float32),
                torch.zeros((rows, prog.MULT), dtype=torch.float32),
                torch.zeros((rows, prog.MULT, prog.MULT), dtype=torch.float32),
            )

        def release(self):
            return None

    def _spy_before_index_prepare(
        model, layer, x, forward_batch, *, engram_exit_fused_active=False, **_kwargs
    ):
        seen_flags.append((int(x.shape[0]), bool(engram_exit_fused_active)))
        return x, None

    dummy_model = SimpleNamespace(layers=[])
    try:
        l2_verify_mk._PLAN[:] = [SimpleNamespace(engram_exit_fused=True)]
        l2_verify_mk._MODEL[:] = [lambda: dummy_model]
        l2_verify_mk._EXIT_ENGRAM_BUILT[:] = [14]

        with (
            tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_ENGRAM_EXIT_FUSED.override(True),
            tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_L01.override(True),
            tpu_envs.SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE.override(True),
            tpu_envs.SGLANG_TPU_DSV41_L2_DRAFT_MK.override(True),
            patch(
                "sglang.srt.model_executor.forward_context.get_attn_backend",
                return_value=_FakeBackend(),
            ),
            patch.object(
                mhc,
                "combine",
                side_effect=lambda _hc, st: torch.zeros(
                    (st.residual.shape[0], 16), dtype=st.residual.dtype
                ),
            ),
            patch.object(
                sc_wait_fills,
                "before_index_prepare",
                side_effect=_spy_before_index_prepare,
            ),
        ):
            layer = SimpleNamespace(layer_id=2, self_attn=_FakeAttn(), attn_hc=None)
            for rows in (6, 18):
                res, entry = l2_verify_mk._index_entry(
                    layer,
                    _FakeState(rows),
                    torch.arange(rows, dtype=torch.int32),
                    SimpleNamespace(),
                )
                assert res.shape[0] == rows
                assert entry["kv"].shape == (rows, prog.HEAD_DIM)
    finally:
        l2_verify_mk._PLAN[:] = orig_plan
        l2_verify_mk._MODEL[:] = orig_model
        l2_verify_mk._EXIT_ENGRAM_BUILT[:] = orig_built

    assert seen_flags == [(6, True), (18, False)], seen_flags


# =============================================================================
# 1. Fix A1: SGLANG_TPU_DSV41_LEAN_VERIFY_TABLE_SOURCES
# =============================================================================


def test_lean_verify_table_sources_standalone_bitwise_and_zero_table_fallbacks():
    """Standalone LEAN_VERIFY with TABLE_SOURCES=1 eliminates every full:tables
    fallback across KV page-boundary crossings while matching flag-off bitwise."""
    ref_world, ref = LVT._run("")
    off_world, off = LVT._run("1")
    with tpu_envs.SGLANG_TPU_DSV41_LEAN_VERIFY_TABLE_SOURCES.override(True):
        on_world, on = LVT._run("1")

    assert on == ref == off
    assert torch.equal(on_world.final_kv, ref_world.final_kv)
    off_counts = dict(off_world.worker._lean_verify.counts)
    on_counts = dict(on_world.worker._lean_verify.counts)
    # Without TABLE_SOURCES, page-boundary crossings cause full:tables misses.
    assert off_counts.get("full:tables", 0) >= 2, off_counts
    # With TABLE_SOURCES=1, zero full:tables misses and higher lean count!
    assert on_counts.get("full:tables", 0) == 0, on_counts
    assert on_counts["lean"] > off_counts["lean"], (on_counts, off_counts)
    assert not any(k.startswith("replaced:") for k in on_counts)
    all_srcs = [
        f"{r.path(pos)}<-{lv._source_str(g.source)}"
        for r in on_world.worker._lean_verify.records.values()
        for pos, g in r.per_step
    ]
    assert any("<-slot_tables[" in s for s in all_srcs), all_srcs


@pytest.mark.parametrize("lift_packed", [False, True])
def test_lean_verify_table_sources_civ_bitwise_and_no_repeated_logs(
    lift_packed, caplog
):
    """Fused COMMIT_IN_VERIFY + LEAN_VERIFY (bs=1 and bs=2) with TABLE_SOURCES=1
    is 100% bitwise across page crossings under both unpacked and LIFT_PACKED_VIEWS
    packed-base uploads, with zero full:tables misses and only one info log per bucket."""

    def make_extra():
        return (
            tpu_envs.SGLANG_TPU_DSV41_PACKED_METADATA.override(True),
            tpu_envs.SGLANG_TPU_DSV41_LIFT_PACKED_VIEWS.override(lift_packed),
        )

    civ_world, civ_only = LVT._run_civ_lean(
        civ_mode="1", lean_mode="", extra=make_extra()
    )
    off_world, off = LVT._run_civ_lean(
        civ_mode="1", lean_mode="1", extra=make_extra()
    )
    caplog.clear()
    with (
        caplog.at_level(logging.INFO, logger=lv.logger.name),
        tpu_envs.SGLANG_TPU_DSV41_LEAN_VERIFY_TABLE_SOURCES.override(True),
    ):
        on_world, on = LVT._run_civ_lean(
            civ_mode="1", lean_mode="1", extra=make_extra()
        )

    assert on == civ_only == off
    assert torch.equal(on_world.final_target_kv, civ_world.final_target_kv)
    assert torch.equal(on_world.final_draft_kv, civ_world.final_draft_kv)
    assert off_world.lean_counts.get("full:tables", 0) >= 2, off_world.lean_counts
    assert on_world.lean_counts.get("full:tables", 0) == 0, on_world.lean_counts
    assert on_world.lean_counts.get("refresh", 0) == 0, on_world.lean_counts
    assert on_world.lean_counts["lean"] > off_world.lean_counts["lean"]
    assert not any(k.startswith("replaced:") for k in on_world.lean_counts)

    # First-launch info log fires at most once per unique record key (never
    # re-emitted on page-boundary crossings, unlike flag-off refresh).
    first_launch_lines = [
        rec.getMessage()
        for rec in caplog.records
        if "site=lean_verify used=True step=" in rec.getMessage()
    ]
    assert len(first_launch_lines) == on_world.lean_counts["full:first"], (
        first_launch_lines,
        on_world.lean_counts,
    )


def test_lean_verify_table_sources_check_mode_and_mutant_caught():
    """LEAN_VERIFY=check with TABLE_SOURCES=1 validates bound inputs across page
    crossings; a mutant binding stale slot_tables fails check loud."""
    civ_world, civ_only = LVT._run_civ_lean(civ_mode="1", lean_mode="")
    with tpu_envs.SGLANG_TPU_DSV41_LEAN_VERIFY_TABLE_SOURCES.override(True):
        chk_world, chk = LVT._run_civ_lean(civ_mode="1", lean_mode="check")
    assert chk == civ_only
    assert torch.equal(chk_world.final_draft_kv, civ_world.final_draft_kv)
    assert chk_world.lean_counts["checks"] == 2 * lv.CHECK_LAUNCHES
    assert chk_world.lean_counts.get("full:tables", 0) == 0, chk_world.lean_counts

    # Negative control: a mutant that binds the first recorded slot_tables
    # instead of the step's refreshed slot_tables fails LEAN_VERIFY=check loud.
    orig_bind = lv._Record.bind
    saved_slot_tables = []

    def stale_slot_table_bind(self, roots):
        slot_root = roots[lv._ROOT_NAMES.index("slot_tables")]
        if not saved_slot_tables and slot_root:
            saved_slot_tables.append(slot_root)
        elif saved_slot_tables:
            roots = tuple(
                saved_slot_tables[0] if i == lv._ROOT_NAMES.index("slot_tables") else r
                for i, r in enumerate(roots)
            )
        return orig_bind(self, roots)

    orig_forward = lv.LeanVerify.forward
    fwd_calls = [0]

    def bump_before_check(self, *args, **kwargs):
        fwd_calls[0] += 1
        if fwd_calls[0] == 4 and self.backend._slot_tables is not None:
            # Force a fresh SlotTables object inside the check window.
            slots = self.backend._slot_tables.req_pool_indices
            self.backend.req_to_token[int(slots[0]), 0] += PAGE
            self.backend.prepare_slot_tables(slots)
        return orig_forward(self, *args, **kwargs)

    from sglang_tpu.models.deepseek_v41 import commit_in_verify as civ

    try:
        with (
            tpu_envs.SGLANG_TPU_DSV41_LEAN_VERIFY_TABLE_SOURCES.override(True),
            patch.object(lv._Record, "bind", stale_slot_table_bind),
            patch.object(lv.LeanVerify, "forward", bump_before_check),
            pytest.raises(RuntimeError, match="LEAN_VERIFY check"),
        ):
            LVT._run_civ_lean(civ_mode="1", lean_mode="check", n_cycles=20)
    finally:
        civ.reset()


def test_lean_verify_table_sources_structural_guards_and_safe_getter():
    """Structural changes in SlotTables geometry (offset, dtype, packing, swa
    presence, None) or shorter source tuples cleanly fall back instead of binding
    wrong inputs or raising IndexError."""
    # Bounds-safe _getter returns None when a sequence root shrinks or is None.
    g = lv._getter((0, (("i", 3),)))
    assert g([(10, 20)]) is None
    assert g([None]) is None
    assert g([(10, 20, 30, 40)]) == 40

    # _slot_tables_sig detects shape, dtype, offset, packing and swa differences.
    base_a = torch.arange(20, dtype=torch.int32)
    base_b = torch.arange(20, dtype=torch.int32)
    base_c = torch.arange(24, dtype=torch.int32)
    t1 = ab.SlotTables(
        req_pool_indices=torch.tensor([1]),
        full_pages=torch.zeros((1, 4), dtype=torch.int64),
        full_pages_device=base_a[0:4].view(1, 4),
        swa_pages=None,
        index_pages={1: base_a[4:12].view(1, 8), 2: base_a[12:16].view(1, 4)},
    )
    t2_same = ab.SlotTables(
        req_pool_indices=torch.tensor([1]),
        full_pages=torch.ones((1, 4), dtype=torch.int64),
        full_pages_device=base_b[0:4].view(1, 4),
        swa_pages=None,
        index_pages={1: base_b[4:12].view(1, 8), 2: base_b[12:16].view(1, 4)},
    )
    t3_diff_base_shape = ab.SlotTables(
        req_pool_indices=torch.tensor([1]),
        full_pages=torch.ones((1, 4), dtype=torch.int64),
        full_pages_device=base_c[0:4].view(1, 4),
        swa_pages=None,
        index_pages={1: base_c[4:12].view(1, 8), 2: base_c[12:16].view(1, 4)},
    )
    t4_unpacked = ab.SlotTables(
        req_pool_indices=torch.tensor([1]),
        full_pages=torch.ones((1, 4), dtype=torch.int64),
        full_pages_device=torch.zeros((1, 4), dtype=torch.int32),
        swa_pages=None,
        index_pages={
            1: torch.zeros((1, 8), dtype=torch.int32),
            2: torch.zeros((1, 4), dtype=torch.int32),
        },
    )
    t5_diff_offset = ab.SlotTables(
        req_pool_indices=torch.tensor([1]),
        full_pages=torch.ones((1, 4), dtype=torch.int64),
        full_pages_device=base_b[1:5].view(1, 4),
        swa_pages=None,
        index_pages={1: base_b[5:13].view(1, 8), 2: base_b[13:17].view(1, 4)},
    )
    assert lv._slot_tables_sig(t1) == lv._slot_tables_sig(t2_same)
    assert lv._slot_tables_sig(t1) != lv._slot_tables_sig(t3_diff_base_shape)
    assert lv._slot_tables_sig(t1) != lv._slot_tables_sig(t4_unpacked)
    assert lv._slot_tables_sig(t1) != lv._slot_tables_sig(t5_diff_offset)
    assert lv._slot_tables_sig(None) is None


# =============================================================================
# 2. Fix A2: SGLANG_TPU_DSV41_DECODE_ALLOC_HOST_ONLY
# =============================================================================


class _RecordingTpuAllocator(TpuPagedTokenToKVPoolAllocator):
    """Real TpuPagedTokenToKVPoolAllocator that records whether alloc_extend
    performed a device upload (return_host=False) vs kept indices on host."""

    def __init__(self, size: int, page_size: int):
        super().__init__(
            size=size,
            page_size=page_size,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=SimpleNamespace(),
            need_sort=False,
        )
        self.device_uploads = 0
        self.host_only_calls = 0

    def alloc_extend(self, *args, **kwargs):
        if kwargs.get("return_host", False):
            self.host_only_calls += 1
        else:
            self.device_uploads += 1
        return super().alloc_extend(*args, **kwargs)


def _make_alloc_world(
    bs: int,
    committed: list[int],
    allocated: list[int],
    *,
    pool_dtype: torch.dtype = torch.int32,
    page_size: int = PAGE,
    cols: int = 4096,
    rows: int = 16,
):
    pool = torch.zeros((rows, cols), dtype=pool_dtype)
    # Seed already-allocated prefix pages with realistic page-aligned token ids.
    next_page = 10
    for i, a in enumerate(allocated):
        row = 2 + i
        for p in range(0, a, page_size):
            end = min(a, p + page_size)
            pool[row, p:end] = torch.arange(
                next_page * page_size,
                next_page * page_size + (end - p),
                dtype=pool_dtype,
            )
            next_page += 1

    alloc = _RecordingTpuAllocator(size=64 * page_size, page_size=page_size)
    req_pool = SimpleNamespace(host_resident=True, req_to_token=pool)
    # Attach StaticKVStorage via a stub tree_cache matching sglang's interface.
    tree_cache = SimpleNamespace(
        req_to_token_pool=req_pool,
        token_to_kv_pool_allocator=alloc,
        evict=lambda n: None,
        evict_for_alloc=lambda d: None,
        supports_prefix_sharing=lambda: False,
    )
    reqs = [
        SimpleNamespace(
            kv=SimpleNamespace(kv_committed_len=c, kv_allocated_len=a),
            decode_batch_idx=7,
            lora_id=None,
        )
        for c, a in zip(committed, allocated)
    ]
    batch = SimpleNamespace(
        reqs=reqs,
        batch_size=lambda: bs,
        req_to_token_pool=req_pool,
        maybe_evict_swa=lambda: None,
        sampling_info=SimpleNamespace(
            penalizer_orchestrator=SimpleNamespace(is_required=False)
        ),
        token_to_kv_pool_allocator=alloc,
        req_pool_indices_cpu=torch.arange(2, 2 + bs, dtype=torch.int64),
        req_pool_indices=torch.arange(2, 2 + bs, dtype=torch.int64),
        enable_overlap=True,
        return_logprob=False,
        has_grammar=False,
        seq_lens_cpu=None,
        seq_lens_sum=None,
        device="cpu",
        tree_cache=tree_cache,
        spec_algorithm=SimpleNamespace(is_dflash_family=lambda: False),
    )
    return batch, alloc, pool


@pytest.mark.parametrize("pool_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "committed,allocated",
    [
        # Single request crossing a 256-token page boundary (6r c4 case)
        ([PAGE - 4], [PAGE]),
        # Two requests: one crosses page boundary, one stays inside page (12r c4 case)
        ([PAGE - 2, 100], [PAGE, PAGE]),
        # Four requests: multiple crossing different page boundaries simultaneously
        ([PAGE - 1, 2 * PAGE - 5, 128, 3 * PAGE - 10], [PAGE, 2 * PAGE, PAGE, 3 * PAGE]),
    ],
)
def test_decode_alloc_host_only_bitwise_parity_and_zero_device_upload(
    pool_dtype, committed, allocated
):
    """SGLANG_TPU_DSV41_DECODE_ALLOC_HOST_ONLY=1 produces 100% bit-exact
    req_to_token writes, allocator state and spec_info vs flag-off, while
    passing return_host=True (zero unused device uploads)."""
    bs = len(committed)
    b_off, a_off, p_off = _make_alloc_world(
        bs, committed, allocated, pool_dtype=pool_dtype
    )
    b_on, a_on, p_on = _make_alloc_world(
        bs, committed, allocated, pool_dtype=pool_dtype
    )

    def run_one(batch, host_only: bool):
        info = HostPaddedBlockDraftInput(
            bonus_tokens=torch.zeros(bs, dtype=torch.int64),
            new_seq_lens=torch.zeros(bs, dtype=torch.int64),
        )
        batch.spec_info = info
        from sglang.srt.mem_cache import allocation as mem_alloc
        from sglang.srt.speculative import spec_utils as su

        with (
            tpu_envs.SGLANG_TPU_DSV41_LEAN_PREPARE_DECODE.override(True),
            tpu_envs.SGLANG_TPU_DSV41_DECODE_ALLOC_HOST_ONLY.override(host_only),
            patch.object(
                mem_alloc, "attention_backends", lambda: ("torch_native", "torch_native")
            ),
            patch.object(su, "_use_torch_native", True),
            patch.object(di, "max_speculative_num_draft_tokens", lambda: W),
            patch.object(
                di,
                "get_spec",
                lambda: SimpleNamespace(speculative_draft_window_size=None),
            ),
        ):
            info.prepare_for_decode(batch)
        return info

    info_off = run_one(b_off, False)
    info_on = run_one(b_on, True)

    # 100% bit-exact req_to_token pool and allocator state
    assert torch.equal(p_on, p_off)
    assert torch.equal(a_on.free_pages, a_off.free_pages)
    assert torch.equal(a_on.page_is_free, a_off.page_is_free)
    assert a_on.available_size() == a_off.available_size()
    # 100% bit-exact batch / spec_info / req metadata
    assert torch.equal(b_on.seq_lens_cpu, b_off.seq_lens_cpu)
    assert b_on.seq_lens_sum == b_off.seq_lens_sum
    assert torch.equal(info_on.nxt_kv_lens_cpu, info_off.nxt_kv_lens_cpu)
    assert info_on.nxt_kv_lens_sum == info_off.nxt_kv_lens_sum
    assert torch.equal(
        info_on.tpu_verify_cache_candidates, info_off.tpu_verify_cache_candidates
    )
    assert [(r.kv.kv_allocated_len, r.decode_batch_idx) for r in b_on.reqs] == [
        (r.kv.kv_allocated_len, r.decode_batch_idx) for r in b_off.reqs
    ]
    # Flag-off did a device upload; flag-on did ZERO device uploads!
    assert a_off.device_uploads == 1 and a_off.host_only_calls == 0
    assert a_on.device_uploads == 0 and a_on.host_only_calls == 1


def test_decode_alloc_host_only_multi_step_crossing_and_fallbacks():
    """Multi-step crossing sequence stays bitwise identical; page_size=1 and
    tree_cache=None cleanly fall back to allocate_and_assign_decode_cache."""
    # Multi-step progression across 3 consecutive page boundaries (1000 tokens).
    b_off, a_off, p_off = _make_alloc_world(2, [240, 200], [PAGE, PAGE])
    b_on, a_on, p_on = _make_alloc_world(2, [240, 200], [PAGE, PAGE])
    from sglang.srt.mem_cache import allocation as mem_alloc
    from sglang.srt.speculative import spec_utils as su

    for step in range(220):
        for batch, flag in ((b_off, False), (b_on, True)):
            info = HostPaddedBlockDraftInput(
                bonus_tokens=torch.zeros(2, dtype=torch.int64),
                new_seq_lens=torch.zeros(2, dtype=torch.int64),
            )
            batch.spec_info = info
            with (
                tpu_envs.SGLANG_TPU_DSV41_LEAN_PREPARE_DECODE.override(True),
                tpu_envs.SGLANG_TPU_DSV41_DECODE_ALLOC_HOST_ONLY.override(flag),
                patch.object(
                    mem_alloc,
                    "attention_backends",
                    lambda: ("torch_native", "torch_native"),
                ),
                patch.object(su, "_use_torch_native", True),
                patch.object(di, "max_speculative_num_draft_tokens", lambda: W),
                patch.object(
                    di,
                    "get_spec",
                    lambda: SimpleNamespace(speculative_draft_window_size=None),
                ),
            ):
                info.prepare_for_decode(batch)
            for req in batch.reqs:
                req.kv.kv_committed_len += 3 + (step % 2)
    assert torch.equal(p_on, p_off)
    assert torch.equal(a_on.free_pages, a_off.free_pages)
    assert a_off.device_uploads >= 6 and a_on.device_uploads == 0
    assert a_on.host_only_calls == a_off.device_uploads

    # Fallback: tree_cache=None or page_size=1 returns False (caller uses stock path).
    assert (
        di._allocate_and_assign_decode_cache_host_only(
            tree_cache=None,
            req_to_token_pool=b_on.req_to_token_pool,
            host_req_pool_indices=b_on.req_pool_indices_cpu,
            cur_kv_lens=[PAGE],
            nxt_kv_lens=[2 * PAGE],
            cur_kv_lens_cpu=torch.tensor([PAGE], dtype=torch.int32),
            nxt_kv_lens_cpu=torch.tensor([2 * PAGE], dtype=torch.int32),
            num_needed_tokens=PAGE,
            batch_size=1,
        )
        is False
    )
    tc_ps1 = SimpleNamespace(
        req_to_token_pool=b_on.req_to_token_pool,
        token_to_kv_pool_allocator=SimpleNamespace(page_size=1),
    )
    assert (
        di._allocate_and_assign_decode_cache_host_only(
            tree_cache=tc_ps1,
            req_to_token_pool=b_on.req_to_token_pool,
            host_req_pool_indices=b_on.req_pool_indices_cpu,
            cur_kv_lens=[10],
            nxt_kv_lens=[16],
            cur_kv_lens_cpu=torch.tensor([10], dtype=torch.int32),
            nxt_kv_lens_cpu=torch.tensor([16], dtype=torch.int32),
            num_needed_tokens=6,
            batch_size=1,
        )
        is False
    )


# =============================================================================
# 3. Fix B: SGLANG_TPU_DEFER_DECODE_GC
# =============================================================================


def _make_fake_scheduler_cls():
    class _FakeScheduler:
        def __init__(self):
            self.events = []

        def handle_freeze_gc(self, req=None):
            self.events.append("freeze")
            return "frozen"

        def process_batch_result(self, batch, result):
            self.events.append(("process", batch))
            return result

        def on_idle(self):
            self.events.append("idle")

        def handle_shutdown(self, req=None):
            self.events.append("shutdown")
            return None

    return _FakeScheduler


def test_defer_decode_gc_flag_off_invariance():
    """With SGLANG_TPU_DEFER_DECODE_GC off (default), install() wraps nothing."""
    cls = _make_fake_scheduler_cls()
    orig = (
        cls.handle_freeze_gc,
        cls.process_batch_result,
        cls.on_idle,
        cls.handle_shutdown,
    )
    with tpu_envs.SGLANG_TPU_DEFER_DECODE_GC.override(False):
        assert defer_decode_gc.install(cls) is False
    assert (
        cls.handle_freeze_gc,
        cls.process_batch_result,
        cls.on_idle,
        cls.handle_shutdown,
    ) == orig


def test_defer_decode_gc_lifecycle_no_decode_gc_and_no_memory_leak():
    """Post-warmup GC is disabled during decode (zero automatic GC and zero
    gc.callbacks added), runs deterministic lockstep collections in
    process_batch_result and full collects in on_idle (reclaiming cyclic
    garbage), and re-enables GC on shutdown."""
    was_enabled = gc.isenabled()
    cbs_before = list(gc.callbacks)
    cls = _make_fake_scheduler_cls()
    try:
        gc.enable()
        with tpu_envs.SGLANG_TPU_DEFER_DECODE_GC.override(True):
            assert defer_decode_gc.install(cls) is True
            # Idempotent re-install
            assert defer_decode_gc.install(cls) is True

        sched = cls()
        # Before handle_freeze_gc (during compilation/warmup), GC stays enabled.
        assert gc.isenabled() is True
        assert sched.handle_freeze_gc() == "frozen"
        assert gc.isenabled() is False
        assert list(gc.callbacks) == cbs_before

        # Creating >2000 cyclic objects during decode triggers ZERO automatic GC.
        collects = []
        orig_collect = gc.collect

        def spy_collect(*args):
            collects.append(args)
            return orig_collect(*args)

        class _Node:
            pass

        refs = []
        with patch.object(gc, "collect", spy_collect):
            for _ in range(1200):
                a, b = _Node(), _Node()
                a.other = b
                b.other = a
                refs.append(weakref.ref(a))
                del a, b
            assert collects == [], "automatic GC must not fire during decode"

            # Steps 1..255: no collection yet.
            for s in range(1, defer_decode_gc.GEN0_INTERVAL):
                assert sched.process_batch_result(s, s) == s
            assert collects == []

            # Step 256 (GEN0_INTERVAL): gen-0 collection runs and reclaims cycles.
            sched.process_batch_result(256, 256)
            assert collects == [(0,)]
            assert all(r() is None for r in refs), "gen-0 must reclaim cyclic objects"

            # Check deterministic gen-1 and gen-2 step boundaries.
            sched._tpu_gc_steps = defer_decode_gc.GEN1_INTERVAL - 1
            sched.process_batch_result("g1", "ok")
            assert collects[-1] == (1,)

            sched._tpu_gc_steps = defer_decode_gc.GEN2_INTERVAL - 1
            sched.process_batch_result("g2", "ok")
            assert collects[-1] == (2,)

            # on_idle collects everything when steps > 0 and resets counter.
            a, b = _Node(), _Node()
            a.other = b
            b.other = a
            idle_ref = weakref.ref(a)
            del a, b
            sched.process_batch_result("pre-idle", "ok")
            count_before_idle = len(collects)
            sched.on_idle()
            assert len(collects) == count_before_idle + 1
            assert collects[-1] == ()
            assert idle_ref() is None
            assert sched._tpu_gc_steps == 0
            # Second consecutive on_idle is a no-op (steps == 0).
            sched.on_idle()
            assert len(collects) == count_before_idle + 1

        # Shutdown re-enables GC cleanly.
        sched.handle_shutdown()
        assert gc.isenabled() is True
    finally:
        if was_enabled:
            gc.enable()
        else:
            gc.disable()


def test_defer_decode_gc_respects_already_disabled_gc_and_shutdown_exception():
    """If GC was already disabled before freeze, defer_decode_gc does not touch
    it or force-enable it on shutdown; if shutdown raises, owned GC still restores."""
    was_enabled = gc.isenabled()
    cls = _make_fake_scheduler_cls()
    try:
        with tpu_envs.SGLANG_TPU_DEFER_DECODE_GC.override(True):
            assert defer_decode_gc.install(cls) is True

        # Case 1: caller already disabled GC -> untouched.
        gc.disable()
        s1 = cls()
        s1.handle_freeze_gc()
        assert getattr(s1, "_tpu_gc_deferred", False) is False
        s1.handle_shutdown()
        assert gc.isenabled() is False

        # Case 2: shutdown raises -> GC still restored.
        class _BoomScheduler(_make_fake_scheduler_cls()):
            def handle_shutdown(self, req=None):
                raise RuntimeError("boom")

        with tpu_envs.SGLANG_TPU_DEFER_DECODE_GC.override(True):
            assert defer_decode_gc.install(_BoomScheduler) is True
        gc.enable()
        s2 = _BoomScheduler()
        s2.handle_freeze_gc()
        assert gc.isenabled() is False
        with pytest.raises(RuntimeError, match="boom"):
            s2.handle_shutdown()
        assert gc.isenabled() is True
    finally:
        if was_enabled:
            gc.enable()
        else:
            gc.disable()


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
