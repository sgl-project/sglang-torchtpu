# SPDX-License-Identifier: Apache-2.0
"""CPU checks for SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS (fused EP verify live rows).

A TARGET_VERIFY batch runs at its padded batch bucket. set_live_verify_rows
(models/deepseek_v41/fused_ep_op.py) means to route only the live requests'
verify rows, but serving calls it in _build_verify_batch, right after
ForwardBatch.init_new, which sets only the GLOBAL non-padded count; the LOCAL
count that fused EP's routing mask reads is derived later, in ModelRunner.forward
(set_local_num_token_non_padded), from the global one. These tests drive the real
ForwardBatch in that order, with the hook installed through HookRegistry itself
and the eager runner's dataclasses.replace copy: without the env every bucket row
is routed (an idle DP rank's dummy rows too); with it the local count is the live
rows (0 on an idle rank), the global count and the row shapes are unchanged, and
live rows' gating is bitwise unchanged.

    PYTHONPATH=<tree>/python:<tree> python -m pytest -q <this file>
"""

import dataclasses
import inspect
import logging
import sys
from types import SimpleNamespace

import pytest
import torch

try:
    from sglang.test.ci.ci_register import register_tpu_ci
except ImportError:  # standalone run outside the CI registry

    def register_tpu_ci(*_args, **_kwargs):
        return None


register_tpu_ci(est_time=10, suite="stage-a-test-tpu-unit", chips=1)

from sglang.srt.model_executor import forward_batch_info as fbi  # noqa: E402
from sglang.srt.model_executor.forward_batch_info import ForwardBatch  # noqa: E402
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.hooks import fused_ep_live_rows as hook_mod  # noqa: E402
from sglang_tpu.models.deepseek_v41 import fused_ep_op as op_mod  # noqa: E402

ROWS_PER_REQ = 6  # DSpark K=5: 6 verify rows per request
# Core's derivation, unwrapped from any hook a plugin load already applied. In a
# container: HookRegistry rebinds every module global that is the original.
_CORE_SET_LOCAL = (
    inspect.unwrap(ForwardBatch.__dict__["set_local_num_token_non_padded"]),
)


@pytest.fixture(autouse=True)
def _fused_ep_on(monkeypatch):
    monkeypatch.setattr(op_mod, "is_dsv41_fused_ep_enabled", lambda: True)
    monkeypatch.setattr(fbi, "enable_num_token_non_padded", lambda: True)
    op_mod._LIVE_ROWS_LOGGED[0] = 0


@pytest.fixture(autouse=True)
def _hook_installed():
    """Install the plugin's own hook_specs through HookRegistry, as serving does."""
    from sglang.srt.plugins.hook_registry import HookRegistry

    saved_hooks = {k: list(v) for k, v in HookRegistry._hooks.items()}
    saved_patched = set(HookRegistry._patched)
    HookRegistry.reset()
    ForwardBatch.set_local_num_token_non_padded = _CORE_SET_LOCAL[0]
    for target, fn, kind in hook_mod.hook_specs():
        HookRegistry.register(target, fn, kind)
    HookRegistry.apply_hooks()
    try:
        yield
    finally:
        ForwardBatch.set_local_num_token_non_padded = _CORE_SET_LOCAL[0]
        HookRegistry.reset()
        HookRegistry._hooks.update(saved_hooks)
        HookRegistry._patched.update(saved_patched)


def _served_verify_batch(padded_bs: int) -> ForwardBatch:
    """A TARGET_VERIFY batch as init_new leaves it: global count = every bucket row,
    local count not derived yet."""
    rows = padded_bs * ROWS_PER_REQ
    fb = ForwardBatch(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=padded_bs,
        input_ids=torch.zeros(rows, dtype=torch.int64),
        req_pool_indices=torch.zeros(padded_bs, dtype=torch.int64),
        seq_lens=torch.zeros(padded_bs, dtype=torch.int64),
        out_cache_loc=torch.zeros(rows, dtype=torch.int64),
        seq_lens_sum=0,
    )
    fb._init_num_token_non_padded(device="cpu", is_draft_worker=False)
    assert (
        fb.num_token_non_padded is None and fb.global_num_token_non_padded_cpu == rows
    )
    return fb


def _model_runner_forward(fb: ForwardBatch) -> int:
    """ModelRunner.forward's derivation (attention TP 1, no DP widths), then the
    eager runner's copy (EagerRunner.load_batch: dataclasses.replace) the model
    reads; returns the count fused EP masks by."""
    fb.set_local_num_token_non_padded(sharded=False)
    model_batch = dataclasses.replace(fb)
    return int(op_mod.real_row_count(model_batch))


def _route(fb: ForwardBatch, live_tokens: int) -> int:
    op_mod.set_live_verify_rows(fb, live_tokens)  # _build_verify_batch
    return _model_runner_forward(fb)


def test_served_order_without_env_routes_every_bucket_row():
    # The defect being fixed, pinned: an idle rank (0 live) routes its dummy rows.
    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS.override(False):
        assert _route(_served_verify_batch(1), 0) == ROWS_PER_REQ


def test_idle_rank_routes_no_rows():
    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS.override(True):
        fb = _served_verify_batch(1)
        assert _route(fb, 0) == 0
        # The global count (DP, attention, replay readers) is untouched.
        assert int(fb.global_num_token_non_padded) == ROWS_PER_REQ
        assert fb.global_num_token_non_padded_cpu == ROWS_PER_REQ


def test_live_rank_with_bucket_padding_routes_only_live_rows():
    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS.override(True):
        fb = _served_verify_batch(2)  # one live request in a bs-2 bucket
        assert _route(fb, ROWS_PER_REQ) == ROWS_PER_REQ
        assert fb.global_num_token_non_padded_cpu == 2 * ROWS_PER_REQ


def test_full_bucket_is_unchanged():
    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS.override(True):
        assert _route(_served_verify_batch(2), 2 * ROWS_PER_REQ) == 2 * ROWS_PER_REQ


def test_batch_without_live_count_is_untouched():
    # The mixed-step path and every non-verify forward never call
    # set_live_verify_rows; their derived count must stay as core derives it,
    # including the mixed step's own real_rows override of the global count.
    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS.override(True):
        fb = _served_verify_batch(2)
        fb.global_num_token_non_padded = torch.tensor(7, dtype=torch.int32)
        fb.global_num_token_non_padded_cpu = 7
        assert _model_runner_forward(fb) == 7
        assert op_mod._LIVE_ROWS_LOGGED[0] == 0


def test_warmup_derivation_without_live_count_is_untouched():
    # decoder_compile_policy's warmup derives the local count itself (no live count).
    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS.override(True):
        fb = _served_verify_batch(1)
        fb.set_local_num_token_non_padded(sharded=False)
        assert int(fb.num_token_non_padded) == ROWS_PER_REQ


@pytest.mark.parametrize(
    "local_expert_live,want", [(False, 2 * ROWS_PER_REQ), (True, ROWS_PER_REQ)]
)
def test_layout2_local_moe_takes_the_live_count_without_fused_ep(
    monkeypatch, local_expert_live, want
):
    # Layout 2 runs with fused EP off. With SGLANG_TPU_DSV41_LOCAL_EXPERT_LIVE_ROWS the
    # verify batch is tagged all the same, so the local count (the MoE row bound
    # local_expert_moe masks by) is the live rows; without it nothing changes.
    monkeypatch.setattr(op_mod, "is_dsv41_fused_ep_enabled", lambda: False)
    with (
        tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS.override(False),
        tpu_envs.SGLANG_TPU_DSV41_LOCAL_EXPERT_MOE.override(True),
        tpu_envs.SGLANG_TPU_DSV41_LOCAL_EXPERT_LIVE_ROWS.override(local_expert_live),
    ):
        fb = _served_verify_batch(2)  # one live request in a bs-2 bucket
        assert _route(fb, ROWS_PER_REQ) == want
        assert fb.global_num_token_non_padded_cpu == 2 * ROWS_PER_REQ


def test_consecutive_idle_and_live_batches():
    # The tag is per batch and consumed: an idle step, a live step and an untagged
    # step in a row each get their own count, and a re-derivation (same batch)
    # falls back to core's count instead of reusing a stale tag.
    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS.override(True):
        assert _route(_served_verify_batch(2), 0) == 0
        assert _route(_served_verify_batch(2), ROWS_PER_REQ) == ROWS_PER_REQ
        assert _model_runner_forward(_served_verify_batch(2)) == 2 * ROWS_PER_REQ
        fb = _served_verify_batch(2)
        assert _route(fb, 0) == 0
        assert _model_runner_forward(fb) == 2 * ROWS_PER_REQ


def _patch_parallel(monkeypatch, *, attn_tp_size, attn_tp_rank, dp_widths, slot=0):
    from sglang.srt.layers import dp_attention

    par = SimpleNamespace(attn_tp_size=attn_tp_size, attn_tp_rank=attn_tp_rank)
    monkeypatch.setattr(fbi, "get_parallel", lambda: par)
    monkeypatch.setattr(dp_attention, "require_mlp_tp_gather", lambda: dp_widths)
    monkeypatch.setattr(dp_attention, "dp_slot_in", lambda per_rank: slot)
    monkeypatch.setattr(fbi, "dp_slot_in", lambda per_rank: slot)


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("attn_tp", [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("dp_widths", [False, True])
@pytest.mark.parametrize("live_reqs", [0, 1, 2])
def test_local_count_is_cores_derivation_of_the_live_rows(
    monkeypatch, sharded, attn_tp, dp_widths, live_reqs
):
    # The count is the DP GROUP's live rows: core's derivation run unsharded with
    # the live rows as the global count, on every attn-TP rank and whatever the
    # forward's sharded stamp (under DP attention it is "sharded" even at attention
    # TP 1). Under the attention-TP2 token replica both pair members hold the
    # group's rows, so both must mask by the group count (fused_ep_op
    # check_replica_rows); a per-rank shard count would drop rank 1's rows.
    _patch_parallel(
        monkeypatch,
        attn_tp_size=attn_tp[0],
        attn_tp_rank=attn_tp[1],
        dp_widths=dp_widths,
    )
    live = live_reqs * ROWS_PER_REQ
    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS.override(True):
        fb = _served_verify_batch(2)
        ref = _served_verify_batch(2)
        if dp_widths:
            fb.global_num_tokens_cpu = ref.global_num_tokens_cpu = [12] * 8
        op_mod.set_live_verify_rows(fb, live)
        fb.set_local_num_token_non_padded(sharded=sharded)
        ref.global_num_token_non_padded = torch.tensor(live, dtype=torch.int32)
        _CORE_SET_LOCAL[0](ref, sharded=False)
        assert int(fb.num_token_non_padded) == int(ref.num_token_non_padded) == live
        assert int(fb.global_num_token_non_padded) == 2 * ROWS_PER_REQ


# Per-DP widths: (require_mlp_tp_gather, this rank's slot, global_num_tokens_cpu).
# Distinct widths and a nonzero slot pin the slot selection; the non-gather case
# pins the counts[0] branch; widths above the 12-row bucket are DP max padding.
_WIDTH_CASES = [
    (True, 3, [12, 18, 24, 12, 30, 12, 36, 12]),
    (True, 6, [12, 18, 24, 12, 30, 12, 36, 12]),
    (False, 5, [24, 12, 12, 12, 12, 12, 12, 12]),
    (True, 0, [24] * 8),
]


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("attn_tp", [(1, 0), (2, 1)])
@pytest.mark.parametrize("case", _WIDTH_CASES)
@pytest.mark.parametrize("live_reqs", [0, 1, 2])
def test_local_count_matches_core_for_distinct_widths_and_slots(
    monkeypatch, sharded, attn_tp, case, live_reqs
):
    gather, slot, widths = case
    _patch_parallel(
        monkeypatch,
        attn_tp_size=attn_tp[0],
        attn_tp_rank=attn_tp[1],
        dp_widths=gather,
        slot=slot,
    )
    live = live_reqs * ROWS_PER_REQ
    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS.override(True):
        fb, ref = _served_verify_batch(2), _served_verify_batch(2)
        fb.global_num_tokens_cpu = ref.global_num_tokens_cpu = list(widths)
        op_mod.set_live_verify_rows(fb, live)
        fb.set_local_num_token_non_padded(sharded=sharded)
        ref.global_num_token_non_padded = torch.tensor(live, dtype=torch.int32)
        _CORE_SET_LOCAL[0](ref, sharded=False)
        # The group's live prefix, whatever the padded width and attn-TP rank.
        assert int(fb.num_token_non_padded) == int(ref.num_token_non_padded) == live


@pytest.mark.parametrize("live_reqs", [0, 1, 2])
def test_attn_tp2_pair_both_ranks_mask_by_the_group_count(monkeypatch, live_reqs):
    # Attention TP2 token replica: rank 0 and rank 1 of a pair hold the
    # same group rows and must mask by the same group count. The old per-rank shard
    # count gave rank 1 clamp(live - 6, 0, 6), i.e. 0 for one live request.
    live = live_reqs * ROWS_PER_REQ
    counts = []
    for rank in (0, 1):
        _patch_parallel(monkeypatch, attn_tp_size=2, attn_tp_rank=rank, dp_widths=True)
        with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS.override(True):
            fb = _served_verify_batch(2)
            fb.global_num_tokens_cpu = [12] * 8
            op_mod.set_live_verify_rows(fb, live)
            fb.set_local_num_token_non_padded(sharded=True)
            counts.append(int(fb.num_token_non_padded))
    assert counts == [live, live]


# 11dd5d4126 derived the count with the forward's attn-TP stamp (sharded=True under
# DP attention); 46044ea58f derives it unsharded. At attention TP 1 the two must be
# the same number for every width, slot and live count: that is what keeps the
# TP1/DP8 lr2 pairs run on 11dd5d4126 valid for the folded 46044ea58f.
_TP1_WIDTHS = [6, 12, 18, 24, 36, 48, 96, 192, 384, 768, 1536]


@pytest.mark.parametrize("width", _TP1_WIDTHS)
def test_attn_tp1_shard_count_equals_unsharded_count(monkeypatch, width):
    _patch_parallel(monkeypatch, attn_tp_size=1, attn_tp_rank=0, dp_widths=True)
    for live in range(0, width + 7):
        assert fbi.compute_local_num_token_non_padded_cpu(
            live, width, sharded=True
        ) == fbi.compute_local_num_token_non_padded_cpu(live, width, sharded=False)


@pytest.mark.parametrize("case", _WIDTH_CASES)
@pytest.mark.parametrize("live_reqs", [0, 1, 2])
def test_attn_tp1_served_count_matches_the_stamped_derivation(
    monkeypatch, case, live_reqs
):
    # Served path twice at attention TP 1: as folded (unsharded), and with the
    # derivation forced to the forward's stamp (sharded=True, 11dd5d4126's call).
    gather, slot, widths = case
    _patch_parallel(
        monkeypatch, attn_tp_size=1, attn_tp_rank=0, dp_widths=gather, slot=slot
    )
    live = live_reqs * ROWS_PER_REQ
    core = fbi.compute_local_num_token_non_padded_cpu
    calls = []

    def stamped(g, w, *, sharded):
        calls.append(sharded)
        return core(g, w, sharded=True)

    counts = []
    for force_stamp in (False, True):
        if force_stamp:
            monkeypatch.setattr(fbi, "compute_local_num_token_non_padded_cpu", stamped)
        with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS.override(True):
            fb = _served_verify_batch(2)
            fb.global_num_tokens_cpu = list(widths)
            op_mod.set_live_verify_rows(fb, live)
            fb.set_local_num_token_non_padded(sharded=True)
            counts.append(int(fb.num_token_non_padded))
    # The forced pass really went through the wrapper (the op's call site, unsharded).
    assert calls == [False]
    assert counts == [live, live]


# Slot-sensitive widths: the selected slot's width differs from the other slots',
# and some widths are below the live count, so the clamp min(live, width) exposes a
# wrong slot (or counts[0] under gather, or the batch's own 12-row width).
_SLOT_CASES = [
    # (require_mlp_tp_gather, slot, widths, live, expected)
    (True, 3, [6, 6, 6, 12, 6, 6, 18, 6], 12, 12),
    (True, 6, [6, 12, 6, 12, 6, 12, 18, 12], 18, 18),
    (True, 1, [24, 6, 24, 24, 24, 24, 24, 24], 12, 6),
    (True, 0, [6, 24, 24, 24, 24, 24, 24, 24], 12, 6),
    (False, 5, [6, 24, 24, 24, 24, 24, 24, 24], 12, 6),
    (False, 2, [12, 6, 6, 6, 6, 6, 6, 6], 12, 12),
]


@pytest.mark.parametrize("attn_tp", [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("case", _SLOT_CASES)
def test_live_count_uses_the_selected_slot_width(monkeypatch, attn_tp, case):
    gather, slot, widths, live, expected = case
    _patch_parallel(
        monkeypatch,
        attn_tp_size=attn_tp[0],
        attn_tp_rank=attn_tp[1],
        dp_widths=gather,
        slot=slot,
    )
    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS.override(True):
        fb = _served_verify_batch(2)
        fb.global_num_tokens_cpu = list(widths)
        op_mod.set_live_verify_rows(fb, live)
        fb.set_local_num_token_non_padded(sharded=True)
        assert int(fb.num_token_non_padded) == expected


def test_served_entry_model_runner_prepare_eager_forward_batch(monkeypatch, caplog):
    # Gate (1): drive ModelRunner._prepare_eager_forward_batch, the served caller
    # of set_local_num_token_non_padded, as DP attention runs it: MLP-sync widths
    # present and the forward stamped sharded (require_gathered_buffer) at
    # attention TP 1. 2cb9067442 returned early here (sharded=True) and logged
    # nothing in serving.
    from sglang.srt.model_executor import model_runner as mr

    _patch_parallel(monkeypatch, attn_tp_size=1, attn_tp_rank=0, dp_widths=True)

    def stamp_mlp_sync(self, model_runner):
        self.attn_tp_sequence_sharded = True  # DP attention: gathered buffer

    monkeypatch.setattr(ForwardBatch, "prepare_mlp_sync_batch", stamp_mlp_sync)
    monkeypatch.setattr(mr, "is_dsa_enable_prefill_cp", lambda: False)
    monkeypatch.setattr(mr, "is_mla_cp_enabled", lambda: False)
    runner = SimpleNamespace(lora_manager=None, hisparse_coordinator=None)

    def served(live_reqs, env):
        with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS.override(env):
            fb = _served_verify_batch(2)
            fb.global_num_tokens_cpu = [2 * ROWS_PER_REQ] * 8
            op_mod.set_live_verify_rows(fb, live_reqs * ROWS_PER_REQ)
            mr.ModelRunner._prepare_eager_forward_batch(runner, fb)
            assert fb.attn_tp_sequence_sharded is True
            return int(op_mod.real_row_count(dataclasses.replace(fb)))

    assert served(0, env=False) == 2 * ROWS_PER_REQ  # the defect: idle rows routed
    with caplog.at_level(logging.INFO, logger=op_mod.logger.name):
        assert served(0, env=True) == 0  # idle rank
        assert served(1, env=True) == ROWS_PER_REQ  # live with bucket padding
        assert served(2, env=True) == 2 * ROWS_PER_REQ
    assert "used=True live=0 local=0 total=12 sharded=True" in caplog.text


def test_without_the_hook_the_tag_does_nothing():
    # Guards the registration: with core's derivation unwrapped, the served order
    # routes every row again, so a missing hook fails the tests above.
    ForwardBatch.set_local_num_token_non_padded = _CORE_SET_LOCAL[0]
    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS.override(True):
        assert _route(_served_verify_batch(1), 0) == ROWS_PER_REQ


def test_count_dtype_shape_match_core_derivation():
    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS.override(True):
        ref = _served_verify_batch(1)
        ref.set_local_num_token_non_padded(sharded=False)
        fb = _served_verify_batch(1)
        _route(fb, 0)
        assert fb.num_token_non_padded.dtype == ref.num_token_non_padded.dtype
        assert fb.num_token_non_padded.shape == ref.num_token_non_padded.shape


def _gating(fb: ForwardBatch, hidden: torch.Tensor, weight: torch.Tensor):
    moe = SimpleNamespace(gate=lambda h: h @ weight)
    return op_mod.local_gating_logits(moe, hidden, op_mod.real_row_count(fb))


def test_dp8_lockstep_shapes_and_bitwise_live_rows():
    # Eight DP ranks run one bucket in lockstep (bs 2 = 12 rows each): rank 0 has
    # two live requests, rank 1 one, ranks 2-7 none. Every rank keeps all 12 rows
    # (so every collective sees equal shapes); only the routing mask changes, and
    # the live rows' logits are bitwise those without the fix.
    torch.manual_seed(0)
    weight = torch.randn(32, 384)
    live_per_rank = [2, 1, 0, 0, 0, 0, 0, 0]
    for live_reqs in live_per_rank:
        hidden = torch.randn(2 * ROWS_PER_REQ, 32)
        with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS.override(False):
            fb_off = _served_verify_batch(2)
            _route(fb_off, live_reqs * ROWS_PER_REQ)
            off = _gating(fb_off, hidden, weight)
        with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS.override(True):
            fb_on = _served_verify_batch(2)
            _route(fb_on, live_reqs * ROWS_PER_REQ)
            on = _gating(fb_on, hidden, weight)
        live = live_reqs * ROWS_PER_REQ
        assert on.shape == off.shape == (2 * ROWS_PER_REQ, 384)
        assert torch.equal(on[:live].view(torch.int32), off[:live].view(torch.int32))
        assert torch.isneginf(on[live:]).all()
        assert torch.isfinite(off).all()  # today: every row routed


def test_hook_spec_is_registered_by_the_plugin():
    from sglang.srt.plugins.hook_registry import HookType

    ((target, fn, kind),) = hook_mod.hook_specs()
    _module, cls, method = target.rsplit(".", 2)
    assert (cls, method) == ("ForwardBatch", "set_local_num_token_non_padded")
    assert fn is hook_mod.lower_local_count and kind == HookType.AROUND
    import importlib.util

    origin = importlib.util.find_spec("sglang_tpu.hooks").origin
    assert "HOOKS.extend(fused_ep_live_rows_hooks())" in open(origin).read()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
