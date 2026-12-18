"""DSV4.1 host-cut layout guards: the host-cut layout whitelist
(compile_policy._deployment_refusals / _attn_tp_host_cut_layout)."""

import sys

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

from types import SimpleNamespace
from unittest import mock

import pytest

from sglang_tpu.envs import envs as tpu_envs

# The host-cut whitelist (compile_policy._deployment_refusals): attention DP 8 / 16 at
# attention TP 1, or, for the launch-prep flags only, the TP8 layout
# (dsv41_tp8_layout_enabled) at its own MoE EP. Layouts as (tp, attention DP,
# attention TP, MoE EP); attention DP 1 is plain TP (no DP attention).
_LAYOUTS = {
    "dp8": (8, 8, 1, 8),
    "dp16": (16, 16, 1, 16),
    "dp4_tp2": (8, 4, 2, 8),
    "dp4_attn_tp1": (4, 4, 1, 4),
    "dp8_tp2": (16, 8, 2, 16),
    "tp8_layout": (8, 1, 8, 8),
    # Layout 2: the TP8 layout with MoE EP 4 (the local-MoE seam).
    "tp8_layout_ep4": (8, 1, 8, 4),
    # MoE EP mismatches off the TP8 layout.
    "dp8_ep4": (8, 8, 1, 4),
}


def _refusals(layout, *, tp8_flag=False, served_dps=(8,), probe=True, then=None):
    """compile_policy._deployment_refusals for a DSpark DSV4.1 target at
    ``layout``, with attn_tp_runtime's real predicates on that layout. The prep
    flags' call (``served_dps`` = _PREP_FLAG_DPS) passes prep_flags, as
    _check_prep_flags_config does. ``then``: instead, return then(compile_policy)
    called on that layout."""
    from sglang_tpu import attn_tp_runtime
    from sglang_tpu.models.deepseek_v41 import compile_policy

    tp, attn_dp, attn_tp, ep = _LAYOUTS[layout]
    parallel = SimpleNamespace(
        tp_size=tp,
        moe_ep_size=ep,
        pp_size=1,
        attn_cp_size=1,
        attn_dp_size=attn_dp,
        attn_tp_size=attn_tp,
        dp_size=1,
        attn_dp_enabled=attn_dp > 1,
    )
    with (
        mock.patch.object(compile_policy, "get_parallel", lambda: parallel),
        mock.patch.object(attn_tp_runtime, "_parallel", lambda: parallel),
        mock.patch.object(attn_tp_runtime, "_serves_dsv41", lambda: True),
        tpu_envs.SGLANG_TPU_DSV41_TP8_LAYOUT.override(tp8_flag),
        mock.patch(
            "sglang.srt.layers.dp_attention.deployment_attn_dp_size",
            lambda: attn_dp,
        ),
        mock.patch(
            "sglang.srt.runtime_context.get_disagg",
            lambda: SimpleNamespace(disaggregation_mode="null"),
        ),
        mock.patch(
            "sglang.srt.runtime_context.get_schedule",
            lambda: SimpleNamespace(enable_mixed_chunk=False),
        ),
        mock.patch(
            "sglang_tpu.experimental.is_experimental_spec", lambda algorithm: True
        ),
    ):
        if then is not None:
            return then(compile_policy)
        refused = compile_policy._deployment_refusals(
            is_v41=True,
            spec_algorithm=SimpleNamespace(is_dspark=lambda: True),
            is_draft_worker=False,
            served_dps=served_dps,
            prep_flags=served_dps == compile_policy._PREP_FLAG_DPS,
        )
        if not probe:
            return refused, None
        tp8 = attn_tp_runtime.dsv41_tp8_layout_enabled()
    return refused, tp8


@pytest.mark.parametrize(
    "layout,tp8_flag,prep,relay",
    [
        # Attention TP 1: unchanged (DP16 serves the prep flags only).
        ("dp8", False, True, True),
        ("dp8", True, True, True),
        ("dp16", False, True, False),
        # Attention TP 2 under DP attention is not a served layout, at any DP size.
        ("dp4_tp2", False, False, False),
        ("dp4_tp2", True, False, False),
        ("dp8_tp2", False, False, False),
        # DP4 at attention TP 1 is not a served layout either.
        ("dp4_attn_tp1", False, False, False),
        # The TP8 layout: the launch-prep flags (the relay pad only with the Engram
        # device history: _deployment_refusals(relay=True), not probed here).
        ("tp8_layout", True, True, False),
        ("tp8_layout_ep4", True, True, False),
        # TP8 shape without SGLANG_TPU_DSV41_TP8_LAYOUT: refused.
        ("tp8_layout", False, False, False),
        ("tp8_layout_ep4", False, False, False),
    ],
)
def test_host_cut_layout_predicate(layout, tp8_flag, prep, relay):
    from sglang_tpu.models.deepseek_v41 import compile_policy

    tp8_ep4 = layout == "tp8_layout_ep4"
    for served_dps, want in ((compile_policy._PREP_FLAG_DPS, prep), ((8,), relay)):
        refused, tp8 = _refusals(layout, tp8_flag=tp8_flag, served_dps=served_dps)
        assert (refused == []) is want, (served_dps, refused)
        if not want:
            assert refused[0].startswith("attention is not DP"), refused
            # Off the TP8 layout's prep admission, EP 4 is the MoE rule's refusal too.
            assert len(refused) == (2 if tp8_ep4 else 1), refused
        assert tp8 is (layout.startswith("tp8_layout") and tp8_flag)


def test_moe_ep_rule_holds_off_the_tp8_layout():
    """The MoE EP = tp rule is exempted for the TP8 layout only: EP 4 at DP8 is
    refused with the TP8 flag set, with the MoE reason alone."""
    from sglang_tpu.models.deepseek_v41 import compile_policy

    for served_dps in (compile_policy._PREP_FLAG_DPS, (8,)):
        refused, _ = _refusals("dp8_ep4", tp8_flag=True, served_dps=served_dps)
        assert refused == ["MoE is not EP 8 (EP 4)"], refused


def test_tp8_layout_branch_is_prep_flags_only():
    """_attn_tp_host_cut_layout: the TP8 layout only with prep_flags and the TP8
    layout predicate; nothing else."""
    from sglang_tpu import attn_tp_runtime
    from sglang_tpu.models.deepseek_v41 import compile_policy

    layout = compile_policy._attn_tp_host_cut_layout
    with mock.patch.object(attn_tp_runtime, "dsv41_tp8_layout_enabled", lambda: True):
        assert layout(1, 8, prep_flags=True) == "tp8"
        assert layout(1, 8, prep_flags=False) is None
        assert layout(1, 4, prep_flags=True) is None
        assert layout(2, 8, prep_flags=True) is None
        assert layout(4, 8, prep_flags=True) is None
    with mock.patch.object(attn_tp_runtime, "dsv41_tp8_layout_enabled", lambda: False):
        assert layout(1, 8, prep_flags=True) is None
        assert layout(4, 8, prep_flags=True) is None


@pytest.mark.parametrize(
    "hbm,history,relay_tp8",
    [
        ("all", True, True),
        ("first", True, True),
        ("off", True, False),
        ("all", False, False),
        ("off", False, False),
    ],
)
def test_tp8_layout_branch_admits_the_relay_with_the_device_history(
    hbm, history, relay_tp8
):
    """_attn_tp_host_cut_layout(relay=True): the TP8 layout only with the Engram
    device history (ENGRAM_HBM on and ENGRAM_HBM_DEVICE_HISTORY) and the TP8
    layout predicate; the prep flags' answer never depends on the history."""
    from sglang_tpu import attn_tp_runtime
    from sglang_tpu.models.deepseek_v41 import compile_policy

    layout = compile_policy._attn_tp_host_cut_layout
    with (
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM.override(hbm),
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.override(history),
    ):
        with mock.patch.object(
            attn_tp_runtime, "dsv41_tp8_layout_enabled", lambda: True
        ):
            want = "tp8" if relay_tp8 else None
            assert layout(1, 8, prep_flags=False, relay=True) == want
            assert layout(1, 8, prep_flags=True, relay=True) == "tp8"
            assert layout(1, 8, prep_flags=True) == "tp8"
            assert layout(1, 8, prep_flags=False) is None
            assert layout(1, 4, prep_flags=False, relay=True) is None
            assert layout(2, 8, prep_flags=False, relay=True) is None
        with mock.patch.object(
            attn_tp_runtime, "dsv41_tp8_layout_enabled", lambda: False
        ):
            assert layout(1, 8, prep_flags=False, relay=True) is None
            assert layout(4, 8, prep_flags=False, relay=True) is None


def test_attention_tp1_layouts_never_consult_the_attention_tp_layouts():
    """DP8 / DP16 at attention TP 1 admit as before without reading the attention-TP
    layouts (byte-for-byte the old whitelist)."""
    from sglang_tpu.models.deepseek_v41 import compile_policy

    with mock.patch.object(
        compile_policy,
        "_attn_tp_host_cut_layout",
        side_effect=AssertionError("consulted"),
    ):
        for layout, served_dps in (("dp8", (8,)), ("dp8", (8, 16)), ("dp16", (8, 16))):
            refused, _ = _refusals(layout, served_dps=served_dps, probe=False)
            assert refused == []


def _check_prep_flags(compile_policy):
    """_check_prep_flags_config for both prep flags, DSpark DSV4.1 target, direct
    tracer: None when admitted, else the refusal message."""
    try:
        compile_policy._check_prep_flags_config(
            is_v41=True,
            tracer="direct",
            spec_algorithm=SimpleNamespace(is_dspark=lambda: True),
            is_draft_worker=False,
            launch_prep_cut=True,
            host_pad_prep=True,
        )
    except ValueError as e:
        return str(e)
    return None


_HISTORY_OFF = "the Engram device history is off"


@pytest.mark.parametrize(
    "layout,tp8_flag,history,hbm,refusal",
    [
        # The TP8 layout with host Engram: the prep flags need no device history.
        ("tp8_layout_ep4", True, False, "off", None),
        ("tp8_layout", True, False, "off", None),
        ("tp8_layout_ep4", True, True, "all", None),
        # The TP8 layout with HBM Engram layers but no device history: still refused.
        ("tp8_layout_ep4", True, False, "first", _HISTORY_OFF),
        ("tp8_layout_ep4", True, False, "all", _HISTORY_OFF),
        # Everywhere else the device history stays required, host Engram or not.
        ("dp8", False, False, "off", _HISTORY_OFF),
        ("dp8", True, False, "off", _HISTORY_OFF),
        ("dp16", False, False, "off", _HISTORY_OFF),
        ("dp8", False, True, "all", None),
        # The TP8 shape without the layout flag: refused by the deployment rules,
        # and the history reason with them.
        ("tp8_layout_ep4", False, False, "off", "attention is not DP"),
    ],
)
def test_prep_flags_device_history_relaxed_only_on_tp8_host_engram(
    layout, tp8_flag, history, hbm, refusal
):
    with (
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.override(history),
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM.override(hbm),
    ):
        got = _refusals(layout, tp8_flag=tp8_flag, then=_check_prep_flags)
    if refusal is None:
        assert got is None, got
    else:
        assert got is not None and refusal in got, got
    if layout == "tp8_layout_ep4" and not tp8_flag:
        assert _HISTORY_OFF in got


def test_prep_flags_history_check_never_consults_tp8_with_the_history_on():
    """With the device history on (every DP8 / DP16 recipe that serves the
    flags), the history reason never reads the TP8 layout predicate."""
    from sglang_tpu.models.deepseek_v41 import compile_policy

    with (
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.override(True),
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM.override("all"),
        mock.patch.object(
            compile_policy,
            "_tp8_layout_host_engram",
            side_effect=AssertionError("consulted"),
        ),
    ):
        for layout in ("dp8", "dp16"):
            assert _refusals(layout, then=_check_prep_flags) is None


def _sample_cut_refusal(compile_policy):
    try:
        compile_policy._refuse_extend_sample_cut_on_tp8()
    except ValueError as e:
        return str(e)
    return None


@pytest.mark.parametrize(
    "layout,tp8_flag,refused",
    [
        ("dp8", False, False),
        ("dp8", True, False),
        ("dp16", False, False),
        ("dp4_tp2", True, False),
        # The TP8 layout: always refused, EP 8 or the layout's EP 4.
        ("tp8_layout", True, True),
        ("tp8_layout_ep4", True, True),
        # TP8 shape without the layout flag: not the TP8 layout (the deployment
        # rules refuse the prep flags there instead).
        ("tp8_layout_ep4", False, False),
    ],
)
def test_extend_sample_cut_refused_only_on_the_tp8_layout(layout, tp8_flag, refused):
    """EXTEND_SAMPLE_CUT on the TP8 layout: refused whatever the TP-deterministic draw flag
    (warmup does not precompile the cut softmax + hashed draw); every other layout
    unchanged."""
    for tp_draws in (False, True):
        with tpu_envs.SGLANG_TPU_SPEC_TARGET_TP_DETERMINISTIC.override(tp_draws):
            got = _refusals(layout, tp8_flag=tp8_flag, then=_sample_cut_refusal)
        if refused:
            assert got is not None and "precompile the cut softmax + hashed draw" in got
        else:
            assert got is None, got


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
