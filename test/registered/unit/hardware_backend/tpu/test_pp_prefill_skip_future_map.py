"""CPU unit tests for sglang_tpu.hooks.pp_prefill_skip_future_map."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang_tpu.hooks.pp_prefill_skip_future_map import (  # noqa: E402
    skip_pd_prefill_prep_batch_result_stash,
    skip_pd_prefill_relay_forward_payload,
)

register_cpu_ci(est_time=5, suite="stage-a-test-cpu")


class _FakeFutureMap:
    def __init__(self):
        self.calls = 0

    def stash(self, *args, **kwargs):
        self.calls += 1


class _FakeSpecAlgo:
    def __init__(self, dflash: bool):
        self._dflash = dflash

    def is_dflash_family(self) -> bool:
        return self._dflash


@pytest.mark.parametrize(
    (
        "has_wave",
        "mode",
        "beam_tail",
        "uocr_runtime",
        "next_draft_input",
        "is_dflash",
        "expect_skipped",
    ),
    [
        pytest.param(
            True,
            DisaggregationMode.PREFILL,
            None,
            None,
            None,
            False,
            True,
            id="pd_prefill_no_draft",
        ),
        pytest.param(
            True,
            DisaggregationMode.PREFILL,
            None,
            None,
            object(),
            True,
            True,
            id="pd_prefill_dflash",
        ),
        pytest.param(
            True,
            DisaggregationMode.PREFILL,
            None,
            None,
            object(),
            False,
            False,
            id="pd_prefill_eagle_kept",
        ),
        pytest.param(
            True,
            DisaggregationMode.PREFILL,
            object(),
            None,
            None,
            False,
            False,
            id="pd_prefill_beam_kept",
        ),
        pytest.param(
            True,
            DisaggregationMode.PREFILL,
            None,
            object(),
            None,
            False,
            False,
            id="pd_prefill_uocr_kept",
        ),
        pytest.param(
            True,
            DisaggregationMode.DECODE,
            None,
            None,
            None,
            False,
            False,
            id="pd_decode_kept",
        ),
        pytest.param(
            False,
            DisaggregationMode.PREFILL,
            None,
            None,
            None,
            False,
            False,
            id="no_wave_kept",
        ),
    ],
)
def test_relay_forward_payload_gating(
    has_wave,
    mode,
    beam_tail,
    uocr_runtime,
    next_draft_input,
    is_dflash,
    expect_skipped,
):
    original = Mock(return_value="relayed")
    scheduler = SimpleNamespace(
        _pp_wave=object() if has_wave else None,
        disaggregation_mode=mode,
        uocr_runtime=uocr_runtime,
    )
    batch = SimpleNamespace(
        beam_tail=beam_tail,
        spec_algorithm=_FakeSpecAlgo(is_dflash),
    )
    batch_result = SimpleNamespace(next_draft_input=next_draft_input)

    res = skip_pd_prefill_relay_forward_payload(
        original, scheduler, batch, "indices", batch_result
    )
    if expect_skipped:
        assert res is None
        original.assert_not_called()
    else:
        assert res == "relayed"
        original.assert_called_once()


@pytest.mark.parametrize(
    ("has_wave", "mode", "spec_relay", "expected_calls"),
    [
        pytest.param(
            True, DisaggregationMode.PREFILL, False, 0, id="pd_prefill_skips_stash"
        ),
        pytest.param(
            True,
            DisaggregationMode.PREFILL,
            True,
            1,
            id="pd_prefill_spec_relay_keeps_stash",
        ),
        pytest.param(
            True, DisaggregationMode.DECODE, False, 1, id="pd_decode_keeps_stash"
        ),
        pytest.param(
            False, DisaggregationMode.PREFILL, False, 1, id="no_wave_keeps_stash"
        ),
    ],
)
def test_prep_batch_result_stash_gating(has_wave, mode, spec_relay, expected_calls):
    fm = _FakeFutureMap()
    scheduler = SimpleNamespace(
        _pp_wave=object() if has_wave else None,
        disaggregation_mode=mode,
        _pp_spec_relay=spec_relay,
        future_map=fm,
    )

    def fake_original(sched, batch, mb_metadata, pp_outputs):
        sched.future_map.stash("idx", "payload")
        return "result"

    out = skip_pd_prefill_prep_batch_result_stash(
        fake_original, scheduler, "batch", "meta", "outputs"
    )
    assert out == "result"
    assert fm.calls == expected_calls
    # Ensure future_map.stash is restored cleanly after the call.
    fm.stash("idx2", "payload2")
    assert fm.calls == expected_calls + 1
