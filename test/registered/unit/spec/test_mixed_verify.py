"""Unit tests for the mixed prefill + speculative-verify DP step rules."""

from unittest.mock import patch

import pytest

from sglang.srt.speculative import mixed_verify as mv
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    "prompt,verify,kind",
    [
        ([0, 0, 0], [3, 0, 5], mv.StepKind.DECODE),
        ([0, 0, 0], [0, 0, 0], mv.StepKind.DECODE),
        ([1024, 0, 0], [0, 0, 0], mv.StepKind.EXTEND),
        ([1024, 0, 0], [0, 2, 0], mv.StepKind.MIXED),
        ([0, 512, 0], [4, 0, 0], mv.StepKind.MIXED),
    ],
)
def test_global_step_kind(prompt, verify, kind):
    assert mv.global_step_kind(prompt, verify) is kind


def test_plan_parts():
    plan = mv.MixedVerifyPlan(
        n_prompt_rows=1000,
        n_verify=4,
        num_verify_rows=6,
        global_prompt_rows=(1000, 0),
        global_verify_bs=(4, 2),
    )

    class Mode:
        def __init__(self, kind):
            self.kind = kind

        def is_extend(self):
            return self.kind == "extend"

        def is_decode(self):
            return self.kind == "decode"

    verify = type("B", (), {"forward_mode": Mode("decode"), "mixed_verify": plan})()
    prompt = type(
        "B",
        (),
        {
            "forward_mode": Mode("extend"),
            "mixed_verify": plan,
            "mixed_verify_batch": verify,
        },
    )()
    idle = type("B", (), {"forward_mode": Mode("idle"), "mixed_verify": plan})()
    plain = type("B", (), {"forward_mode": Mode("extend"), "mixed_verify": None})()
    assert mv.mixed_parts(prompt) == (prompt, verify)
    assert mv.mixed_parts(verify) == (None, verify)
    assert mv.mixed_parts(idle) == (None, None)
    assert mv.mixed_parts(plain) == (None, None)
    assert mv.mixed_parts(None) == (None, None)


def _enabled(**over):
    mv.mixed_verify_enabled.cache_clear()
    cfg = dict(mixed=True, algo="DSPARK", dp=True, platform=True)
    cfg.update(over)
    sched = type("S", (), {"enable_mixed_chunk": cfg["mixed"]})()
    spec = type("P", (), {"speculative_algorithm": cfg["algo"]})()
    par = type("D", (), {"attn_dp_enabled": cfg["dp"]})()
    plat = type(
        "X", (), {"supports_spec_mixed_verify_dp": lambda self, a: cfg["platform"]}
    )()
    with (
        patch("sglang.srt.runtime_context.get_schedule", return_value=sched),
        patch("sglang.srt.runtime_context.get_spec", return_value=spec),
        patch("sglang.srt.runtime_context.get_parallel", return_value=par),
        patch("sglang.srt.platforms.current_platform", plat),
    ):
        out = mv.mixed_verify_enabled()
    mv.mixed_verify_enabled.cache_clear()
    return out


def test_gate_needs_every_condition():
    assert _enabled()
    assert not _enabled(mixed=False)
    assert not _enabled(algo=None)
    assert not _enabled(dp=False)
    assert not _enabled(platform=False)


def test_startup_limits():
    mv.check_mixed_verify_limits(chunk_budget=1024, overlap=True)
    for bad, match in (
        (dict(overlap=False), "overlap"),
        (dict(chunk_budget=None), "chunked prefill"),
    ):
        with pytest.raises(ValueError, match=match):
            mv.check_mixed_verify_limits(
                **{"chunk_budget": 1024, "overlap": True, **bad}
            )


@pytest.mark.parametrize("cp, tp", [(1, 2), (2, 2), (2, 1)])
def test_gather_mixed_counts_uses_the_one_hop_sync_exchange(cp, tp):
    """The per-step count gather goes through dp_attn.exchange_sync_rows (gather +
    broadcast), not gloo's world_size - 1 hop all-gather ring; it reads the first
    attention-TP rank of each DP rank."""
    from types import SimpleNamespace
    from unittest.mock import patch

    import torch

    from sglang.srt.managers.scheduler_components import dp_attn

    rows = {0: (512, 3), 1: (0, 5), 2: (64, 0)}  # per DP rank
    calls = []

    def fake_exchange(flat, local, group):
        calls.append(group)
        view = flat.view(3, cp * tp, 2)
        for dp, (p, v) in rows.items():
            view[dp, 0] = torch.tensor([p, v])
            view[dp, 1:] = -1  # other attention CP/TP ranks: never read
        assert local.tolist() == [512, 3]

    parallel = SimpleNamespace(
        tp_group=SimpleNamespace(cpu_group="cpu-group"),
        num_dp_ranks=3,
        attn_cp_size=cp,
        attn_tp_size=tp,
    )
    with (
        patch.object(dp_attn, "exchange_sync_rows", side_effect=fake_exchange),
        patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
        patch(
            "sglang.srt.distributed.utils.all_gather_single",
            side_effect=AssertionError("ring all-gather used"),
        ),
    ):
        prompts, verifies = mv.gather_mixed_counts(512, 3)
    assert calls == ["cpu-group"]
    assert prompts == [512, 0, 64] and verifies == [3, 5, 0]


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
