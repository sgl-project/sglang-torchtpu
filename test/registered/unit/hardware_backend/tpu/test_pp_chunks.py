from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

from dataclasses import replace

import pytest

from sglang.srt.runtime_context import get_context
from sglang_tpu.pp_chunks import (
    StepCostModel,
    chunk_buckets,
    chunk_granularity,
    chunk_pairs,
    longest_prompt,
    pipeline_prefill_is_chunked,
    profile_points,
    stage_min_samples,
    uses_dynamic_chunks,
)

BUCKETS = [16, 4096, 8192, 12288, 16384]
ATTN = 1.5e-7  # ms per token of chunk per token of context


def _linear(tokens: int) -> float:
    """Prefix-free time of one request without its own causal attention."""
    return 12.0 + 0.0109 * tokens


def _measured(tokens: int, prefix: int, scale: float = 1.0) -> float:
    """What one stage reports: the ladder plus attention over the prefix
    and over the chunk itself."""
    return scale * (_linear(tokens) + ATTN * (tokens * prefix + tokens * tokens / 2))


def _stage(scale=1.0):
    out = []
    for tokens in BUCKETS:
        out.append((tokens, 0, _measured(tokens, 0, scale)))
        for prefix in (16384, 32768):
            out.append((tokens, prefix, _measured(tokens, prefix, scale)))
    return out


def _model(slack=0.1, granularity=4096) -> StepCostModel:
    return StepCostModel.fit([_stage(1.0), _stage(0.9)], slack, granularity)


def test_granularity_is_an_eighth_step_in_whole_blocks_when_aligned():
    assert chunk_granularity(4096, 16384, True) == 4096
    assert chunk_granularity(4352, 16384, True) == 4352
    assert chunk_granularity(16, 16384, True) == 2048
    assert chunk_granularity(1024, 16384, True) == 2048
    assert chunk_granularity(4096, 8192, True) == 4096


def test_granularity_ignores_the_block_without_alignment_or_above_a_step():
    assert chunk_granularity(4352, 16384, False) == 2048
    assert chunk_granularity(1114112, 16384, True) == 2048
    assert chunk_granularity(8192, 4096, True) == 512


def test_buckets_cover_every_granule_multiple():
    assert chunk_buckets(16384, 4096) == [4096, 8192, 12288]
    assert chunk_buckets(16384, 4352) == [4352, 8704, 13056]
    assert chunk_buckets(4096, 512) == [512, 1024, 1536, 2048, 2560, 3072, 3584]
    assert chunk_buckets(4096, 4096) == []


def test_profile_points_cover_every_bucket_and_prefixes_for_large_ones():
    points = profile_points(BUCKETS, 16384, 65536)
    assert [p for p in points if p[1] == 0] == [(b, 0) for b in BUCKETS]
    assert (16, 16384) not in points
    assert (4096, 16384) in points and (4096, 32768) in points
    assert (16384, 16384) in points and (16384, 32768) in points
    # Every point stays a step short of the model length.
    assert max(t + p for t, p in points) <= 65536 - 16384
    clipped = profile_points(BUCKETS, 16384, 40960)
    assert (16384, 8192) in clipped and (16384, 16384) not in clipped


def test_profile_points_skip_prefixes_beyond_the_schedule_capacity():
    # 16K behind 32K needs 64 * 128 + 2080 = 10,272 pairs of 256x256 tiles,
    # 16K behind 64K needs 64 * 256 + 2080 = 18,464.
    points = profile_points(BUCKETS, 32768, 262144, (13436, 256, 256))
    assert [p for p in points if p[1] == 0] == [(b, 0) for b in BUCKETS]
    assert (16384, 32768) in points and (16384, 65536) not in points
    assert (8192, 32768) in points and (8192, 65536) in points
    assert chunk_pairs((13436, 256, 256), 16384, 32768) == 10272
    assert chunk_pairs(None, 16384, 32768) == 0


def test_fit_takes_the_slowest_stage_and_removes_the_causal_term():
    model = _model()
    assert model.attn_ms_per_token_pair == pytest.approx(ATTN, rel=1e-6)
    assert model.linear_ms[16384] == pytest.approx(_linear(16384), rel=1e-6)
    assert model.target_ms == pytest.approx(1.1 * _measured(16384, 0))
    assert model.granularity == 4096
    assert model.buckets == BUCKETS


def test_fit_uses_the_median_slope_and_ignores_a_faster_prefix_run():
    stage = _stage()
    # One bucket whose far prefix point ran faster than its near one.
    stage = [(t, p, ms if (t, p) != (16384, 32768) else 100.0) for t, p, ms in stage]
    model = StepCostModel.fit([stage], 0.1, 4096)
    assert model.attn_ms_per_token_pair == pytest.approx(ATTN, rel=1e-6)


def test_fit_slope_ignores_an_offset_on_the_prefix_free_points():
    # Every prefix-free point carries 14 ms that the prefix points lack.
    stage = [(t, p, ms + (14.0 if p == 0 else 0.0)) for t, p, ms in _stage()]
    model = StepCostModel.fit([stage], 0.1, 4096)
    assert model.attn_ms_per_token_pair == pytest.approx(ATTN, rel=1e-6)
    # A bucket with a single prefix point falls back to its prefix-free one.
    single = [(t, p, ms) for t, p, ms in _stage() if p != 32768]
    model = StepCostModel.fit([single], 0.1, 4096)
    assert model.attn_ms_per_token_pair == pytest.approx(ATTN, rel=1e-6)


def test_fit_rejects_negative_slack_empty_input_and_mismatched_ladders():
    with pytest.raises(ValueError, match="slack"):
        StepCostModel.fit([_stage()], -0.1, 4096)
    with pytest.raises(ValueError, match="slack must be set"):
        StepCostModel.fit([_stage()], None, 4096)
    for bad in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="positive number of ms"):
            StepCostModel.fit([_stage()], 0.1, 4096, target_ms=bad)
    with pytest.raises(ValueError, match="no stage"):
        StepCostModel.fit([], 0.1, 4096)
    with pytest.raises(ValueError, match="different token buckets"):
        StepCostModel.fit([_stage(), [(16384, 0, 190.0)]], 0.1, 4096)


def test_stage_samples_keep_the_fastest_rank_and_reject_unequal_points():
    stage_one = [(4096, 0, 50.0), (8192, 0, 120.0)]
    assert stage_min_samples(
        [
            (1, stage_one),
            (0, [(4096, 0, 30.0), (8192, 0, 90.0)]),
            (0, [(4096, 0, 40.0), (8192, 0, 80.0)]),
            (1, stage_one),
        ]
    ) == [[(4096, 0, 30.0), (8192, 0, 80.0)], stage_one]
    with pytest.raises(ValueError, match="stage 0 timed different points"):
        stage_min_samples([(0, [(4096, 0, 30.0)]), (0, [(8192, 0, 80.0)])])


def test_a_fixed_target_ignores_kernel_speedups():
    """With the target from the profile, a speedup in the larger buckets
    shrinks the chunks behind a long prefix, which run below them; a fixed
    target keeps them, and a speedup anywhere never shrinks a chunk."""

    def faster(stage):
        return [(t, p, ms - (20.0 if t > 8192 else 0.0)) for t, p, ms in stage]

    def uniform(stage):
        return [(t, p, 0.9 * ms) for t, p, ms in stage]

    base = StepCostModel.fit([_stage()], 0.1, 4096)
    assert base.chunk(98304, 16384, 0, 0.0, 0.0) == 8192
    assert (
        StepCostModel.fit([faster(_stage())], 0.1, 4096).chunk(
            98304, 16384, 0, 0.0, 0.0
        )
        == 4096
    )
    for speedup in (faster, uniform):
        # The slack does not apply to a fixed target.
        fixed = StepCostModel.fit(
            [speedup(_stage())], 0.5, 4096, target_ms=base.target_ms
        )
        assert fixed.target_ms == base.target_ms
        for prefix, remaining in ((98304, 16384), (16384, 16384), (0, 16384)):
            assert fixed.chunk(prefix, remaining, 0, 0.0, 0.0) >= base.chunk(
                prefix, remaining, 0, 0.0, 0.0
            )


def test_a_fixed_target_below_the_top_step_rises_to_it():
    """A kernel slower than the pinned target still runs full top-bucket steps."""
    top = BUCKETS[-1]
    full_step = _linear(top) + ATTN * top * top / 2
    # The slack is ignored, so a negative one is not an error here.
    model = StepCostModel.fit([_stage()], -0.1, 4096, target_ms=50.0)
    assert model.target_ms == pytest.approx(full_step)
    assert model.chunk(0, top, 0, 0.0, 0.0) == top


def test_a_chunk_that_fits_the_target_exactly_is_admitted_whole():
    """Solving for the chunk through a square root can round an exact fit
    down by a token, which the granule then turns into a whole granule."""
    linear = {b: _linear(b) for b in BUCKETS}
    # Slopes whose exact full step the root rounds down to 16383 tokens.
    for attn in (2.409436547441535e-07, 1.1376725643485542e-07, 5.7086869130501574e-08):
        full_step = linear[16384] + attn * 16384 * 16384 / 2
        model = StepCostModel(BUCKETS, linear, attn, full_step, 4096)
        assert model.step_ms(16384, 0, 16384 * 16384) <= full_step
        assert model.chunk(0, 16384, 0, 0.0, 0.0) == 16384
    # A target far above any step admits whole chunks without solving for one.
    model = StepCostModel(BUCKETS, linear, ATTN, 1e302, 4096)
    assert model.chunk(98304, 16384, 0, 0.0, 0.0) == 16384


def test_step_time_adds_the_causal_term_of_each_chunk():
    model = _model()
    # Four 4K first chunks cost less than one 16K chunk in the same bucket.
    assert model.step_ms(16384, 0.0, 4 * 4096.0**2) < model.step_ms(
        16384, 0.0, 16384.0**2
    )


def test_first_chunk_fills_the_step():
    model = _model()
    assert model.chunk(0, 16384, 0, 0.0, 0.0) == 16384
    assert model.chunk(0, 8192, 8192, 0.0, 8192.0**2) == 8192


def test_chunk_behind_a_prefix_shrinks_to_a_bucket_that_fits():
    model = _model()
    # 16K behind 16K costs 41 ms over a full step: over the 10% slack.
    assert model.chunk(16384, 16384, 0, 0.0, 0.0) == 12288
    # Deep in a prompt only a granule fits.
    assert model.chunk(112 * 1024, 16384, 0, 0.0, 0.0) == 4096
    # The last chunk of a prompt need not be aligned.
    assert model.chunk(16384, 5000, 0, 0.0, 0.0) == 5000


def test_a_clipped_chunk_is_at_least_a_quarter_step():
    model = _model(granularity=2048)
    # Very deep in a prompt the time budget would allow under 2K tokens.
    assert model.chunk(200 * 1024, 16384, 0, 0.0, 0.0) == 4096
    # The floor never exceeds the room left in the step.
    assert model.chunk(200 * 1024, 16384, 14336, 0.0, 0.0) == 2048
    assert model.chunk(200 * 1024, 16384, 16384, 0.0, 0.0) == 0
    # Under the top-bucket target the floor ignores the step's tokens.
    assert not model.floor_counts_step
    deep = 600 * 1024
    assert model.chunk(deep, 16384, 2048, 0.0, 2048.0**2) == 4096


def test_only_a_fixed_target_makes_the_floor_count_the_step():
    def counts(target_ms):
        return StepCostModel.fit([_stage()], 0.1, 4096, target_ms=target_ms)

    assert not counts(None).floor_counts_step
    assert counts(250.0).floor_counts_step
    note = "quarter-step floor counts the step's tokens"
    assert note in counts(250.0).describe()
    assert note not in counts(None).describe()


def test_a_clipped_chunk_brings_the_step_to_a_quarter_step():
    model = replace(_model(granularity=2048), floor_counts_step=True)
    deep = 600 * 1024  # the time budget alone allows under a granule here
    assert model.chunk(deep, 16384, 0, 0.0, 0.0) == 4096
    # The floor counts the tokens already in the step.
    assert model.chunk(deep, 16384, 2048, 0.0, 2048.0**2) == 2048
    assert model.chunk(deep, 3000, 2048, 0.0, 2048.0**2) == 2048
    # A step holding a few decode tokens keeps the floor, and still finishes
    # a short request.
    assert model.chunk(deep, 16384, 37, 0.0, 37.0) == 4096 - 37
    assert model.chunk(deep, 3000, 37, 0.0, 37.0) == 3000
    # A step that already holds a quarter step gets only what the target
    # leaves; a full step has no room.
    assert model.chunk(deep, 16384, 14336, 0.0, 0.0) == 0
    assert model.chunk(deep, 16384, 16384, 0.0, 0.0) == 0


def test_a_chunk_behind_another_requests_last_chunk_keeps_the_step_on_target():
    # One pipeline stage's fit; prompts of 131,072 tokens with 117,760 cached
    # end each 13,312-token tail on a 3,072-token last chunk, and the next
    # request's first chunk joins that step.
    buckets = [512] + list(range(1024, 8193, 1024))
    ladder = [15.6, 19.4, 28.8, 38.5, 48.6, 59.4, 69.0, 82.0, 91.8]
    model = StepCostModel(buckets, dict(zip(buckets, ladder)), 8.755e-8, 104.2, 1024)
    step = (3072, 3072 * 128000.0, 3072.0**2)
    # A floor that ignores the step's tokens raises the chunk to a quarter
    # step and takes the step past the target.
    assert model.chunk(117760, 13312, *step) == 2048
    model = replace(model, floor_counts_step=True)
    chunk = model.chunk(117760, 13312, *step)
    assert chunk == 1024
    pairs, squares = step[1] + chunk * 117760.0, step[2] + chunk**2
    assert model.step_ms(4096, pairs, squares) <= model.target_ms


def test_a_step_limit_holds_the_step_to_a_smaller_bucket():
    # Buckets at every granule multiple, as the runner compiles them.
    buckets = list(range(2048, 16385, 2048))
    linear = {b: _linear(b) for b in buckets}
    model = StepCostModel(buckets, linear, ATTN, 1.1 * _measured(16384, 0), 2048)
    # A first chunk fills the limited step; a short request is untouched.
    assert model.chunk(0, 65536, 0, 0.0, 0.0, step_limit=4096) == 4096
    assert model.chunk(0, 1000, 0, 0.0, 0.0, step_limit=4096) == 1000
    # The limit wins over the quarter-step floor deep in a prompt.
    assert model.chunk(200 * 1024, 16384, 0, 0.0, 0.0, step_limit=2048) == 2048
    # 37 decode tokens in the step: the total still lands on the limit.
    assert model.chunk(0, 65536, 37, 0.0, 37.0, step_limit=4096) == 4096 - 37
    # A second request finds the limited step full.
    assert model.chunk(0, 65536, 4096, 0.0, 4096.0**2, step_limit=4096) == 0


def test_chunk_rounds_the_step_total_to_a_granule():
    model = _model()
    # 37 decode tokens sit in the step: a first chunk lands the total on
    # 16384, a chunk behind 16K on 12288.
    assert model.chunk(0, 65536, 37, 0.0, 37.0) == 16384 - 37
    assert model.chunk(16384, 65536, 37, 37.0 * 16384, 37.0) == 12288 - 37


def test_later_requests_get_what_the_step_has_left():
    model = _model()
    # A 4K chunk behind 16K costs 10 ms; a first chunk still fills the step.
    assert model.chunk(0, 16384, 4096, 4096.0 * 16384, 4096.0**2) == 12288
    # A 12K chunk behind 16K costs 30 ms; a 4K first chunk on top would take
    # the step past its target, so it waits.
    assert model.chunk(0, 16384, 12288, 12288.0 * 16384, 12288.0**2) == 0
    assert model.chunk(0, 16384, 16384, 0.0, 0.0) == 0


def test_a_slow_odd_bucket_does_not_hide_a_larger_fitting_one():
    model = _model()
    model.linear_ms[12288] = model.linear_ms[16384] + 10.0
    assert model.chunk(0, 16384, 4096, 4096.0 * 16384, 4096.0**2) == 12288


def test_without_an_attention_term_chunks_fill_the_bucket():
    model = StepCostModel.fit([[(b, 0, _linear(b)) for b in BUCKETS]], 0.0, 4096)
    assert model.attn_ms_per_token_pair == 0.0
    assert model.chunk(65536, 16384, 0, 0.0, 0.0) == 16384


def test_pairs_count_the_kernel_schedule_of_a_chunk():
    model = _model()
    assert model.pairs(4096, 0) == 0  # no schedule capacity known
    model.schedule = (10000, 256, 256)
    # 16 query blocks; block i attends to (i + 1) KV blocks.
    assert model.pairs(4096, 0) == sum(range(1, 17))
    # Behind 8K tokens each block also attends to the 32 prefix blocks.
    assert model.pairs(4096, 8192) == sum(range(1, 17)) + 16 * 32
    assert model.pairs(0, 8192) == 0


def test_the_schedule_capacity_bounds_a_chunk_deep_in_a_prompt():
    model = _model(granularity=2048)
    model.schedule = (10000, 256, 256)
    # 16K behind 48K needs 64 * (192 + ~32) pairs: over 10000.
    got = model.chunk(49152, 16384, 0, 0.0, 0.0)
    assert got % 2048 == 0 and 0 < got < 16384
    assert model.pairs(got, 49152) <= 10000
    assert model.pairs(got + 2048, 49152) > 10000
    # Pairs already in the step leave less room.
    less = model.chunk(49152, 16384, 2048, 0.0, 2048.0**2, None, 6000)
    assert less < got and model.pairs(less, 49152) <= 4000
    # A first chunk with a short prefix is not bounded.
    assert model.chunk(0, 16384, 0, 0.0, 0.0) == 16384


def test_longest_prompt_is_the_last_whose_final_chunk_fits():
    schedule = (400, 256, 256)
    longest = longest_prompt(schedule, 2048, 1 << 20)
    assert chunk_pairs(schedule, 2048, longest - 2048) <= 400
    assert chunk_pairs(schedule, 2048, longest + 1 - 2048) > 400
    assert longest_prompt(schedule, 2048, longest) == longest


def test_fit_keeps_the_schedule_capacity():
    model = StepCostModel.fit([_stage()], 0.1, 4096, (12345, 256, 512))
    assert model.schedule == (12345, 256, 512)
    assert "12345 attention pairs (256x512)" in model.describe()


def test_dynamic_chunks_use_resolved_defaults_and_exclude_decode(monkeypatch):
    monkeypatch.setenv("SGLANG_TPU_PP_DYNAMIC_CHUNKS", "1")
    with get_context().override_server_args(
        device="tpu",
        pp_size=8,
        chunked_prefill_size=16384,
        disaggregation_mode="null",
    ) as raw:
        assert raw.device is None
        assert raw.chunked_prefill_size is None
        assert uses_dynamic_chunks()
        monkeypatch.setenv("SGLANG_TPU_PP_DYNAMIC_CHUNKS", "0")
        assert pipeline_prefill_is_chunked() and not uses_dynamic_chunks()
        monkeypatch.setenv("SGLANG_TPU_PP_DYNAMIC_CHUNKS", "1")
        get_context().override("test.decode_role", disaggregation_mode="decode")
        assert not uses_dynamic_chunks()
        get_context().override("test.prefill_role", disaggregation_mode="prefill")
        assert uses_dynamic_chunks()
        get_context().override("test.no_chunks", chunked_prefill_size=-1)
        assert not uses_dynamic_chunks()


def _cliff_model(target_ms=100.0, schedule=None):
    # One stage's fit; a 64K prompt with 58,880 tokens cached brings 6,656 new tokens.
    # At 100 ms its first chunk is 5,120 tokens (86.9 ms); 6,144 tokens would take 102.3 ms.
    buckets = [512] + list(range(1024, 8193, 1024))
    ladder = [15.6, 19.4, 28.8, 38.5, 48.6, 59.4, 69.0, 82.0, 91.8]
    return StepCostModel(
        buckets, dict(zip(buckets, ladder)), 8.755e-8, target_ms, 1024, schedule
    )


def test_fill_grows_a_chunk_up_to_the_slowest_step_in_flight():
    model = _cliff_model()
    chunk = model.chunk(58880, 6656, 0, 0.0, 0.0)
    assert chunk == 5120
    six = model.step_ms(6144, 6144 * 58880.0, 6144.0**2)
    assert model.fill(58880, 6656, 0, 0.0, 0.0, chunk, six) == 6144
    # Just under that step's time the chunk stays as the planner chose it.
    assert model.fill(58880, 6656, 0, 0.0, 0.0, chunk, six - 0.01) == 5120
    # A slow enough step in flight lets the request finish in this step.
    assert model.fill(58880, 6656, 0, 0.0, 0.0, chunk, 200.0) == 6656


@pytest.mark.parametrize("ceiling", [0.0, 50.0, None])
def test_fill_needs_a_step_in_flight_slower_than_the_target(ceiling):
    model = _cliff_model()
    if ceiling is None:
        ceiling = model.target_ms
    assert model.fill(58880, 6656, 0, 0.0, 0.0, 5120, ceiling) == 5120


def test_fill_leaves_small_and_finishing_chunks_at_the_target():
    model = _cliff_model()
    # Even a chunk smaller than the target allows does not grow without a step
    # in flight slower than the target.
    assert model.fill(58880, 6656, 0, 0.0, 0.0, 2048, model.target_ms) == 2048
    # A chunk that already finishes the request is left alone.
    assert model.fill(58880, 4000, 0, 0.0, 0.0, 4000, 200.0) == 4000


def test_fill_keeps_the_step_aligned_and_within_the_limit():
    model = _cliff_model()
    # 37 decode tokens in the step: grown chunks keep the total on a granule.
    grown = model.fill(0, 65536, 37, 0.0, 37.0, 4096 - 37, 200.0)
    assert grown == 8192 - 37
    # An unaligned planner choice grows to the next granule-aligned total.
    low = _cliff_model(target_ms=40.0)
    four = low.step_ms(4096, 0.0, 4096.0**2)
    assert low.fill(0, 65536, 0, 0.0, 0.0, 3000, four + 0.01) == 4096
    # The step limit caps the growth.
    assert model.fill(0, 65536, 0, 0.0, 0.0, 2048, 200.0, step_limit=4096) == 4096
    # A planner choice of nothing can grow only when the step has room.
    assert model.fill(0, 65536, 8192, 0.0, 8192.0**2, 0, 200.0) == 0


def test_fill_stays_within_the_attention_schedule_capacity():
    loose = _cliff_model()
    tight = _cliff_model(schedule=(chunk_pairs((1, 128, 128), 5120, 58880), 128, 128))
    assert loose.fill(58880, 6656, 0, 0.0, 0.0, 5120, 200.0) == 6656
    assert tight.fill(58880, 6656, 0, 0.0, 0.0, 5120, 200.0) == 5120


def test_lap_fill_grows_past_the_in_flight_step_only_when_the_lap_gains():
    model = _cliff_model()
    # 6,144 tokens take 102.3 ms, over a 101 ms step in flight, so the fill keeps 5,120.
    assert model.fill(58880, 6656, 0, 0.0, 0.0, 5120, 101.0) == 5120
    # Eight 5,120-token launches at 101 ms: 47,104 tokens per 102.3 ms beats 46,080 per 101.
    assert model.lap_fill(58880, 6656, 0, 0.0, 0.0, 5120, 101.0, 40960, 101.0) == 6144
    # A lap holding 100,000 tokens gains less from 1,024 more than the slower step costs.
    assert model.lap_fill(58880, 6656, 0, 0.0, 0.0, 5120, 101.0, 100000, 101.0) == 5120
    # A lap already slower than the finishing step lets the request finish.
    assert model.lap_fill(58880, 6656, 0, 0.0, 0.0, 5120, 101.0, 40960, 130.0) == 6656


@pytest.mark.parametrize(
    "ceiling, lap_tokens, lap_ms", [(100.0, 40960, 101.0), (101.0, 0, 0.0)]
)
def test_lap_fill_needs_a_step_in_flight_over_the_target_and_a_lap(
    ceiling, lap_tokens, lap_ms
):
    model = _cliff_model()
    assert (
        model.lap_fill(58880, 6656, 0, 0.0, 0.0, 5120, ceiling, lap_tokens, lap_ms)
        == 5120
    )


def test_lap_fill_keeps_the_step_aligned_and_within_its_limits():
    model = _cliff_model()
    # 37 decode tokens in the step: the grown total stays on a granule.
    assert (
        model.lap_fill(0, 65536, 37, 0.0, 37.0, 4096 - 37, 200.0, 40960, 200.0)
        == 8192 - 37
    )
    # An unaligned step limit is realigned below it.
    assert (
        model.lap_fill(
            0, 65536, 0, 0.0, 0.0, 2048, 200.0, 40960, 200.0, step_limit=4500
        )
        == 4096
    )
    # A planner choice of nothing grows a whole granule when the lap gains from it.
    grown = model.lap_fill(0, 65536, 0, 0.0, 0.0, 0, 101.0, 40960, 101.0)
    assert grown > 0 and grown % model.granularity == 0
    # The attention schedule capacity stops the growth.
    tight = _cliff_model(schedule=(chunk_pairs((1, 128, 128), 5120, 58880), 128, 128))
    assert tight.lap_fill(58880, 6656, 0, 0.0, 0.0, 5120, 101.0, 40960, 130.0) == 5120


def test_fill_grows_a_chunk_the_planner_left_empty_in_a_step_over_the_target():
    model = _cliff_model()
    # A 4,096-token step deep in a prompt is already over the target.
    step = (4096, 4096 * 200000.0, 4096.0**2)
    assert model.step_ms(4096, step[1], step[2]) > model.target_ms
    assert model.chunk(0, 65536, *step) == 0
    ceiling = model.step_ms(5120, step[1], step[2] + 1024.0**2)
    assert model.fill(0, 65536, *step, 0, ceiling) == 1024


def test_fill_realigns_a_step_clamped_by_an_unaligned_limit():
    model = _cliff_model(target_ms=10.0)
    # Limit 4,500: the grown chunk stops at 4,096, not 4,500.
    assert model.fill(0, 65536, 0, 0.0, 0.0, 2048, 1000.0, step_limit=4500) == 4096
    # A request that fits the limit still finishes unaligned.
    assert model.fill(0, 4500, 0, 0.0, 0.0, 2048, 1000.0, step_limit=4500) == 4500


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
