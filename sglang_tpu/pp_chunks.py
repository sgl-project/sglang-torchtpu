# SPDX-License-Identifier: Apache-2.0
"""Profiled step costs for pipeline prefill.

A step costs a bucket-dependent linear term plus attention work proportional
to each chunk's length times its prefix, plus half its squared length.
The slowest stage determines the shared cost curve and target latency.
Chunks are page-aligned; an optional schedule bound limits attention tasks.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median

# Buckets below a quarter of the largest one are timed without a prefix only.
_PREFIX_PROFILE_MIN_DIVISOR = 4
# Float rounding allowed when a chunk is checked against the target.
_FIT_TOLERANCE_MS = 1e-6


def chunk_granularity(block_size: int, max_tokens: int, block_aligned: bool) -> int:
    """Token multiple that prefill chunks are cut at: an eighth of a step,
    rounded up to whole KV blocks when chunk ends must stay block aligned and
    a step spans at least one block. A block larger than a step leaves the
    scheduler's own split to stop a chunk at the block boundary."""
    granule = max(max_tokens // 8, 1)
    if block_aligned and block_size <= max_tokens:
        granule = -(-granule // block_size) * block_size
    return granule


def chunk_block_size(page_size: int) -> int:
    """The block chunk ends align to: the KV page, and the Muse PP prefill
    stage's row alignment when that stage runs."""
    from sglang_tpu.envs import envs

    if envs.SGLANG_TPU_MUSE_PP_PREFILL.get():
        from sglang_tpu.megakernels.muse_megakernel.prefill.pp.stage import ROW_ALIGN

        return math.lcm(page_size, ROW_ALIGN)
    return page_size


def chunk_buckets(max_tokens: int, granularity: int) -> list[int]:
    """Token buckets at every granule multiple below ``max_tokens``."""
    return list(range(granularity, max_tokens, granularity))


def parse_skip_buckets(
    raw: str | None, *, granularity: int, max_tokens: int
) -> frozenset[int]:
    """Parse ``SGLANG_TPU_PP_SKIP_BUCKETS`` into a validated set of bucket sizes.

    Args:
        raw: Comma-separated positive token counts (for example ``"7168"``), or
            empty/None when no buckets are skipped.
        granularity: Chunk token granularity (positive integer).
        max_tokens: Top extend token bucket ceiling (never skippable).

    Returns:
        Validated ``frozenset[int]`` of intermediate bucket sizes to omit.

    Raises:
        ValueError: If any entry is not a positive integer, is not a multiple
            of ``granularity``, equals ``granularity``, or is ``>= max_tokens``.
    """
    if raw is None or not raw.strip() or raw.strip() == "None":
        return frozenset()
    skipped: set[int] = set()
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        try:
            value = int(token)
        except ValueError as exc:
            raise ValueError(
                f"SGLANG_TPU_PP_SKIP_BUCKETS contains non-integer entry {token!r}."
            ) from exc
        if value <= 0:
            raise ValueError(
                f"SGLANG_TPU_PP_SKIP_BUCKETS entry {value} must be positive."
            )
        if value >= max_tokens:
            raise ValueError(
                f"SGLANG_TPU_PP_SKIP_BUCKETS cannot skip top bucket or above: "
                f"{value} >= {max_tokens}."
            )
        if value == granularity:
            raise ValueError(
                f"SGLANG_TPU_PP_SKIP_BUCKETS cannot skip the minimum granularity "
                f"bucket {granularity}."
            )
        if value % granularity != 0:
            raise ValueError(
                f"SGLANG_TPU_PP_SKIP_BUCKETS entry {value} must be a multiple of "
                f"granularity {granularity}."
            )
        skipped.add(value)
    return frozenset(skipped)


def filter_chunk_buckets(
    buckets: Sequence[int], skip_buckets: frozenset[int], *, max_tokens: int
) -> list[int]:
    """Return sorted unique buckets with ``skip_buckets`` removed while
    preserving the lowest bucket and the ``max_tokens`` ceiling.

    Args:
        buckets: Candidate compiled token bucket sizes.
        skip_buckets: Validated intermediate bucket sizes to drop.
        max_tokens: Top extend token ceiling that must remain present.
    """
    ordered = sorted(set(buckets))
    if not skip_buckets or not ordered:
        return ordered
    protected = {ordered[0], max_tokens}
    return [b for b in ordered if b not in skip_buckets or b in protected]


def round_up_step_limit(buckets: Sequence[int], step_limit: int) -> int:
    """Round a positive ``step_limit`` up to the smallest compiled bucket
    ``>= step_limit`` (capped at ``buckets[-1]``).

    When an intermediate bucket is omitted (e.g. skipping ``7168`` in
    ``[1024..6144, 8192]``), ``_step_limit_from_pending`` can still compute a
    granule multiple equal to the omitted bucket; rounding up avoids silently
    clamping the step down to the previous bucket (``6144``).

    Args:
        buckets: Sorted positive compiled token buckets.
        step_limit: Desired per-step token cap.
    """
    if step_limit <= 0 or not buckets:
        return step_limit
    for bucket in buckets:
        if bucket >= step_limit:
            return bucket
    return buckets[-1]


def chunk_pairs(schedule: tuple[int, int, int] | None, chunk: int, prefix: int) -> int:
    """(query block, KV block) pairs the attention kernel schedules for a
    chunk behind a prefix with ``schedule`` = (capacity, query tile, KV
    tile): every query block attends to the KV blocks up to its own last
    token. 0 without a schedule."""
    if schedule is None or chunk <= 0:
        return 0
    _, bq, bkv = schedule
    total = 0
    for start in range(0, chunk, bq):
        total += -(-(prefix + min(start + bq, chunk)) // bkv)
    return total


def longest_prompt(schedule: tuple[int, int, int], chunk: int, context_len: int) -> int:
    """Longest prompt, up to ``context_len``, whose last ``chunk`` tokens fit
    the ``schedule`` capacity; a chunk at the start of a prompt must fit."""
    low, high = chunk, context_len
    while low < high:
        mid = (low + high + 1) // 2
        if chunk_pairs(schedule, chunk, mid - chunk) <= schedule[0]:
            low = mid
        else:
            high = mid - 1
    return low


def profile_points(
    buckets: list[int],
    max_tokens: int,
    max_model_len: int,
    schedule: tuple[int, int, int] | None = None,
) -> list[tuple[int, int]]:
    """(tokens, prefix) pairs to time as one request: every bucket without a
    prefix, and the larger buckets behind one and two steps of prefix,
    staying a step short of the model length. A prefixed point whose
    attention pairs exceed the ``schedule`` capacity is left out, since the
    kernel cannot run it."""
    points = []
    for bucket in buckets:
        points.append((bucket, 0))
        if bucket * _PREFIX_PROFILE_MIN_DIVISOR < max_tokens:
            continue
        for prefix in (max_tokens, 2 * max_tokens):
            prefix = min(prefix, max_model_len - max_tokens - bucket)
            if prefix <= 0 or (bucket, prefix) in points:
                continue
            if (
                schedule is not None
                and chunk_pairs(schedule, bucket, prefix) > schedule[0]
            ):
                continue
            points.append((bucket, prefix))
    return points


def stage_min_samples(
    reports: list[tuple[int, list[tuple[int, int, float]]]],
) -> list[list[tuple[int, int, float]]]:
    """One sample list per pipeline stage from every rank's (stage, samples):
    the fastest rank of a stage per point. The ranks of a stage meet in its
    collectives, so a rank that launches late makes the others wait; the
    shortest time is the step's own device time. The ranks of a stage must
    time the same points."""
    stages: dict[int, dict[tuple[int, int], float]] = {}
    points: dict[int, set[tuple[int, int]]] = {}
    for stage, samples in reports:
        keys = {(int(tokens), int(prefix)) for tokens, prefix, _ in samples}
        if points.setdefault(stage, keys) != keys:
            raise ValueError(
                f"the ranks of stage {stage} timed different points: "
                f"{sorted(points[stage])} and {sorted(keys)}"
            )
        timed = stages.setdefault(stage, {})
        for tokens, prefix, ms in samples:
            key = (int(tokens), int(prefix))
            timed[key] = min(timed.get(key, math.inf), float(ms))
    return [
        [(tokens, prefix, ms) for (tokens, prefix), ms in sorted(timed.items())]
        for _, timed in sorted(stages.items())
    ]


def is_step_target_ms(value: float) -> bool:
    """Whether ``value`` can be a fixed step target: positive and finite."""
    return math.isfinite(value) and value > 0


@dataclass
class StepCostModel:
    """Per-stage step time in ms as a function of the step's shape."""

    buckets: list[int]
    linear_ms: dict[int, float]
    attn_ms_per_token_pair: float
    target_ms: float
    granularity: int
    # (pairs, bq, bkv) the attention kernel schedules per step, or None.
    schedule: tuple[int, int, int] | None = None
    # Whether the quarter-step floor counts the tokens already in the step.
    floor_counts_step: bool = False

    @classmethod
    def fit(
        cls,
        stage_samples: list[list[tuple[int, int, float]]],
        slack: float | None,
        granularity: int,
        schedule: tuple[int, int, int] | None = None,
        target_ms: float | None = None,
    ) -> "StepCostModel":
        """``stage_samples`` holds one list of (tokens, prefix, ms) per
        stage. Every stage yields a ladder and a slope; the model keeps the
        slowest ladder entry per bucket and the largest slope. The target is
        a prefix-free top-bucket step plus ``slack``. A fixed ``target_ms``
        replaces it and ignores the slack; it is raised to the modeled
        prefix-free top-bucket step (slowest ladder entry plus largest slope)
        when that is slower, so a full chunk always fits. While ``target_ms``
        covers that step, profiled costs never move the target, and a kernel
        speedup that lowers the fitted ladder or slope never shrinks a chunk.
        A fixed target also makes the quarter-step floor count the step's
        tokens (see ``chunk``)."""
        if target_ms is None and (slack is None or slack < 0):
            raise ValueError(f"the chunk slack must be set and nonnegative: {slack}")
        if not stage_samples:
            raise ValueError("no stage reported step timings")
        ladders: list[dict[int, float]] = []
        slopes: list[float] = []
        for samples in stage_samples:
            timed: dict[tuple[int, int], float] = {}
            for tokens, prefix, ms in samples:
                key = (int(tokens), int(prefix))
                timed[key] = min(timed.get(key, math.inf), float(ms))
            base = {t: ms for (t, p), ms in timed.items() if p == 0}
            # The slope of each bucket comes from its two prefix points;
            # a bucket with one prefix point uses its prefix-free point.
            stage_slopes = []
            for t in base:
                prefixed = sorted(
                    (p, ms) for (tt, p), ms in timed.items() if tt == t and p > 0
                )
                if len(prefixed) >= 2:
                    (p1, ms1), (p2, ms2) = prefixed[0], prefixed[-1]
                    stage_slopes.append(max((ms2 - ms1) / (t * (p2 - p1)), 0.0))
                elif prefixed:
                    p1, ms1 = prefixed[0]
                    stage_slopes.append(max((ms1 - base[t]) / (t * p1), 0.0))
            attn = median(stage_slopes) if stage_slopes else 0.0
            ladders.append(
                {t: max(ms - attn * t * t / 2, 0.0) for t, ms in base.items()}
            )
            slopes.append(attn)
        buckets = sorted(ladders[0])
        if any(sorted(ladder) != buckets for ladder in ladders):
            raise ValueError(
                "stages timed different token buckets: "
                + ", ".join(str(sorted(ladder)) for ladder in ladders)
            )
        linear = {b: max(ladder[b] for ladder in ladders) for b in buckets}
        attn = max(slopes)
        top = buckets[-1]
        full_step = linear[top] + attn * top * top / 2
        if target_ms is None:
            target = full_step * (1.0 + slack)
        elif not is_step_target_ms(target_ms):
            raise ValueError(
                f"the chunk step target must be a positive number of ms: {target_ms}"
            )
        else:
            target = max(float(target_ms), full_step)
        return cls(
            buckets,
            linear,
            attn,
            target,
            int(granularity),
            schedule=schedule,
            floor_counts_step=target_ms is not None,
        )

    def pairs(self, chunk: int, prefix: int) -> int:
        """(query block, KV block) pairs the attention kernel schedules for
        a chunk behind a prefix: every query block attends to the KV blocks
        up to its own last token. 0 without a schedule capacity."""
        return chunk_pairs(self.schedule, chunk, prefix)

    def step_ms(
        self, padded_tokens: int, token_pairs: float, token_squares: float
    ) -> float:
        return self.linear_ms[padded_tokens] + self.attn_ms_per_token_pair * (
            token_pairs + token_squares / 2
        )

    def batch_step_ms(
        self, prefix_lens: Sequence[int], extend_lens: Sequence[int]
    ) -> float:
        """Modeled per-stage duration in ms for a batch's (prefix, extend) rows.

        Args:
            prefix_lens: Cached prefix lengths in tokens per sequence row.
            extend_lens: Query/extend lengths in tokens per sequence row.
        """
        tokens = sum(extend_lens)
        if tokens <= 0:
            return 0.0
        padded = next((b for b in self.buckets if b >= tokens), self.buckets[-1])
        pairs = sum(p * t for p, t in zip(prefix_lens, extend_lens, strict=True))
        squares = sum(t * t for t in extend_lens)
        return self.step_ms(padded, pairs, squares)

    def chunk(
        self,
        prefix: int,
        remaining: int,
        step_tokens: int,
        step_pairs: float,
        step_squares: float,
        step_limit: int | None = None,
        step_schedule: int = 0,
    ) -> int:
        """Largest chunk of a request with ``prefix`` computed tokens and
        ``remaining`` tokens to prefill that keeps a step already holding
        ``step_tokens`` tokens (``step_pairs`` chunk*prefix products and
        ``step_squares`` squared chunk lengths) within the target. A chunk
        that does not finish the request leaves the step total on a granule
        multiple and is at least a quarter of a step when the step has the
        room, since a run of tiny steps costs more than the balance it buys;
        with ``floor_counts_step`` the floor applies to the step total
        instead, so in a step that already holds a quarter step the chunk
        takes only what the target leaves;
        ``step_limit`` keeps the step within a smaller bucket, and with a
        schedule capacity the chunk's attention pairs must fit beside the
        ``step_schedule`` pairs already in the step. 0 when nothing
        fits."""
        best = 0
        attn = self.attn_ms_per_token_pair

        def attn_ms(tokens: int) -> float:
            return attn * (tokens * prefix + tokens * tokens / 2)

        floor = self.buckets[-1] // 4
        if self.floor_counts_step:
            floor -= step_tokens
        effective_bucket_limit = (
            round_up_step_limit(self.buckets, step_limit)
            if step_limit is not None
            else None
        )
        for bucket in self.buckets:
            if effective_bucket_limit is not None and bucket > effective_bucket_limit:
                continue
            step_cap = bucket if step_limit is None else min(bucket, step_limit)
            room = step_cap - step_tokens
            if room <= 0:
                continue
            spare = self.target_ms - self.step_ms(bucket, step_pairs, step_squares)
            if spare < 0:
                continue
            fit = min(remaining, room)
            budget = spare + _FIT_TOLERANCE_MS
            if attn_ms(fit) > budget:
                # attn * (x * prefix + x^2 / 2) <= spare; the root can round an
                # exact fit down by a token.
                fit = min(
                    fit, int(-prefix + math.sqrt(prefix * prefix + 2 * spare / attn))
                )
                if attn_ms(fit + 1) <= budget:
                    fit += 1
            if fit < remaining:
                fit = min(max(fit, floor), remaining, room)
            if fit < remaining:
                total = step_tokens + fit
                fit = total - total % self.granularity - step_tokens
            if self.schedule is not None:
                capacity = self.schedule[0] - step_schedule
                while fit > 0 and self.pairs(fit, prefix) > capacity:
                    # Back off a granule, keeping the step total aligned.
                    total = step_tokens + fit - 1
                    fit = total - total % self.granularity - step_tokens
            best = max(best, fit)
        return best

    def describe(self) -> str:
        ladder = ", ".join(f"{b}: {self.linear_ms[b]:.1f}" for b in self.buckets)
        text = (
            f"linear ms per bucket {{{ladder}}}, attention "
            f"{self.attn_ms_per_token_pair:.3e} ms per token pair, "
            f"target {self.target_ms:.1f} ms, granularity "
            f"{self.granularity} tokens"
        )
        if self.schedule is not None:
            pairs, bq, bkv = self.schedule
            text += f", at most {pairs} attention pairs ({bq}x{bkv}) per step"
        if self.floor_counts_step:
            text += ", quarter-step floor counts the step's tokens"
        return text


def pipeline_prefill_is_chunked() -> bool:
    """Whether this server chunks prefill on a TPU pipeline; set by server
    arguments alone, so it is the same on every rank."""
    from sglang.srt.runtime_context import (
        get_device,
        get_disagg,
        get_parallel,
        get_schedule,
    )

    return (
        get_device().device == "tpu"
        and get_parallel().pp_size > 1
        and get_disagg().disaggregation_mode != "decode"
        and get_schedule().chunked_prefill_size is not None
        and get_schedule().chunked_prefill_size > 0
    )


def uses_dynamic_chunks() -> bool:
    """Whether this TPU pipeline uses profiled prefill step budgets."""
    from sglang_tpu.envs import envs

    return pipeline_prefill_is_chunked() and envs.SGLANG_TPU_PP_DYNAMIC_CHUNKS.get()
