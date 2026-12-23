"""Load-aware P/D placement with optional prefill affinity for MiniLB.

Prefill pins routing keys to engines and spills overloaded pins to a sampled
alternative. Requests without a key use sampled load alone. Decode always uses
sampled load, with no affinity. Both pools enforce guardrails and reject requests
when no sampled engine passes.

PREFILL_SAMPLE_SIZE and DECODE_SAMPLE_SIZE bound each random sample. Loads are raw
/v1/loads counts summed over DP ranks. Failed polls retain the last load snapshot,
while engine reachability excludes failing candidates.
"""

import asyncio
import collections
import logging
import os
import random
from typing import (
    Callable,
    Dict,
    FrozenSet,
    List,
    NamedTuple,
    Optional,
    OrderedDict,
    Set,
    Tuple,
)

import aiohttp
import orjson

logger = logging.getLogger(__name__)

POLICY_STICKY = "sticky"
POLICY_NO_AFFINITY = "fallback_no_affinity"
POLICY_OVERLOADED = "fallback_overloaded"

METRIC_TOTAL_REQS = "num_total_reqs"
METRIC_KV_WEIGHTED = "kv_weighted_load"
_TOTAL_REQS_COMPONENTS = ("num_running_reqs", "num_waiting_reqs")
_KV_WEIGHTED_COMPONENTS = (
    "num_running_reqs",
    "num_waiting_reqs",
    "num_unreceived_reqs",
    "num_active_tokens",
    "num_total_tokens",
    "num_unreceived_uncached_tokens",
)
_SYNTHETIC_METRIC_COMPONENTS: Dict[str, Tuple[str, ...]] = {
    METRIC_TOTAL_REQS: _TOTAL_REQS_COMPONENTS,
    METRIC_KV_WEIGHTED: _KV_WEIGHTED_COMPONENTS,
}
_REQUEST_COUNT_METRICS = frozenset(
    (METRIC_TOTAL_REQS, "num_running_reqs", "num_waiting_reqs")
)

DEFAULT_DECODE_REQ_TOKEN_WEIGHT = 16384.0
DEFAULT_DECODE_AWAITING_WEIGHT = 1.0

PREFILL_SAMPLE_SIZE = 8
DECODE_SAMPLE_SIZE = 8
_MAX_CONSECUTIVE_POLL_TIMEOUTS = 3


def _expand_metric_names(metric: str) -> Tuple[str, ...]:
    """Expand a synthetic load metric into its raw /v1/loads wire keys."""
    return _SYNTHETIC_METRIC_COMPONENTS.get(metric, (metric,))


class SpilloverGate(NamedTuple):
    """When a pinned engine counts as overloaded against sampled references.

    The pinned engine spills once its load is at least min_load, strictly above
    multiplier times the least loaded guardrail-passing peer, and exceeds that
    peer by at least min_delta.
    """

    multiplier: float
    min_load: float
    min_delta: float = 0.0


class PoolConfig(NamedTuple):
    """Placement rules for one engine pool."""

    name: str
    # /v1/loads core field that ranks engines, summed over DP ranks.
    load_metric: str
    num_reference_engines: int
    # (metric, threshold) pairs. An engine with metric > threshold is not picked.
    guardrails: Tuple[Tuple[str, float], ...]
    # Pins routing keys to engines when set. None places every request by load.
    spillover_gate: Optional[SpilloverGate]
    # When True, a transient POLICY_OVERLOADED spill serves that single turn on
    # the less-loaded peer without overwriting the session's home pin (needed
    # when Decode DRAM offload pins a session's cold prefix to one Decode).
    keep_pin_on_spill: bool = False


# Prefill pins spill at >=6 waiting requests and >3x the least loaded reference.
# Guardrails reject engines independently of their ranking or session pin.
PREFILL_POOL = PoolConfig(
    name="prefill",
    load_metric="num_waiting_reqs",
    num_reference_engines=PREFILL_SAMPLE_SIZE,
    guardrails=(("num_waiting_uncached_tokens", 2_000_000),),
    spillover_gate=SpilloverGate(multiplier=3.0, min_load=6.0),
)
DECODE_POOL = PoolConfig(
    name="decode",
    load_metric="num_running_reqs",
    num_reference_engines=DECODE_SAMPLE_SIZE,
    guardrails=(("num_waiting_reqs", 24),),
    spillover_gate=None,
)


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def build_pools_from_env() -> Tuple[PoolConfig, PoolConfig]:
    """Build (prefill_pool, decode_pool) honoring optional MiniLB env knobs.

    Leaves upstream ``PREFILL_POOL`` and ``DECODE_POOL`` untouched when no env
    overrides are set.
    """
    prefill = PREFILL_POOL
    decode = DECODE_POOL
    decode_affinity = _env_flag("SGLANG_MINI_LB_DECODE_SESSION_AFFINITY", False)
    env_decode_metric = os.environ.get("SGLANG_MINI_LB_DECODE_LOAD_METRIC")
    env_decode_max_waiting = os.environ.get("SGLANG_MINI_LB_DECODE_MAX_WAITING")
    if decode_affinity:
        multiplier = float(
            os.environ.get("SGLANG_MINI_LB_DECODE_SPILL_MULTIPLIER", "2.5")
        )
        min_load = float(os.environ.get("SGLANG_MINI_LB_DECODE_SPILL_MIN_LOAD", "24.0"))
        min_delta = float(
            os.environ.get("SGLANG_MINI_LB_DECODE_SPILL_MIN_DELTA", "0.0")
        )
        load_metric = env_decode_metric or METRIC_TOTAL_REQS
        max_waiting = float(
            env_decode_max_waiting if env_decode_max_waiting is not None else "128"
        )
        keep_pin_on_spill = _env_flag("SGLANG_MINI_LB_DECODE_KEEP_PIN_ON_SPILL", False)
        decode = decode._replace(
            load_metric=load_metric,
            guardrails=(("num_waiting_reqs", max_waiting),),
            spillover_gate=SpilloverGate(
                multiplier=multiplier, min_load=min_load, min_delta=min_delta
            ),
            keep_pin_on_spill=keep_pin_on_spill,
        )
    else:
        if env_decode_metric:
            decode = decode._replace(load_metric=env_decode_metric)
        if env_decode_max_waiting is not None:
            decode = decode._replace(
                guardrails=(("num_waiting_reqs", float(env_decode_max_waiting)),)
            )
    if _env_flag("SGLANG_MINI_LB_DISABLE_GUARDRAILS", False):
        prefill = prefill._replace(guardrails=())
        decode = decode._replace(guardrails=())
    return prefill, decode


def build_engine_loads_from_env() -> "EngineLoads":
    """Construct ``EngineLoads`` honoring optional KV-weighted scoring knobs."""
    req_token_weight = float(
        os.environ.get(
            "SGLANG_MINI_LB_DECODE_REQ_TOKEN_WEIGHT",
            str(DEFAULT_DECODE_REQ_TOKEN_WEIGHT),
        )
    )
    awaiting_token_weight = float(
        os.environ.get(
            "SGLANG_MINI_LB_DECODE_AWAITING_WEIGHT",
            str(DEFAULT_DECODE_AWAITING_WEIGHT),
        )
    )
    return EngineLoads(
        req_token_weight=req_token_weight,
        awaiting_token_weight=awaiting_token_weight,
    )


def _format_load(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:.2f}"


class EngineSample(NamedTuple):
    """An engine URL and its load at selection time."""

    url: str
    load: float


class PoolDecision(NamedTuple):
    """Which engine of a pool serves a request, and why."""

    pool: str
    engine: str
    # POLICY_STICKY, POLICY_NO_AFFINITY or POLICY_OVERLOADED.
    policy: str
    load_name: str
    load: float
    sampled_references: Tuple[EngineSample, ...]
    # Why the pinned engine was refused: "primary:load" or "guardrail:<metric>".
    rejection: Optional[str]

    def to_log_json(self, *, room: Optional[int], routing_key: Optional[str]) -> str:
        return orjson.dumps(
            {
                "room": room,
                "pool": self.pool,
                "decision": self.engine,
                "policy": self.policy,
                "rejection": self.rejection,
                "key": routing_key,
                "load_name": self.load_name,
                "load": self.load,
                "sampled_references": [
                    [sample.url, sample.load] for sample in self.sampled_references
                ],
            }
        ).decode()


class EngineOverloaded(Exception):
    """No sampled engine of a pool passes its guardrails."""

    def __init__(self, *, engine: str, metric: str, load: float):
        super().__init__(
            f"engine {engine} overloaded on {metric}: load={_format_load(load)}"
        )


class EngineLoads:
    """Latest load counts, poll-fenced pending dispatches, live in-flight LB
    leases, and reachability per engine.

    An engine never polled reads as idle and reachable.
    """

    def __init__(
        self,
        *,
        req_token_weight: float = DEFAULT_DECODE_REQ_TOKEN_WEIGHT,
        awaiting_token_weight: float = DEFAULT_DECODE_AWAITING_WEIGHT,
    ):
        self._metrics: Dict[str, Dict[str, float]] = {}
        # Generation-fenced pending dispatches per engine URL:
        # list of (dispatch_seq, req_count, est_tokens).
        self._pending_entries: Dict[str, List[Tuple[int, float, float]]] = {}
        self._dispatch_seq: int = 0
        # Exact LB-side active request and estimated-token ledger (held from
        # selection until HTTP response / SSE stream completion).
        self._inflight_reqs: Dict[str, float] = {}
        self._inflight_tokens: Dict[str, float] = {}
        self._leases: Dict[int, Tuple[str, float, float]] = {}
        self._next_lease_id: int = 0
        self._unreachable: Set[str] = set()
        self._req_token_weight: float = max(float(req_token_weight), 0.0)
        self._awaiting_token_weight: float = max(float(awaiting_token_weight), 0.0)

    def begin_poll(self, url: str) -> int:
        """Capture the dispatch generation before starting a /v1/loads GET."""
        del url
        return self._dispatch_seq

    def update(
        self,
        url: str,
        metrics: Dict[str, float],
        *,
        poll_seq: Optional[int] = None,
    ) -> None:
        self._metrics[url] = metrics
        if poll_seq is None:
            self._pending_entries.pop(url, None)
        else:
            remaining = [
                entry
                for entry in self._pending_entries.get(url, ())
                if entry[0] > poll_seq
            ]
            if remaining:
                self._pending_entries[url] = remaining
            else:
                self._pending_entries.pop(url, None)
        self._unreachable.discard(url)

    def record_dispatch(
        self, url: str, *, req_count: float = 1.0, est_tokens: float = 0.0
    ) -> None:
        """Track a request dispatched since the last /v1/loads poll started.

        Bridges the polling interval during simultaneous arrival bursts so new
        sessions spread evenly across engines before the next /v1/loads refresh.
        Entries with ``dispatch_seq <= poll_seq`` are retired when that poll
        completes, while newer dispatches that raced with the GET stay intact.
        """
        self._dispatch_seq += 1
        self._pending_entries.setdefault(url, []).append(
            (self._dispatch_seq, float(req_count), float(est_tokens))
        )

    def acquire_inflight(
        self, url: str, *, req_count: float = 1.0, est_tokens: float = 0.0
    ) -> int:
        """Record an active LB-tracked request on ``url`` until completion.

        Unlike ``_pending_entries`` (cleared on poll), an in-flight lease
        persists across the multi-second prefill + KV transfer window so
        faster load polling cannot forget requests still waiting on Prefill.
        """
        lease_id = self._next_lease_id
        self._next_lease_id += 1
        reqs = max(float(req_count), 0.0)
        tokens = max(float(est_tokens), 0.0)
        self._leases[lease_id] = (url, reqs, tokens)
        self._inflight_reqs[url] = self._inflight_reqs.get(url, 0.0) + reqs
        self._inflight_tokens[url] = self._inflight_tokens.get(url, 0.0) + tokens
        return lease_id

    def release_inflight(self, lease_id: Optional[int]) -> None:
        """Release a previously acquired in-flight lease (idempotent)."""
        if lease_id is None:
            return
        entry = self._leases.pop(lease_id, None)
        if entry is None:
            return
        url, reqs, tokens = entry
        rem_reqs = self._inflight_reqs.get(url, 0.0) - reqs
        if rem_reqs > 1e-9:
            self._inflight_reqs[url] = rem_reqs
        else:
            self._inflight_reqs.pop(url, None)
        rem_tokens = self._inflight_tokens.get(url, 0.0) - tokens
        if rem_tokens > 1e-9:
            self._inflight_tokens[url] = rem_tokens
        else:
            self._inflight_tokens.pop(url, None)

    def get_inflight(self, url: str) -> Tuple[float, float]:
        """Return ``(active_reqs, active_est_tokens)`` tracked by live leases."""
        return (
            self._inflight_reqs.get(url, 0.0),
            self._inflight_tokens.get(url, 0.0),
        )

    def _pending_totals(self, url: str) -> Tuple[float, float]:
        entries = self._pending_entries.get(url)
        if not entries:
            return 0.0, 0.0
        reqs = 0.0
        tokens = 0.0
        for _, req_count, est_tokens in entries:
            reqs += req_count
            tokens += est_tokens
        return reqs, tokens

    def mark_unreachable(self, url: str) -> None:
        self._unreachable.add(url)

    def is_reachable(self, url: str) -> bool:
        return url not in self._unreachable

    def get(self, url: str, metric: str) -> float:
        metrics = self._metrics.get(url, {})
        if metric == METRIC_TOTAL_REQS:
            return sum(metrics.get(part, 0.0) for part in _TOTAL_REQS_COMPONENTS)
        if metric == METRIC_KV_WEIGHTED:
            running = metrics.get("num_running_reqs", 0.0)
            waiting = metrics.get("num_waiting_reqs", 0.0)
            unreceived = metrics.get("num_unreceived_reqs", 0.0)
            active_tokens = metrics.get("num_active_tokens", 0.0)
            total_tokens = metrics.get("num_total_tokens", 0.0)
            awaiting_tokens = max(0.0, total_tokens - active_tokens)
            unreceived_tokens = metrics.get("num_unreceived_uncached_tokens", 0.0)
            polled_tokens = (
                active_tokens
                + self._awaiting_token_weight * awaiting_tokens
                + unreceived_tokens
            )
            polled_reqs = running + waiting + unreceived
            return polled_tokens + self._req_token_weight * polled_reqs
        return metrics.get(metric, 0.0)

    def get_effective(self, url: str, metric: str) -> float:
        """Effective load combining live LB leases, /v1/loads, and fenced pending."""
        if metric == METRIC_KV_WEIGHTED:
            if self._leases:
                # When MiniLB holds live leases, score directly from the exact
                # LB-tracked active context tokens (avoiding Decode's near-flat
                # idle radix-cache floor in num_active_tokens and covering the
                # multi-second prefill wait before Decode sees the request).
                ledger_reqs, ledger_tokens = self.get_inflight(url)
                metrics = self._metrics.get(url, {})
                polled_reqs = (
                    metrics.get("num_running_reqs", 0.0)
                    + metrics.get("num_waiting_reqs", 0.0)
                    + metrics.get("num_unreceived_reqs", 0.0)
                )
                effective_reqs = max(ledger_reqs, polled_reqs)
                return ledger_tokens + self._req_token_weight * effective_reqs
            pending_reqs, pending_tokens = self._pending_totals(url)
            return (
                self.get(url, METRIC_KV_WEIGHTED)
                + pending_tokens
                + self._req_token_weight * pending_reqs
            )
        base = self.get(url, metric)
        if metric in _REQUEST_COUNT_METRICS:
            pending_reqs, _ = self._pending_totals(url)
            combined = base + pending_reqs
            if metric == METRIC_TOTAL_REQS and self._leases:
                ledger_reqs, _ = self.get_inflight(url)
                return max(combined, ledger_reqs)
            return combined
        return base


def _sum_over_dp_ranks(payload: dict, metric_names: FrozenSet[str]) -> Dict[str, float]:
    totals = dict.fromkeys(metric_names, 0.0)
    for rank_load in payload["loads"]:
        for name in metric_names:
            totals[name] += rank_load[name]
    return totals


class LoadPoller:
    """Polls every engine's /v1/loads once per interval into an EngineLoads.

    Each engine has at most one poll in flight, so a slow engine delays only its
    own refresh. A connection error marks the engine unreachable until a poll
    succeeds again. Three consecutive timeouts also mark it unreachable.
    Error statuses retain loads.
    """

    def __init__(
        self,
        *,
        loads: EngineLoads,
        metric_names: FrozenSet[str],
        interval_secs: float,
        timeout_secs: float,
    ):
        self._loads = loads
        self._metric_names = metric_names
        self._interval_secs = interval_secs
        self._timeout_secs = timeout_secs
        self._timeout_counts: Dict[str, int] = {}
        self._malformed_engines: Set[str] = set()

    async def run(self, get_engine_urls: Callable[[], List[str]]) -> None:
        polls: Dict[str, asyncio.Task] = {}
        timeout = aiohttp.ClientTimeout(total=self._timeout_secs)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            try:
                while True:
                    for url in get_engine_urls():
                        poll = polls.get(url)
                        if poll is None or poll.done():
                            polls[url] = asyncio.create_task(
                                self._poll(session=session, url=url)
                            )
                    await asyncio.sleep(self._interval_secs)
            finally:
                for poll in polls.values():
                    poll.cancel()
                await asyncio.gather(*polls.values(), return_exceptions=True)

    async def _poll(self, *, session: aiohttp.ClientSession, url: str) -> None:
        poll_seq = self._loads.begin_poll(url)
        try:
            async with session.get(
                f"{url}/v1/loads", params={"include": "core,queues"}
            ) as response:
                if response.status != 200:
                    self._timeout_counts.pop(url, None)
                    return
                payload = await response.json()
        except asyncio.TimeoutError:
            count = self._timeout_counts.get(url, 0) + 1
            self._timeout_counts[url] = count
            if count >= _MAX_CONSECUTIVE_POLL_TIMEOUTS:
                if self._loads.is_reachable(url):
                    logger.warning(
                        "[MiniLB] engine %s is unreachable after %d "
                        "consecutive load poll timeouts",
                        url,
                        count,
                    )
                self._loads.mark_unreachable(url)
            return
        except aiohttp.ClientError as error:
            self._timeout_counts.pop(url, None)
            if self._loads.is_reachable(url):
                logger.warning("[MiniLB] engine %s is unreachable: %r", url, error)
            self._loads.mark_unreachable(url)
            return
        except ValueError as error:
            self._timeout_counts.pop(url, None)
            self._warn_malformed(url, error)
            return

        self._timeout_counts.pop(url, None)
        try:
            metrics = _sum_over_dp_ranks(payload, self._metric_names)
        except (KeyError, TypeError) as error:
            self._warn_malformed(url, error)
            return
        if not self._loads.is_reachable(url):
            logger.info("[MiniLB] engine %s is reachable again", url)
        self._malformed_engines.discard(url)
        self._loads.update(url, metrics, poll_seq=poll_seq)

    def _warn_malformed(self, url: str, error: Exception) -> None:
        if url not in self._malformed_engines:
            logger.warning("[MiniLB] malformed /v1/loads from %s: %r", url, error)
            self._malformed_engines.add(url)


class SessionTable:
    """Routing key to pinned engine URL, least recently used key evicted first."""

    def __init__(self, *, max_keys: int):
        self._max_keys = max_keys
        self._pins: OrderedDict[str, str] = collections.OrderedDict()

    def lookup(self, key: str) -> Optional[str]:
        engine = self._pins.get(key)
        if engine is not None:
            self._pins.move_to_end(key)
        return engine

    def pin(self, key: str, engine: str) -> None:
        self._pins[key] = engine
        self._pins.move_to_end(key)
        if len(self._pins) > self._max_keys:
            self._pins.popitem(last=False)


class SessionAffinityPolicy:
    """Select engines by sampled load, retaining eligible prefill session pins.

    MiniLB polls metric_names and reachability into the shared loads. A routing
    key is pinned only after both pools accept the request.
    """

    def __init__(
        self,
        *,
        prefill_pool: PoolConfig = PREFILL_POOL,
        decode_pool: PoolConfig = DECODE_POOL,
        # Bound memory when every request supplies a new routing key.
        max_session_keys: int = 1_000_000,
        rng: Optional[random.Random] = None,
        loads: Optional[EngineLoads] = None,
    ):
        for pool in (prefill_pool, decode_pool):
            if pool.num_reference_engines < 1:
                raise ValueError(
                    f"{pool.name} sample size must be at least 1, "
                    f"got {pool.num_reference_engines}"
                )
        self.loads = loads if loads is not None else EngineLoads()
        self._prefill_pool = prefill_pool
        self._decode_pool = decode_pool
        self._sessions = SessionTable(max_keys=max_session_keys)
        self._decode_sessions = SessionTable(max_keys=max_session_keys)
        metric_names = set()
        for pool in (prefill_pool, decode_pool):
            metric_names.update(_expand_metric_names(pool.load_metric))
            for metric, _ in pool.guardrails:
                metric_names.update(_expand_metric_names(metric))
        self.metric_names = frozenset(metric_names)
        self._rng = rng if rng is not None else random.Random()
        # Pools currently routing to all engines because none is eligible.
        self._pools_failing_open: Set[str] = set()

    def select(
        self,
        *,
        prefill_urls: List[str],
        decode_urls: List[str],
        routing_key: Optional[str],
    ) -> Tuple[PoolDecision, PoolDecision]:
        """Picks the prefill and decode engines of one request.

        Raises EngineOverloaded when either pool has no engine to take it. The
        routing key is pinned only when both pools accept the request.
        """
        prefill = self._select_pool(
            pool=self._prefill_pool,
            sessions=self._sessions,
            urls=prefill_urls,
            routing_key=routing_key,
        )
        decode = self._select_pool(
            pool=self._decode_pool,
            sessions=self._decode_sessions,
            urls=decode_urls,
            routing_key=routing_key,
        )
        if routing_key is not None:
            if self._prefill_pool.spillover_gate is not None and not (
                self._prefill_pool.keep_pin_on_spill
                and prefill.policy == POLICY_OVERLOADED
            ):
                self._sessions.pin(routing_key, prefill.engine)
            if self._decode_pool.spillover_gate is not None and not (
                self._decode_pool.keep_pin_on_spill
                and decode.policy == POLICY_OVERLOADED
            ):
                self._decode_sessions.pin(routing_key, decode.engine)
        self.loads.record_dispatch(prefill.engine)
        self.loads.record_dispatch(decode.engine)
        return prefill, decode

    def _select_pool(
        self,
        *,
        pool: PoolConfig,
        sessions: SessionTable,
        urls: List[str],
        routing_key: Optional[str],
    ) -> PoolDecision:
        candidates = self._eligible(
            pool=pool,
            urls=urls,
            is_excluded=lambda url: not self.loads.is_reachable(url),
        )
        pinned = None
        # A spillover gate enables this pool's session affinity.
        if routing_key is not None and pool.spillover_gate is not None:
            pinned = sessions.lookup(routing_key)
        if pinned is None or pinned not in candidates:
            return self._select_by_load(pool=pool, candidates=candidates)

        references = self._sample(pool=pool, candidates=candidates)
        rejection = self._gate_rejection(
            pool=pool, pinned=pinned, references=references
        )
        if rejection is None:
            return self._decision(
                pool=pool, engine=pinned, policy=POLICY_STICKY, references=references
            )

        spill_targets = tuple(
            reference for reference in references if reference.url != pinned
        )
        spill = self._least_loaded_passing(pool=pool, samples=spill_targets)
        if spill is None:
            raise self._overloaded(pool=pool, samples=spill_targets or references)
        return self._decision(
            pool=pool,
            engine=spill.url,
            policy=POLICY_OVERLOADED,
            references=references,
            rejection=rejection,
        )

    def _select_by_load(
        self, *, pool: PoolConfig, candidates: List[str]
    ) -> PoolDecision:
        samples = self._sample(pool=pool, candidates=candidates)
        choice = self._least_loaded_passing(pool=pool, samples=samples)
        if choice is None:
            raise self._overloaded(pool=pool, samples=samples)
        return self._decision(
            pool=pool, engine=choice.url, policy=POLICY_NO_AFFINITY, references=samples
        )

    def _eligible(
        self,
        *,
        pool: PoolConfig,
        urls: List[str],
        is_excluded: Callable[[str], bool],
    ) -> List[str]:
        """Filter exclusions, falling back to supplied URLs if none remain."""
        eligible = [url for url in urls if not is_excluded(url)]
        if eligible:
            self._pools_failing_open.discard(pool.name)
            return eligible
        if pool.name not in self._pools_failing_open:
            self._pools_failing_open.add(pool.name)
            logger.warning(
                "[MiniLB] pool %s fail-open: all engines excluded, routing anyway",
                pool.name,
            )
        return list(urls)

    def _sample(
        self, *, pool: PoolConfig, candidates: List[str]
    ) -> Tuple[EngineSample, ...]:
        count = min(pool.num_reference_engines, len(candidates))
        return tuple(
            EngineSample(url, self.loads.get_effective(url, pool.load_metric))
            for url in self._rng.sample(candidates, count)
        )

    def _guardrail_violation(
        self, *, pool: PoolConfig, url: str
    ) -> Optional[Tuple[str, float]]:
        for metric, threshold in pool.guardrails:
            value = self.loads.get(url, metric)
            if value > threshold:
                return metric, value
        return None

    def _gate_rejection(
        self,
        *,
        pool: PoolConfig,
        pinned: str,
        references: Tuple[EngineSample, ...],
    ) -> Optional[str]:
        violation = self._guardrail_violation(pool=pool, url=pinned)
        if violation is not None:
            return f"guardrail:{violation[0]}"
        gate = pool.spillover_gate
        pinned_load = self.loads.get_effective(pinned, pool.load_metric)
        # Only spill against a peer that itself passes the pool's guardrails;
        # comparing against a guardrail-blocked peer would otherwise force a
        # needless spill rejection / 429 while the pinned engine is healthy.
        passing_peers = [
            reference.load
            for reference in references
            if reference.url != pinned
            and self._guardrail_violation(pool=pool, url=reference.url) is None
        ]
        if not passing_peers:
            return None
        least_reference_load = min(passing_peers)
        if (
            pinned_load >= gate.min_load
            and pinned_load > gate.multiplier * least_reference_load
            and (pinned_load - least_reference_load) >= gate.min_delta
        ):
            return "primary:load"
        return None

    def _least_loaded_passing(
        self, *, pool: PoolConfig, samples: Tuple[EngineSample, ...]
    ) -> Optional[EngineSample]:
        passing = [
            sample
            for sample in samples
            if self._guardrail_violation(pool=pool, url=sample.url) is None
        ]
        return min(passing, key=lambda sample: sample.load, default=None)

    def _overloaded(
        self, *, pool: PoolConfig, samples: Tuple[EngineSample, ...]
    ) -> EngineOverloaded:
        """Names the least loaded sample, which every caller found over a limit."""
        least_loaded = min(samples, key=lambda sample: sample.load)
        violation = self._guardrail_violation(pool=pool, url=least_loaded.url)
        metric, value = violation
        return EngineOverloaded(engine=least_loaded.url, metric=metric, load=value)

    def _decision(
        self,
        *,
        pool: PoolConfig,
        engine: str,
        policy: str,
        references: Tuple[EngineSample, ...],
        rejection: Optional[str] = None,
    ) -> PoolDecision:
        return PoolDecision(
            pool=pool.name,
            engine=engine,
            policy=policy,
            load_name=pool.load_metric,
            load=self.loads.get_effective(engine, pool.load_metric),
            sampled_references=references,
            rejection=rejection,
        )
