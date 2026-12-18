"""SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT policy wiring (CPU, no TPU):

- warmup submits the head AND the tail at once, each against the metadata of the
  call that submitted it (a tail traced in a later callback would see the
  last bucket's metadata), and executes them in order;
- a launch runs the head, then the tail;
- the head and tail graphs see the carry buffers of the policy's KV pool wrapper,
  which appends them to the donated state and takes them back on handback;
- the draft (no Engram hasher) and the env off compile one graph.
- with SPLIT_GUARD, async warmup builds the guard (null rows, deadline worker,
  topology check), so the first serving step builds none of it.
"""

import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.compilation import decoder_compile_policy as base
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import compile_policy as cp

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


class _Layer:
    def __init__(self, engram):
        self.engram = engram


def _core():
    layers = [
        _Layer(None),
        _Layer(object()),
        _Layer(None),
        _Layer(None),
        _Layer(object()),
    ]
    return SimpleNamespace(
        layers=layers,
        hc_mult=4,
        hidden_size=8,
        dspark_layers_to_capture=[0, 3],
        embed_tokens=SimpleNamespace(weight=torch.zeros(1, dtype=torch.bfloat16)),
        layer_split=None,
        # What layer_split.check reads (fn_head / fn_tail check before tracing).
        hc_pre_from_prev_sublayer=True,
        pp_group=SimpleNamespace(world_size=1),
        start_layer=0,
        end_layer=len(layers),
        late_layer_start=None,
    )


def _policy(core, *, hasher=True):
    policy = object.__new__(cp.DeepseekV4DecoderTpuCompilePolicy)
    policy.name = "target/model.forward"
    policy.model_runner = SimpleNamespace(model=SimpleNamespace(model=core))
    policy._engram_hasher = object() if hasher else None
    policy.max_padded_tokens = lambda: 16
    policy._largest_forward_tokens = lambda: 16
    return policy


class _Metadata:
    current = None


def _recording_compile(events, kv_pools):
    """A stand-in for DecoderTpuCompilePolicy._direct_compile: records which graph
    was traced against which metadata and when it ran."""

    def _direct_compile(self, fn, *, name=None):
        kv_pools.append(self.get_direct_compile_kv_pool())

        def call(*args, **kwargs):
            events.append(("run", name, _Metadata.current))
            return name

        def warmup_async(*args, **kwargs):
            events.append(("submit", name, _Metadata.current))
            return cp.PendingCall(lambda: events.append(("exec", name, None)) or name)

        return call, warmup_async

    return _direct_compile


def test_warmup_submits_head_and_tail_against_their_own_metadata():
    core = _core()
    policy = _policy(core)
    events, pools = [], []
    with (
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT.override(True),
        mock.patch.object(
            base.DecoderTpuCompilePolicy,
            "_direct_compile",
            _recording_compile(events, pools),
        ),
        mock.patch.object(
            base.DecoderTpuCompilePolicy,
            "get_direct_compile_kv_pool",
            lambda self: SimpleNamespace(
                get_state=lambda: [], set_state=lambda s: None
            ),
        ),
        mock.patch.object(cp, "get_parallel", lambda: SimpleNamespace(attn_dp_size=1)),
    ):
        cut = cp._split_cut_layer(policy)
        assert cut == 4  # the last Engram layer
        call, warmup_async = policy._direct_compile_split(lambda *a, **k: None, cut)
        pendings = []
        for bucket in ("verify-T6", "extend-T2048"):
            _Metadata.current = bucket
            pendings.append(warmup_async(bucket))
        # Both graphs of every bucket were submitted at submission time, each with
        # the metadata current when its call was made: no deferred tail.
        submits = [e for e in events if e[0] == "submit"]
        assert submits == [
            ("submit", "target/model.forward/head", "verify-T6"),
            ("submit", "target/model.forward/tail", "verify-T6"),
            ("submit", "target/model.forward/head", "extend-T2048"),
            ("submit", "target/model.forward/tail", "extend-T2048"),
        ]
        assert not [e for e in events if e[0] == "exec"]
        _Metadata.current = None
        for p in pendings:
            assert p.wait() == "target/model.forward/tail"
        execs = [e[1] for e in events if e[0] == "exec"]
        assert execs == ["target/model.forward/head", "target/model.forward/tail"] * 2
        events.clear()
        assert call("x") == "target/model.forward/tail"
        assert [e[1] for e in events] == [
            "target/model.forward/head",
            "target/model.forward/tail",
        ]
    # Both graphs were compiled with the pool wrapper carrying the split buffers.
    assert len(pools) == 2 and all(isinstance(p, cp._SplitCarryKVPool) for p in pools)


def test_carry_pool_wrapper_appends_and_hands_back_buffers():
    carry = cp._SplitCarry(
        rows=16, hc=4, hidden=8, dtype=torch.bfloat16, n_aux=2, ids_len=32, device="cpu"
    )
    kv_state = [torch.zeros(3), torch.zeros(5)]
    kv = SimpleNamespace(
        get_state=lambda: list(kv_state),
        set_state=lambda s: kv_state.__setitem__(slice(None), s),
    )
    pool = cp._SplitCarryKVPool(kv_pool=kv, carry=carry)
    state = pool.get_state()
    assert len(state) == 2 + 2 + 2 + 1
    assert (
        state[2].shape == (16, 4, 8)
        and state[3].shape == (16, 4)
        and state[3].dtype == torch.float32
    )
    new = [t.clone() + 1 for t in state]
    pool.set_state(new)
    assert kv_state[0] is new[0] and kv_state[1] is new[1]
    assert carry.residual is new[2] and carry.pre is new[3]
    assert carry.aux[0] is new[4] and carry.aux[1] is new[5] and carry.ids is new[6]
    d = carry.as_dict()
    assert set(d) == {"residual", "pre", "aux", "input_ids_global"}
    assert carry.nbytes() == sum(t.numel() * t.element_size() for t in new[2:])


@pytest.mark.parametrize("env,hasher", [(False, True), (True, False)])
def test_one_graph_without_the_split(env, hasher):
    policy = _policy(_core(), hasher=hasher)
    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT.override(env):
        assert cp._split_cut_layer(policy) is None


def _buffers(n_aux=2, ids_len=32):
    carry = cp._SplitCarry(
        rows=16,
        hc=4,
        hidden=8,
        dtype=torch.bfloat16,
        n_aux=n_aux,
        ids_len=ids_len,
        device="cpu",
    )
    return carry, carry.as_dict()


def _head_carry(t=5, aux=2, ids=None):
    return {
        "residual": torch.randn(t, 4, 8).to(torch.bfloat16),
        "pre": torch.randn(t, 4),
        "input_ids_global": ids,
        "aux": [torch.randn(t, 8).to(torch.bfloat16) for _ in range(aux)],
    }


def test_store_without_captures_into_capture_buffers():
    # A forward without DSpark capture (capture_dspark False) on a model whose
    # buffers have capture slots: no captures to write, no crash.
    from sglang_tpu.models.deepseek_v41.layer_split import LayerSplit

    _, b = _buffers()
    split = LayerSplit("head", 4, buffers=b)
    head = _head_carry(aux=0)
    split.store(head)
    assert torch.equal(b["residual"][:5], head["residual"])
    assert torch.equal(b["pre"][:5], head["pre"])


def test_store_ids_int64_round_trip_and_checks():
    from sglang_tpu.models.deepseek_v41.layer_split import LayerSplit

    _, b = _buffers()
    split = LayerSplit("head", 4, buffers=b)
    ids = torch.arange(20, dtype=torch.int64) * 1000
    split.store(_head_carry(ids=ids))
    assert b["input_ids_global"].dtype == torch.int32
    assert torch.equal(b["input_ids_global"][:20].to(torch.int64), ids)
    with pytest.raises(ValueError, match="input_ids_global"):
        split.store(_head_carry(ids=ids[:, None]))  # 2-D: the unsqueezed gather
    with pytest.raises(ValueError, match="input_ids_global"):
        split.store(_head_carry(ids=torch.arange(40)))  # longer than the buffer
    _, no_ids = _buffers(ids_len=0)
    with pytest.raises(ValueError, match="input_ids_global"):
        LayerSplit("head", 4, buffers=no_ids).store(_head_carry(ids=ids))


def test_store_rejects_capture_mismatch():
    from sglang_tpu.models.deepseek_v41.layer_split import LayerSplit

    _, b = _buffers()
    split = LayerSplit("head", 4, buffers=b)
    bad = _head_carry()
    bad["aux"][1] = bad["aux"][1].float()
    with pytest.raises(ValueError, match="aux"):
        split.store(bad)
    with pytest.raises(ValueError):
        split.store(_head_carry(aux=1))  # one capture for two slots


def test_carry_pool_wrapper_keeps_kv_swap_and_is_shared():
    carry, _ = _buffers()
    hook = mock.Mock()
    kv = SimpleNamespace(
        get_state=lambda: [],
        set_state=lambda s: None,
        supports_kv_swap=True,
        after_first_kv_swap=hook,
    )
    from sglang_tpu.compilation.kv_handback import KVHandback

    pool = cp._SplitCarryKVPool(kv_pool=kv, carry=carry)
    assert KVHandback.supported(pool)
    pool.after_first_kv_swap()
    hook.assert_called_once()
    assert not cp._SplitCarryKVPool(
        kv_pool=SimpleNamespace(get_state=list, set_state=lambda s: None), carry=carry
    ).supports_kv_swap

    policy = _policy(_core())
    policy._split_carry_factory = lambda: carry
    with mock.patch.object(
        base.DecoderTpuCompilePolicy, "get_direct_compile_kv_pool", lambda self: kv
    ):
        first = policy.get_direct_compile_kv_pool()
        assert policy.get_direct_compile_kv_pool() is first


# Phase 2: the cut layer's table on the host, its rows staged during the head.


class _Ticket:
    def __init__(self, log, fail_rows=False, fail_record=False):
        self.log, self.fail_rows, self.fail_record = log, fail_rows, fail_record

    def rows(self):
        self.log.append(("rows",))
        if self.fail_rows:
            raise RuntimeError("gather failed")
        return "ROWS"

    def record_consumer(self, consumer):
        self.log.append(("consumer", consumer))
        if self.fail_record:
            raise RuntimeError("record_consumer failed")

    def abort(self):
        self.log.append(("abort",))

    def consumer_failed(self):
        self.log.append(("consumer_failed",))


class _Staging:
    def __init__(self, log, fail_rows=False, fail_event=False, fail_record=False):
        self.log, self.fail_rows = log, fail_rows
        self.fail_event, self.fail_record = fail_event, fail_record

    def begin(self, ids, *, padded_tokens):
        self.log.append(("begin", ids, padded_tokens))
        return _Ticket(self.log, self.fail_rows, self.fail_record)

    def make_consumer_event(self):
        log = self.log
        # fail_event: the consumer event behind the tail (the call's second event;
        # the first is behind the head).
        self.events = getattr(self, "events", 0) + 1
        if self.fail_event and self.events == 2:
            raise RuntimeError("event failed")

        class _Event(str):
            def synchronize(self):
                log.append(("sync",))

        return _Event("EVENT")

    stats = SimpleNamespace(summary=lambda: "stats")


def _phase2(
    log, *, fail_rows=False, fail_head=False, fail_event=False, fail_record=False
):
    core = _core()
    policy = _policy(core)
    metadata = SimpleNamespace(engram=("LOCAL", ("H0", "H1")))
    ctx = SimpleNamespace(attn_backend=SimpleNamespace(forward_metadata=metadata))
    metadata.ctx = ctx

    def _direct_compile(self, fn, *, name=None):
        phase = name.rsplit("/", 1)[1]

        def call(*args, **kwargs):
            if phase == "head" and fail_head:
                raise RuntimeError("head failed")
            log.append((phase, metadata.engram[1]))
            return f"OUT-{phase}"

        def warmup_async(*args, **kwargs):
            log.append(("submit-" + phase, metadata.engram[1]))
            return cp.PendingCall(
                lambda: log.append(("exec-" + phase, metadata.engram[1])) or phase
            )

        return call, warmup_async

    patches = (
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT.override(True),
        mock.patch.object(
            base.DecoderTpuCompilePolicy, "_direct_compile", _direct_compile
        ),
        mock.patch.object(
            base.DecoderTpuCompilePolicy,
            "get_direct_compile_kv_pool",
            lambda self: SimpleNamespace(get_state=list, set_state=lambda s: None),
        ),
        mock.patch.object(cp, "get_parallel", lambda: SimpleNamespace(attn_dp_size=1)),
        mock.patch.object(cp, "get_forward_context", lambda: ctx),
        mock.patch.object(
            cp.DeepseekV4DecoderTpuCompilePolicy,
            "_split_staging",
            lambda self, core, cut: (
                _Staging(log, fail_rows, fail_event, fail_record),
                1,
            ),
        ),
    )
    return policy, metadata, patches


def _run_with(patches, body):
    import contextlib

    with contextlib.ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        return body()


def test_phase2_call_stages_during_head_and_feeds_tail_rows():
    log = []
    policy, metadata, patches = _phase2(log)
    ids = torch.zeros(6)

    def body():
        call, _ = policy._direct_compile_split(lambda *a, **k: None, 4)
        return call(ids, None, None)

    assert _run_with(patches, body) == "OUT-tail"
    assert log == [
        ("begin", "H1", 6),  # the cut layer's hash ids, before the head
        ("head", ("H0", "H1")),
        ("rows",),
        ("tail", ("H0", "ROWS")),  # the tail reads the staged rows
        ("consumer", "EVENT"),
    ]
    assert metadata.engram == ("LOCAL", ("H0", "H1"))  # restored


@pytest.mark.parametrize("where", ["head", "rows"])
def test_phase2_failure_aborts_ticket_and_skips_tail(where):
    log = []
    policy, metadata, patches = _phase2(
        log, fail_rows=where == "rows", fail_head=where == "head"
    )

    def body():
        call, _ = policy._direct_compile_split(lambda *a, **k: None, 4)
        return call(torch.zeros(6), None, None)

    with pytest.raises(RuntimeError):
        _run_with(patches, body)
    assert log[-1] == ("abort",)
    assert not [e for e in log if e[0] == "tail"]


def test_phase2_warmup_follows_the_serving_sequence_and_repins_at_wait():
    log = []
    policy, metadata, patches = _phase2(log)

    def body():
        _, warmup_async = policy._direct_compile_split(lambda *a, **k: None, 4)
        pending = warmup_async(torch.zeros(8), None, None)
        # A later batch's submission installs a new metadata object; the
        # deferred launch still reads the object its submission retained.
        later = SimpleNamespace(engram=("OTHER", ("X0", "X1")))
        metadata.ctx.attn_backend.forward_metadata = later
        return pending.wait(), later

    out, later = _run_with(patches, body)
    assert out == "tail"
    assert log == [
        ("begin", "H1", 8),  # the ids copy before the head, as when serving
        ("submit-head", ("H0", "H1")),
        ("rows",),
        ("submit-tail", ("H0", "ROWS")),
        ("consumer", "EVENT"),
        ("exec-head", ("H0", "H1")),
        ("exec-tail", ("H0", "ROWS")),  # re-pinned on the retained object
        ("sync",),  # drained before serving can reuse the slot
    ]
    assert metadata.engram == ("LOCAL", ("H0", "H1"))
    assert later.engram == ("OTHER", ("X0", "X1"))  # untouched


class _GuardedStaging(_Staging):
    """_Staging with what SPLIT_GUARD reads: buckets, null rows (counted: each
    allocates and uploads) and the deadline worker (counted: each starts a
    thread on first use)."""

    buckets = (8, 16)

    def __init__(self, log):
        super().__init__(log)
        self.null_rows_calls = []
        self.deadline_worker_starts = 0

    def begin(self, ids, *, padded_tokens):
        ticket = super().begin(ids, padded_tokens=padded_tokens)
        real_rows = ticket.rows
        ticket.rows = lambda deadline_s=None: real_rows()
        return ticket

    def null_rows(self, padded_tokens):
        self.null_rows_calls.append(padded_tokens)
        return ("NULL", padded_tokens)

    def start_deadline_worker(self):
        self.deadline_worker_starts += 1


def test_async_warmup_initialises_the_guard_before_serving(monkeypatch):
    """Async warmup (the default precompile) builds the guard, every bucket's
    null rows and the deadline worker, and validates the topology, so the
    first serving step allocates nothing and builds no guard."""
    from sglang_tpu.models.deepseek_v41 import engram_split_guard as g

    monkeypatch.setattr(g, "_ACTIVE", [None])
    built = []

    class _CountingGuard(g.SplitStepGuard):
        def __init__(self, **kwargs):
            built.append(kwargs)
            super().__init__(**kwargs)

    monkeypatch.setattr(g, "SplitStepGuard", _CountingGuard)
    log = []
    staging = _GuardedStaging(log)
    policy, metadata, base_patches = _phase2(log)
    topology = []

    class _Parallel:
        attn_dp_size = 1
        pp_size = 1

        @property
        def attn_tp_size(self):
            topology.append("attn_tp_size")
            return 1

    # Env through monkeypatch (an override is single-use; two runs below).
    monkeypatch.setenv("SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT", "1")
    monkeypatch.setenv("SGLANG_TPU_DSV41_ENGRAM_SPLIT_GUARD", "1")
    monkeypatch.setenv("SGLANG_TPU_DSV41_ENGRAM_SPLIT_GUARD_DEADLINE_S", "5.0")
    patches = (
        *base_patches[1:3],
        mock.patch.object(cp, "get_parallel", _Parallel),
        base_patches[4],
        mock.patch.object(
            cp.DeepseekV4DecoderTpuCompilePolicy,
            "_split_staging",
            lambda self, core, cut: (staging, 1),
        ),
    )

    compiled = []

    def warmup():
        compiled.extend(policy._direct_compile_split(lambda *a, **k: None, 4))
        return compiled[1](torch.zeros(8), None, None).wait()

    assert _run_with(patches, warmup) == "tail"
    assert sorted(staging.null_rows_calls) == [8, 16]  # every bucket, at warmup
    assert staging.deadline_worker_starts == 1
    assert len(built) == 1 and g.active() is policy._split_guard_cache
    assert topology  # attention TP checked at warmup, not at the first request
    built_at_warmup = list(built)
    del log[:]

    def first_step():
        return compiled[0](torch.zeros(8), None, None)

    assert _run_with(patches, first_step) == "OUT-tail"
    assert sorted(staging.null_rows_calls) == [8, 16]  # none allocated here
    assert staging.deadline_worker_starts == 1
    assert built == built_at_warmup  # the warmup's guard, not a new one
    assert ("tail", ("H0", "ROWS")) in log  # the staged rows, not null rows


def test_split_stages_only_the_last_layer_on_the_host():
    from sglang_tpu.models.deepseek_v41 import engram_host

    embeddings = [(0, object()), (1, object())]
    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT.override(True):
        assert engram_host._split_stages(frozenset({1}), embeddings)
        assert not engram_host._split_stages(frozenset({0}), embeddings)
        assert not engram_host._split_stages(frozenset({0, 1}), embeddings)
        # RELEASE_HOST_TABLES keeps the cut layer's table (engram_hbm.release_host_tables).
        with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_RELEASE_HOST_TABLES.override(True):
            assert engram_host._split_stages(frozenset({1}), embeddings)
    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT.override(False):
        assert not engram_host._split_stages(frozenset({1}), embeddings)


@pytest.mark.parametrize(
    "hbm_op,history,staged",
    [(None, True, True), (object(), True, False), (None, False, False)],
)
def test_split_staging_only_for_a_host_cut_layer_with_device_history(
    hbm_op, history, staged
):
    core = _core()
    core.layers[4].engram = SimpleNamespace(embed=SimpleNamespace(tpu_hbm_op=hbm_op))
    policy = _policy(core)
    built = []

    class _FakeStaging:
        def __init__(self, embed, **kwargs):
            built.append(kwargs)
            self.buckets, self.threads = (8,), kwargs["threads"]
            self.early = kwargs["early"]

        def prefault(self):
            return 0.0

    embed = core.layers[4].engram.embed
    embed.tpu_hash_index = 1
    policy._engram_hasher = SimpleNamespace(offsets=torch.zeros(2, 24))
    policy._split_token_buckets = lambda: [8]
    with (
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.override(history),
        mock.patch.object(cp.engram_host, "shared_host_embeddings", lambda m: []),
        mock.patch(
            "sglang_tpu.models.deepseek_v41.engram_split_staging.SplitStaging",
            _FakeStaging,
        ),
    ):
        got = policy._split_staging(core, 4)
    assert (got is not None) == staged
    if staged:
        assert got[1] == 1 and built[0]["heads"] == 24 and built[0]["buckets"] == [8]


def test_check_mode_allows_first_with_device_history_only_for_the_split():
    from sglang_tpu.models.deepseek_v41 import engram_hbm

    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT.override(True):
        engram_hbm.check_mode(mode="first", device_hash=True, device_history=True)
        with pytest.raises(ValueError):
            engram_hbm.check_mode(mode="off", device_hash=True, device_history=True)
    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT.override(False):
        with pytest.raises(ValueError):
            engram_hbm.check_mode(mode="first", device_hash=True, device_history=True)


def test_install_order_buckets_set_after_direct_compile():
    """The real boot order: install() compiles (here _direct_compile_split and
    each graph's get_direct_compile_kv_pool) before forward_bucketers sets the
    token buckets that size the carry (sizing it at install fails in
    max_padded_tokens). Nothing may size the carry until first use."""
    core = _core()
    policy = _policy(core)
    buckets_set = {"v": False}

    def largest():
        assert buckets_set["v"], "carry sized before the buckets were set"
        return 16

    policy._largest_forward_tokens = largest
    events, pools = [], []
    kv = SimpleNamespace(get_state=lambda: [], set_state=lambda s: None)
    with (
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT.override(True),
        mock.patch.object(
            base.DecoderTpuCompilePolicy,
            "_direct_compile",
            _recording_compile(events, pools),
        ),
        mock.patch.object(
            base.DecoderTpuCompilePolicy, "get_direct_compile_kv_pool", lambda self: kv
        ),
        mock.patch.object(cp, "get_parallel", lambda: SimpleNamespace(attn_dp_size=1)),
    ):
        call, warmup_async = policy._direct_compile_split(lambda *a, **k: None, 4)
        assert getattr(policy, "_split_carry", None) is None
        buckets_set["v"] = True  # forward_bucketers runs after _direct_compile
        state = pools[0].get_state()  # first trace/launch reads the pool state
        assert len(state) == 2 + 2  # residual, pre, two head captures
        assert pools[0] is pools[1]
        assert policy._split_carry.residual.shape == (16, 4, 8)
        assert warmup_async("x").wait() == "target/model.forward/tail"


def test_split_timing_counts_late_rows_per_bucket():
    timing = cp._SplitTiming()
    done = SimpleNamespace(query=lambda: True)
    pending = SimpleNamespace(query=lambda: False)
    timing.observe(8, done, cp.time.monotonic_ns() - 5_000)  # late, waited >= 5 us
    timing.observe(8, pending, cp.time.monotonic_ns())
    timing.observe(8, None, cp.time.monotonic_ns())
    timing.observe(16, object(), cp.time.monotonic_ns())  # no query(): unknown
    steps, late, unknown, late_ns, max_ns = timing.buckets[8]
    assert (steps, late, unknown) == (3, 1, 1) and late_ns >= 5_000 and max_ns >= 5_000
    assert timing.buckets[16][:3] == [1, 0, 1]
    assert "T8:steps=3,late=1,unknown=1" in timing.summary()


@pytest.mark.parametrize("early", [False, True])
def test_split_staging_early_env_reaches_the_staging(early):
    core = _core()
    core.layers[4].engram = SimpleNamespace(embed=SimpleNamespace(tpu_hbm_op=None))
    policy = _policy(core)
    built = []

    class _FakeStaging:
        def __init__(self, embed, **kwargs):
            built.append(kwargs)
            self.buckets, self.threads, self.early = (
                (8,),
                kwargs["threads"],
                kwargs["early"],
            )

        def prefault(self):
            return 0.0

    core.layers[4].engram.embed.tpu_hash_index = 1
    policy._engram_hasher = SimpleNamespace(offsets=torch.zeros(2, 24))
    policy._split_token_buckets = lambda: [8]
    with (
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.override(True),
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_STAGING_EARLY.override(early),
        mock.patch.object(cp.engram_host, "shared_host_embeddings", lambda m: []),
        mock.patch(
            "sglang_tpu.models.deepseek_v41.engram_split_staging.SplitStaging",
            _FakeStaging,
        ),
    ):
        policy._split_staging(core, 4)
    assert built[0]["early"] is early


def _tracing_compile(traced):
    """A stand-in for DecoderTpuCompilePolicy._direct_compile that, like the real
    one, runs ``fn`` once when it traces and never on a served call."""

    def _direct_compile(self, fn, *, name=None):
        traced.append((name, fn(torch.zeros(4, dtype=torch.int64), None, None)))

        def call(*args, **kwargs):
            return name

        def warmup_async(*args, **kwargs):
            return cp.PendingCall(lambda: name)

        return call, warmup_async

    return _direct_compile


@pytest.mark.parametrize("outcome", ["done", "no_cut", "error"])
def test_head_ends_at_the_cut_only_while_tracing(outcome):
    """SplitHeadDone ends the head's forward inside fn_head, which runs only when
    the program is traced: served calls run the compiled program. Whatever the
    forward does, model.layer_split is cleared afterwards."""
    from sglang_tpu.models.deepseek_v41.layer_split import SplitHeadDone

    core = _core()
    policy = _policy(core)
    seen, traced = [], []

    def forward(input_ids, positions, forward_batch, *args, **kwargs):
        split = core.layer_split
        seen.append(split.phase)
        if split.phase == "tail":
            return "tail-out"
        if outcome == "done":
            raise SplitHeadDone("head-out")
        if outcome == "error":
            raise ValueError("bad carry")
        return "logits"  # a head that never reached the cut

    with (
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT.override(True),
        mock.patch.object(
            base.DecoderTpuCompilePolicy, "_direct_compile", _tracing_compile(traced)
        ),
        mock.patch.object(
            base.DecoderTpuCompilePolicy,
            "get_direct_compile_kv_pool",
            lambda self: SimpleNamespace(
                get_state=lambda: [], set_state=lambda s: None
            ),
        ),
        mock.patch.object(cp, "get_parallel", lambda: SimpleNamespace(attn_dp_size=1)),
        mock.patch.object(
            cp.DeepseekV4DecoderTpuCompilePolicy,
            "_split_carry_buffers",
            lambda self, core, cut: SimpleNamespace(as_dict=lambda: {}),
        ),
    ):
        if outcome == "done":
            call, _ = policy._direct_compile_split(forward, 4)
            assert traced == [
                ("target/model.forward/head", "head-out"),
                ("target/model.forward/tail", "tail-out"),
            ]
            with mock.patch.object(policy, "_split_staging", lambda core, cut: None):
                for _ in range(3):
                    call(torch.zeros(4, dtype=torch.int64), None, None)
            assert seen == ["head", "tail"]  # traced once each, never per call
        else:
            exc = RuntimeError if outcome == "no_cut" else ValueError
            with pytest.raises(exc):
                policy._direct_compile_split(forward, 4)
    assert core.layer_split is None


@pytest.mark.parametrize("buffers", [True, False])
def test_tail_prelude_skips_embedding_and_ids_gather(buffers):
    """The tail's model forward looks nothing up (its carry rows are the
    input_embeds) and issues no DP ids gather before its layer loop; outside the
    prelude (the loop's late-layer ids, any other forward) the gather runs."""
    from sglang_tpu.models.deepseek_v41 import layer_split as sm

    rows, hc, hidden = 3, 4, 8
    residual = torch.arange(6 * hc * hidden, dtype=torch.float32).view(6, hc, hidden)
    split = (
        sm.LayerSplit("tail", 4, buffers={"residual": residual})
        if buffers
        else sm.LayerSplit("tail", 4, carry={"residual": residual[:rows]})
    )
    model = SimpleNamespace(layer_split=split)
    gathers = []

    def gather(out, local, fb):
        gathers.append(sm._TAIL_PRELUDE.get())

    def forward(model, input_ids, positions, fb, input_embeds, *rest, **kw):
        assert torch.equal(input_embeds, residual[:rows, 0])
        assert sm.skip_ids_gather_in_tail(gather, None, None, None) is None
        return "out"

    ids = torch.zeros(rows, dtype=torch.int64)
    assert sm.tail_prelude(forward, model, ids, None, None) == "out"
    assert gathers == []  # skipped inside the prelude
    sm.skip_ids_gather_in_tail(gather, None, None, None)
    assert gathers == [False]  # runs outside it
    # An explicit input_embeds (multimodal) is kept.
    mine = torch.ones(rows, hidden)
    seen = []
    sm.tail_prelude(
        lambda m, i, p, f, e, *r, **k: seen.append(e), model, ids, None, None, mine
    )
    assert seen[0] is mine


def test_split_hooks_only_with_the_flag():
    from sglang_tpu.models.deepseek_v41 import layer_split as sm

    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT.override(False):
        assert sm.hook_specs() == []
    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT.override(True):
        targets = {t for t, *_ in sm.hook_specs()}
    assert targets == {
        "sglang.srt.models.deepseek_v4_platform_stage.NonCudaDecoderMixin"
        ".forward_hc_pre_from_prev",
        "sglang.srt.models.deepseek_v4.dp_gather_replicate",
    }
    # Both targets resolve on the real modules.
    import importlib

    for t in targets:
        mod, _, attr = t.rpartition(".")
        try:
            obj = importlib.import_module(mod)
        except ModuleNotFoundError:
            mod, _, cls = mod.rpartition(".")
            obj = getattr(importlib.import_module(mod), cls)
        assert callable(getattr(obj, attr))


@pytest.mark.parametrize(
    "parallel, match",
    [
        (SimpleNamespace(attn_tp_size=2, pp_size=1), "attention TP 1"),
        (SimpleNamespace(attn_tp_size=1, pp_size=2), "pipeline parallelism off"),
    ],
)
def test_split_guard_refuses_unsupported_topologies(parallel, match):
    """The guard's step failure and shutdown are per scheduler: it serves one
    scheduler per attention-DP rank (attention TP 1) without pipeline stages."""
    policy = _policy(_core())
    staging = SimpleNamespace(buckets=(8,), null_rows=lambda b: None)
    with (
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_GUARD.override(True),
        mock.patch.object(cp, "get_parallel", lambda: parallel),
    ):
        with pytest.raises(ValueError, match=match):
            policy._split_guard(staging)


@pytest.mark.parametrize("where", ["event", "record"])
@pytest.mark.parametrize("path", ["call", "warmup"])
def test_consumer_recording_failure_releases_the_slot(path, where):
    """make_consumer_event() / record_consumer() raising after the tail was
    queued (serving call and warmup): the ticket is released quarantined
    (consumer_failed) instead of keeping a STAGED slot, and the error propagates."""
    log = []
    policy, metadata, patches = _phase2(
        log, fail_event=where == "event", fail_record=where == "record"
    )

    def body():
        call, warmup_async = policy._direct_compile_split(lambda *a, **k: None, 4)
        if path == "call":
            return call(torch.zeros(6), None, None)
        return warmup_async(torch.zeros(6), None, None)

    if path == "warmup" and where == "event":
        # Warmup queues no event behind the head: its first event is the consumer's.
        policy, metadata, patches = _phase2(log, fail_record=False)
        patches = patches[:-1] + (
            mock.patch.object(
                cp.DeepseekV4DecoderTpuCompilePolicy,
                "_split_staging",
                lambda self, core, cut: (_FirstEventFails(log), 1),
            ),
        )
    with pytest.raises(RuntimeError):
        _run_with(patches, body)
    assert log[-1] == ("consumer_failed",)
    assert ("abort",) not in log


class _FirstEventFails(_Staging):
    def make_consumer_event(self):
        raise RuntimeError("event failed")


def test_timing_observe_failure_in_the_serving_call_aborts_the_ticket():
    log = []
    policy, metadata, patches = _phase2(log)

    def boom(*a, **k):
        raise KeyboardInterrupt

    patches = patches + (
        mock.patch.object(
            cp, "_split_timing", lambda staging: SimpleNamespace(observe=boom)
        ),
    )

    def body():
        call, _ = policy._direct_compile_split(lambda *a, **k: None, 4)
        return call(torch.zeros(6), None, None)

    with pytest.raises(KeyboardInterrupt):
        _run_with(patches, body)
    assert log[-1] == ("abort",)
    assert not [e for e in log if e[0] == "tail"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
