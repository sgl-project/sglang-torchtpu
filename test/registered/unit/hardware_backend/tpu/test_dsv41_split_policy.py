"""SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT policy wiring (CPU, no TPU):

- warmup submits the head AND the tail at once, each against the metadata of the
  call that submitted it (a tail traced in a later callback would see the
  last bucket's metadata), and executes them in order;
- a launch runs the head, then the tail;
- the head and tail graphs see the carry buffers of the policy's KV pool wrapper,
  which appends them to the donated state and takes them back on handback;
- the draft (no Engram hasher) and the env off compile one graph.
"""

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
