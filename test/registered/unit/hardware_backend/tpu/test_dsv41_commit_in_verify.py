"""SGLANG_TPU_DSV41_COMMIT_IN_VERIFY on CPU: one program for a busy step's target
verify and commit's fused accept writer gives the separate programs' outputs,
bitwise.

The world is test_dsv41_relay_pad_c4's TP8-layout rank (scheduler prepare /
resolve / publish / stash, filter and merge, extend interleave, finish,
retraction and re-admission over the 1-, 2-, 4- and 8-request buckets: 6, 12,
24 and 48 verify rows) with the step-start rows (STEP_START_ROWS: the verify
rows, draft inputs and commit's draft ring rows from one op), ACCEPT_IN_WRITER
and the real step path: draft (stubbed forward) -> the real verify (its program
a compiled-function stand-in returning the verify's LogitsProcessorOutput: top-k
ids or logits, hidden states; it writes the target KV) -> the real
_pending_accept -> the real TpuBlockSpecWorker.commit -> the real
TpuBlockDraftWorker.write_draft_kv -> the real draft compile policy's appender ->
the writer program (a compiled-function stand-in over the real
_write_draft_kv_eager: the real fused accept body and packed result; its KV
write writes the draft KV). Both stand-ins route through the call router as
direct_compile's do and run their bodies over their bound inputs put back into
the warmed call's structure (what an executable computes). The warmup is the
worker's own (_warmup_commit_in_verify over a target-policy stand-in); the fused
program is commit_in_verify's own fused function over the two, compiled
(recorded) there.

- outputs: tokens, accept lengths, Engram history, draft KV, target KV and every
  verify and draft-KV-row input are identical flag on vs off at every step, for
  the greedy top-k, the device-drawn simulated top-k (serving's) and the greedy
  full-vocab accepts;
- one launch: each busy step runs the fused program instead of the verify and
  the writer, at 6, 12, 24 and 48 rows;
- stand-ins: poisoned, the outputs do not change, and no op reads one;
- fallbacks (a bucket not selected, a rank-check step, a form not warmed) run
  the separate programs, bitwise; a commit whose writer call is not the planned
  one raises;
- check mode compares each fused launch with the separate programs, and fails
  loud once fallbacks pass its share of the busy steps;
- flag off: no router, the same warmups and program keys.
"""

from __future__ import annotations

import collections
import contextlib
import functools
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from jax import tree_util
from torch.overrides import TorchFunctionMode

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import test_dsv41_relay_pad_c4 as RP  # noqa: E402

from sglang.srt.layers.logits_processor import (  # noqa: E402
    LogitsOutputMode,
    LogitsProcessorOutput,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402
from sglang_tpu.compilation import call_router  # noqa: E402
from sglang_tpu.compilation import (  # noqa: E402
    spec_decode_compile_policy_dflash as dflash_policy,
)
from sglang_tpu.compilation.pending_call import PendingCall  # noqa: E402
from sglang_tpu.experimental.compilation.block_compile_policy import (  # noqa: E402
    TpuBlockSpecDecodeCompilePolicyMixin,
)
from sglang_tpu.experimental.speculative import block_spec_worker as bsw  # noqa: E402
from sglang_tpu.experimental.speculative import spec_ops  # noqa: E402
from sglang_tpu.experimental.speculative.block_draft_worker import (  # noqa: E402
    TpuBlockDraftWorker,
)
from sglang_tpu.experimental.speculative.spec_utils import spec_int_dtype  # noqa: E402
from sglang_tpu.models.deepseek_v41 import commit_in_verify as civ  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

try:  # direct_compile's registration (it needs TorchTPU to import)
    tree_util.register_dataclass(LogitsProcessorOutput)
except ValueError:
    pass

W = RP.W
ACC_LEN = 3.4
# The r11x flags this path reads (STEP_START_ROWS, RELAY_PAD are set by RP._run).
FLAGS = {
    **RP.C4_SET,
    "SGLANG_TPU_DSV41_ACCEPT_IN_WRITER": True,
    "SGLANG_TPU_DSV41_RELAY_AT_STEP_START": True,
}
SIM_FLAGS = {
    "SGLANG_TPU_SPEC_SIM_ACCEPT_COMPILED": True,
    "SGLANG_TPU_DSV41_SIM_ACCEPT_ON_DEVICE": True,
}
# The accept variant each arm's batches fuse: (verify top-k width, simulated).
VARIANTS = {
    "greedy_top_k": (spec_ops.TARGET_CANDIDATES, False),
    "greedy_top1": (1, False),
    "sim_dev_top_k": (1, True),
    "greedy_logits": (None, False),
}


# --- the compiled-function stand-in ------------------------------------------------


def _key(compiled, *args, **kwargs) -> tuple:
    """A specialization key: the call's structure, statics and tensor forms."""
    return (
        compiled.name,
        tuple(
            (
                tree_util.keystr(path),
                (tuple(leaf.shape), leaf.dtype)
                if isinstance(leaf, torch.Tensor)
                else leaf,
            )
            for path, leaf in tree_util.tree_flatten_with_path((args, kwargs))[0]
        ),
    )


# A bound input's place among an artifact's leaves.
_INPUT = object()


def _getter(path):
    return lambda call: civ._get_path(call, path)


class _Artifact:
    """An "executable": the traced call's structure and statics, and the fused
    function's trace record; each launch runs the body over the call's tensor
    inputs put back into that structure, and returns fresh output buffers."""

    def __init__(self, compiled, call):
        self.compiled = compiled
        found, self.treedef = tree_util.tree_flatten_with_path(call)
        self.statics = [
            _INPUT if isinstance(leaf, torch.Tensor) else leaf for _, leaf in found
        ]
        self.tensor_inputs_key_paths = tuple(
            tuple(path) for path, leaf in found if isinstance(leaf, torch.Tensor)
        )
        self.trace = civ._TRACE[0]

    def wait_for_compile(self):
        pass

    def _launch_plan(self):
        planned = tuple((_getter(p), None) for p in self.tensor_inputs_key_paths)
        return self.tensor_inputs_key_paths, None, planned, None

    @staticmethod
    def _planned_tensor_inputs(call, planned):
        return [get(call) for get, _ in planned]

    def _append_tensor_inputs(self, call, inputs):
        inputs.extend(self._planned_tensor_inputs(call, self._launch_plan()[2]))

    def __call__(self, call):
        tensors = iter(self._planned_tensor_inputs(call, self._launch_plan()[2]))
        leaves = [next(tensors) if v is _INPUT else v for v in self.statics]
        traced = tree_util.tree_unflatten(self.treedef, leaves)
        census = RP._CENSUS
        census.record("compiled", self.compiled.name, None)
        previous = civ._TRACE[0]
        civ._TRACE[0] = self.trace
        try:
            with census.suppressed():
                out = self.compiled.fn(*traced[0], **traced[1])
                out = tree_util.tree_map(
                    lambda t: t.clone() if isinstance(t, torch.Tensor) else t, out
                )
        finally:
            civ._TRACE[0] = previous
        return out


class _Compiled:
    """direct_compile.CompiledFunction's surface commit_in_verify reads, routing
    its calls through the call router as the real one does."""

    def __init__(self, fn, *, name, specialization_key=None):
        self.fn = fn
        self.name = name
        self._label_name = name
        self.cache: dict = {}
        self.specialization_key = specialization_key or functools.partial(_key, self)
        self._model = torch.nn.Module()
        self._kv_pool = None
        self._model_extra_tensor_attrs = ()
        self._prune_unused_inputs = False
        self._bake_constants = None
        self._lift_rank = False
        self._uses_rng = False
        self._spmd_safe = False
        self._ignored_argnames = ()

    def _get_artifact(self, args, kwargs, *, async_compile=False):
        key = self.specialization_key(*args, **kwargs)
        artifact = self.cache.get(key)
        if artifact is None:
            if _STATE.frozen and self.name in _PROGRAMS:
                raise AssertionError(f"{self.name}: compiled while serving: {key}")
            artifact = self.cache[key] = _Artifact(self, (args, kwargs))
        return artifact

    def __call__(self, *args, **kwargs):
        router = call_router.ROUTER[0]
        if router is not None:
            routed = router(self, "call", args, kwargs)
            if routed is not call_router.NOT_ROUTED:
                return routed
        return self._get_artifact(args, kwargs)((args, kwargs))

    def warmup_async(self, *args, **kwargs):
        router = call_router.ROUTER[0]
        if router is not None:
            routed = router(self, "warmup_async", args, kwargs)
            if routed is not call_router.NOT_ROUTED:
                return routed
        artifact = self._get_artifact(args, kwargs, async_compile=True)
        return PendingCall(lambda: artifact((args, kwargs)))


def _fake_direct_compile(fn, *, specialization_key, **_):
    return _Compiled(fn, name="commit_in_verify", specialization_key=specialization_key)


class _State:
    frozen = False


# Programs whose specializations must all come from the warmup.
_PROGRAMS = ("target_verify", "draft_kv_writer", "commit_in_verify")
_STATE = _State()


# --- the verify and writer programs -------------------------------------------------


def _verify_body(
    world, tokens, positions, cache_locs, req_pool_indices, history, *, top_k
):
    """The target verify program: RP's verify forward (the Engram history read
    inside it), its rows' target KV, and the logits form the verify asked for."""
    rows = req_pool_indices.repeat_interleave(W)
    hist = history.sum(dim=1)[rows]
    target = RP._next_token(tokens, positions, hist)
    hidden = torch.stack(
        [tokens, positions, cache_locs, hist.to(torch.int64)], dim=1
    ).to(torch.float32)
    slots = cache_locs.to(torch.int64) % world.target_kv.shape[0]
    world.target_kv.index_copy_(0, slots, tokens.to(torch.int64) * 5 + positions)
    if top_k:
        # The argmax first, then the next ids with falling scores.
        width = world.worker._top_k_ids_width()
        cols = torch.arange(width)
        ids = (target[:, None] + cols[None, :]) % (RP.VOCAB - 1)
        scores = 8.0 - cols.to(torch.float32)[None, :].expand(target.shape[0], -1)
        return LogitsProcessorOutput(
            next_token_logits=None,
            hidden_states=hidden,
            next_token_global_top_k_logits=scores.contiguous(),
            next_token_global_top_k_token_ids=ids.to(torch.int32),
        )
    logits = torch.nn.functional.one_hot(target, RP.VOCAB).to(torch.float32) * 8.0
    return LogitsProcessorOutput(next_token_logits=logits, hidden_states=hidden)


class _DraftWorker(TpuBlockDraftWorker):
    """The block draft worker's writer entry; its KV write writes the world's
    draft KV (accepted rows' hidden into their slots), as RP's stub does."""

    # As in serving, the draft ring pool exists only from init_cuda_graphs
    # (_World._worker attaches it there); DEVICE_DRAFT_RING_ROWS engages then.
    swa_ring_pool = None
    full_to_swa = None

    def draft_context(self):
        return contextlib.nullcontext()

    def _write_draft_kv_tail(
        self, *, target_hidden, cache_loc, positions, cache_loc_2d, commit_lens
    ):
        world = self.world
        keep = torch.arange(W)[None, :] < commit_lens.to(torch.int64)[:, None]
        slots = torch.where(keep, cache_loc_2d, 0).reshape(-1).to(torch.int64)
        values = target_hidden.sum(dim=1).to(torch.int64)
        values = torch.where(keep.reshape(-1), values, 0)
        world.kv.index_copy_(0, slots, values)
        if world.census.step is None or world.checking:
            return world.kv[:1].to(torch.float32)  # a warmup's write: not logged
        world.log.append(
            (
                "draft_kv_rows",
                world.census.step,
                positions.tolist(),
                cache_loc.tolist(),
                cache_loc_2d.tolist(),
                commit_lens.tolist(),
            )
        )
        # A value read after the write, as the real writers return.
        return world.kv[:1].to(torch.float32)


class _Policy(TpuBlockSpecDecodeCompilePolicyMixin):
    """The draft compile policy's padded appender and warmups, on a shell."""


_DraftWorker.__abstractmethods__ = frozenset()
_Policy.__abstractmethods__ = frozenset()


def _writer_policy_and_draft(world):
    policy = object.__new__(_Policy)
    policy.b_bucketer = SimpleNamespace(
        buckets=list(RP.BUCKETS),
        max_val=RP.BUCKETS[-1],
        next_bucket=lambda n: next(b for b in RP.BUCKETS if b >= n),
    )
    policy.t_bucketer = None
    policy.draft_token_num = W
    policy.dflash_target_hidden_size = RP.HIDDEN
    policy.model_runner = SimpleNamespace(
        device="cpu", dtype=torch.float32, spec_algorithm=SpeculativeAlgorithm.DSPARK
    )
    policy._dummy_out_cache_loc_dtype = lambda mode: spec_int_dtype()
    policy._precompile_shapes = lambda label, shapes, run: [run(s) for s in shapes]
    policy.pack_result_d2h = True
    draft = object.__new__(_DraftWorker)
    draft.world = world
    draft.model_runner = SimpleNamespace(compile_policy=policy)
    draft.pack_result_d2h = True
    writer = _Compiled(
        draft._write_draft_kv_eager,
        name="draft_kv_writer",
        specialization_key=lambda **kw: (
            "draft_kv_writer",
            dflash_policy._kv_appender_specialization_key(**kw),
        ),
    )
    policy._compiled_kv_appender = writer
    policy.kv_appender_program = writer
    return policy, draft, writer


class _TargetPolicy:
    """The target compile policy's warmup surface: _run_one's verify warmup at a
    bucket (zeros, as _make_warmup_inputs builds them) in the asked logits form."""

    draft_token_num = W

    def __init__(self, world):
        self.world = world
        self.model_runner = SimpleNamespace(device=RP.DEV)

    def _extend_compile_cap(self):
        return RP.CAP

    def target_verify_logits_output_modes(self):
        return (LogitsOutputMode.FULL_VOCAB, LogitsOutputMode.DISTRIBUTED_TOP_K)

    def make_verify_spec_info(self):
        return None

    def _run_one(self, *, num_tokens, bs, logits_output_mode, **_):
        zeros = functools.partial(torch.zeros, dtype=spec_int_dtype())
        world = self.world
        world.verify_warmups += 1
        return world.verify_program.warmup_async(
            zeros((num_tokens,)),
            zeros((num_tokens,)),
            zeros((num_tokens,)),
            zeros((bs,)),
            world.hasher.history,
            top_k=logits_output_mode is LogitsOutputMode.DISTRIBUTED_TOP_K,
        )


# --- the world --------------------------------------------------------------------


class _World(RP._World):
    """RP's TP8 rank with ACCEPT_IN_WRITER's real commit and the two programs."""

    variant = "greedy_top_k"
    rank_check_interval = 0
    tp_size = 1
    # Whether the scheduler allocates the draft ring pool (before init_cuda_graphs).
    ring_pool = True

    def __init__(self, relay_on, census, *, tp8=False):
        self.target_kv = census.mark(torch.zeros((997,), dtype=torch.int64))
        self.verify_program = _Compiled(
            functools.partial(_verify_body, self), name="target_verify"
        )
        self.target_policy = _TargetPolicy(self)
        self.verify_warmups = 0
        # Inside commit_in_verify's check reruns (their writes repeat, unlogged).
        self.checking = False
        super().__init__(relay_on, census, tp8=tp8)

    def _worker(self):
        w = super()._worker()
        policy, draft, writer = _writer_policy_and_draft(self)
        self.writer_program = writer
        self.writer_policy = policy
        w._block_draft_worker = draft
        w._compile_policy = lambda: self.target_policy
        top_k_width, simulated = VARIANTS[self.variant]
        w._verify_top_k_width = top_k_width
        # The base warmups' forced-correct tensors (read by the sim accept warmups).
        w._simulated_correct = {
            (pbs, n): torch.full((pbs,), n, dtype=spec_int_dtype())
            for pbs in RP.BUCKETS
            for n in range(W)
        }
        if simulated:
            w._simulate_acc_len = ACC_LEN
            w._simulate_real_tokens = True
            w._sim_accept_on_device = w._sim_accept_on_device_decision()
            w._sim_draw_params = torch.tensor(
                spec_ops.simulated_draw_params(ACC_LEN, W), dtype=torch.int32
            )
        w._relay_at_step_start = bsw._relay_at_step_start_decision(w)
        w._relay_step_warm = set()
        w._relay_step_frozen = False
        w._accept_in_writer = bsw._accept_in_writer_decision(w)
        assert w._accept_in_writer
        # __init__, before the draft pool exists.
        w._commit_in_verify = bsw._commit_in_verify_decision(w)
        w._commit_in_verify_skip_unselected = (
            w._commit_in_verify and bsw._commit_in_verify_skip_unselected_flag()
        )
        if self.ring_pool:
            draft.swa_ring_pool = object()
        w._init_step_start_ring()  # init_cuda_graphs' first line
        return w

    def warmup(self):
        w = self.worker
        if self.rank_check_interval or self.tp_size > 1:
            w._rank_check_interval = self.rank_check_interval
            w._tp_group = SimpleNamespace(world_size=8, cpu_group=None)
        super().warmup()
        # The verify forms at every bucket and logits mode (the target precompile).
        for pbs in RP.BUCKETS:
            for mode in self.target_policy.target_verify_logits_output_modes():
                self.target_policy._run_one(
                    num_tokens=pbs * W, bs=pbs, logits_output_mode=mode
                )
        # The packed writer form (the draft precompile): rank-check steps' commit.
        policy = self.writer_policy
        for pbs in RP.BUCKETS:
            policy.append_target_hidden_to_draft_kv_by_loc_tpu(
                **policy._verify_append_warm_rows(pbs),
                commit_lens=torch.zeros((pbs,), dtype=torch.int32),
                pack_tokens=torch.zeros((pbs, W), dtype=spec_int_dtype()),
            )
        w._warmup_fused_accept_writer()
        if w._commit_in_verify:
            w._warmup_commit_in_verify()
        with self.census.paused():
            # The warmups wrote their dummy slots, which serving never reads:
            # serve from clean pools in both arms.
            self.kv.zero_()
            self.target_kv.zero_()
        self.router_installed = call_router.ROUTER[0] is not None
        self.warm_keys = {
            name: sorted(map(repr, program.cache))
            for name, program in (
                ("verify", self.verify_program),
                ("writer", self.writer_program),
            )
        }
        _STATE.frozen = True

    def _forward_target_verify(
        self,
        *,
        batch,
        bucket_state,
        verify_tokens,
        rows,
        verify_input,
        spec_info,
        logits_output_mode,
        host_rows,
    ):
        with self.census.paused():
            self.log.append(
                (
                    "verify_in",
                    self.census.step,
                    verify_tokens.tolist(),
                    rows.flat_positions.tolist(),
                    rows.flat_cache_locs.tolist(),
                )
            )
        return self.verify_program(
            verify_tokens,
            rows.flat_positions,
            rows.flat_cache_locs,
            bucket_state.req_pool_indices,
            self.hasher.history,
            top_k=logits_output_mode is LogitsOutputMode.DISTRIBUTED_TOP_K,
        )

    def snapshot(self):
        history, kv = super().snapshot()
        with self.census.paused():
            return history, kv, self.target_kv.clone()


# --- the stand-in guard -------------------------------------------------------------

_METADATA = {"size", "dim", "stride", "storage_offset", "is_contiguous", "numel"}


class _StandInGuard(TorchFunctionMode):
    """Records any torch op (outside metadata reads) that takes a stand-in."""

    def __init__(self):
        super().__init__()
        self.reads: list = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = getattr(func, "__name__", str(func))
        if name not in _METADATA and not name.startswith("__get__"):
            ids = {id(t) for pair in civ._STAND_INS.values() for t in pair}
            for leaf in tree_util.tree_leaves((args, kwargs)):
                if isinstance(leaf, torch.Tensor) and id(leaf) in ids:
                    self.reads.append(name)
        return func(*args, **kwargs)


def _poison(tensor):
    tensor.fill_(77 if not tensor.is_floating_point() else float("nan"))


def _all_gather(gathered, tensor, group=None):
    for out in gathered:
        out.copy_(tensor)


def _all_gather_object(gathered, obj, group=None):
    for i in range(len(gathered)):
        gathered[i] = obj


# --- runs -----------------------------------------------------------------------------


def _run(
    mode,
    *,
    variant="greedy_top_k",
    buckets="1,2,4,8",
    poison=False,
    guard=None,
    rank_check=0,
    tp_size=1,
    extra=(),
    script=None,
    ring_pool=True,
    skip_unselected=False,
):
    """One arm of RP's TP8 script with ACCEPT_IN_WRITER's path; ``mode`` is
    SGLANG_TPU_DSV41_COMMIT_IN_VERIFY, ``buckets`` its _BUCKETS,
    ``skip_unselected`` its _SKIP_UNSELECTED."""
    civ.reset()
    _STATE.frozen = False
    flags = dict(FLAGS)
    if VARIANTS[variant][1]:
        flags.update(SIM_FLAGS)
    flags.update(
        SGLANG_TPU_DSV41_COMMIT_IN_VERIFY=mode,
        SGLANG_TPU_DSV41_COMMIT_IN_VERIFY_BUCKETS=buckets,
        SGLANG_TPU_DSV41_COMMIT_IN_VERIFY_SKIP_UNSELECTED=skip_unselected,
    )
    worlds = []

    def make_world(*args, **kwargs):
        world = type(
            "_ArmWorld",
            (_World,),
            {
                "variant": variant,
                "rank_check_interval": rank_check,
                "tp_size": tp_size,
                "ring_pool": ring_pool,
            },
        )(*args, **kwargs)
        worlds.append(world)
        return world

    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(RP, "_World", make_world))
        stack.enter_context(
            patch.object(civ, "_DIRECT_COMPILE", [_fake_direct_compile])
        )
        stack.enter_context(
            patch.object(
                bsw, "_direct_program", lambda policy: worlds[-1].verify_program
            )
        )
        for module in (bsw, RP.base_spec_worker):
            stack.enter_context(
                patch.object(
                    module,
                    "get_disagg",
                    lambda: SimpleNamespace(disaggregation_mode="null"),
                )
            )
        stack.enter_context(patch.object(torch.distributed, "all_gather", _all_gather))
        stack.enter_context(
            patch.object(torch.distributed, "all_gather_object", _all_gather_object)
        )
        if poison:
            civ._STAND_IN_FILL[0] = _poison
        if guard is not None:
            stack.enter_context(guard)
        for item in extra:
            stack.enter_context(item)
        check_launch = civ._check_launch

        def unlogged_check(*args):
            worlds[-1].checking = True
            try:
                return check_launch(*args)
            finally:
                worlds[-1].checking = False

        stack.enter_context(patch.object(civ, "_check_launch", unlogged_check))
        world, census, outputs = RP._run(
            True, flags=flags, tp8=True, step_start_rows=True, script=script
        )
    counts = civ.counts()
    world.forms = {entry.name: entry for entry in civ._FUSED.values()}
    world.form_keys = {entry.name: key for key, entry in civ._FUSED.items()}
    civ.reset()
    civ._STAND_IN_FILL[0] = None
    _STATE.frozen = False
    return world, census, outputs, counts


@functools.cache
def _arms(variant="greedy_top_k"):
    return _run("", variant=variant), _run("1", variant=variant)


def _compiled_launches(census):
    per_step = collections.OrderedDict()
    for step, phase, kind, name, key, site in census.events:
        if step is not None and kind == "compiled":
            per_step.setdefault(step, []).append(name)
    return per_step


def _assert_same(off, on):
    (off_world, _, off_snaps, _), (on_world, _, on_snaps, _) = off, on
    assert off_world.log == on_world.log
    assert len(off_snaps) == len(on_snaps)
    for step, (a, b) in enumerate(zip(off_snaps, on_snaps)):
        for x, y in zip(a, b):
            assert torch.equal(x, y), step


def _busy_steps(census):
    return [
        s for s, names in _compiled_launches(census).items() if "target_verify" in names
    ]


# --- tests --------------------------------------------------------------------------


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_outputs_identical_on_vs_off(variant):
    off, on = _arms(variant)
    _assert_same(off, on)
    decode_outs = [e for e in off[0].log if e[0] == "decode_out"]
    assert len(decode_outs) > 70
    # Accept lengths vary (the simulated ones between floor and ceil of ACC_LEN).
    assert len({n for e in decode_outs for n in e[3]}) >= (2 if "sim" in variant else 3)
    assert int(off[2][-1][0].abs().sum()) > 0  # the Engram history moved
    assert int(off[2][-1][1].abs().sum()) > 0  # the writer wrote draft KV
    assert int(off[2][-1][2].abs().sum()) > 0  # the verify wrote target KV
    rows = {len(e[2]) for e in off[0].log if e[0] == "verify_in"}
    assert {6, 12, 24} <= rows, rows


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_each_busy_step_launches_one_program_for_verify_and_writer(variant):
    (_, off_census, _, off_counts), (on_world, on_census, _, on_counts) = _arms(variant)
    off_launches, on_launches = (
        _compiled_launches(off_census),
        _compiled_launches(on_census),
    )
    busy = _busy_steps(off_census)
    assert len(busy) > 70
    for step in busy:
        off_names, on_names = off_launches[step], on_launches[step]
        assert off_names.count("target_verify") == 1, (step, off_names)
        assert off_names.count("draft_kv_writer") == 1, (step, off_names)
        assert on_names.count("commit_in_verify") == 1, (step, on_names)
        assert "target_verify" not in on_names and "draft_kv_writer" not in on_names
        assert len(on_names) == len(off_names) - 1, (step, off_names, on_names)
    assert on_counts.get("fused") == len(busy)
    assert not [k for k in on_counts if k.startswith("fallback")], on_counts
    assert "fused" not in off_counts
    active_variant = "greedy_top_k" if variant == "greedy_top1" else variant
    expected_variants = (
        ("sim_dev_logits", "sim_dev_top_k")
        if variant == "sim_dev_top_k"
        else (active_variant,)
    )
    assert sorted(on_world.forms) == sorted(
        f"bs{b}/{v}" for b in RP.BUCKETS for v in expected_variants
    )
    for b in (1, 2, 4):  # 6, 12 and 24 rows (the script never reaches bucket 8)
        assert on_world.forms[f"bs{b}/{active_variant}"].launches > 0, b
    for name, entry in on_world.forms.items():
        form_variant = name.split("/", 1)[1]
        assert sorted(f for _, f in entry.wires) == sorted(
            [civ.HIDDEN_FIELD, civ.target_field(form_variant)]
        )


def test_a_draft_ring_pool_allocated_after_init_engages_the_merge(caplog):
    """The scheduler allocates the draft ring pool after the worker's __init__:
    the merge must still engage once init_cuda_graphs sees the pool (decided in
    __init__, it logged why=device_draft_ring_rows_off on every rank and never ran)."""
    with caplog.at_level("INFO", logger=civ.__name__):
        on = _run("1")
    messages = [r.getMessage() for r in caplog.records]
    assert not any("device_draft_ring_rows_off" in m for m in messages), messages
    assert any("site=commit_in_verify mode=1 used=True" in m for m in messages)
    assert on[0].worker._commit_in_verify and on[3].get("fused", 0) > 70, on[3]


def test_no_draft_ring_pool_keeps_the_separate_programs_bitwise(caplog):
    off = _run("", ring_pool=False)  # commit's writer rows without the ring
    with caplog.at_level("INFO", logger=civ.__name__):
        on = _run("1", ring_pool=False)
    _assert_same(off, on)
    assert not on[0].worker._commit_in_verify and not on[0].router_installed
    assert "fused" not in on[3], on[3]
    messages = [r.getMessage() for r in caplog.records]
    assert any("used=False why=device_draft_ring_rows_off" in m for m in messages)


def test_wired_writer_inputs_are_target_hidden_and_the_accept_target():
    _, (on_world, _, _, _) = _arms()
    entry = on_world.forms["bs2/greedy_top_k"]
    _, writer_key = on_world.form_keys["bs2/greedy_top_k"]
    paths = on_world.writer_program.cache[writer_key].tensor_inputs_key_paths
    wired = civ._wires_str(paths, entry.wires)
    assert "['target_hidden']<-hidden_states" in wired, wired
    assert "['accept_inputs'][0]<-next_token_global_top_k_token_ids" in wired, wired


def test_flag_off_installs_nothing_and_keeps_warmups_and_keys():
    (off_world, _, _, _), (on_world, _, _, _) = _arms()
    assert not off_world.router_installed and on_world.router_installed
    assert not off_world.worker._commit_in_verify
    # The separate programs' warmed keys are the same; the on arm runs two more
    # verify warmups per form (probe and fuse), nothing else.
    assert off_world.warm_keys == on_world.warm_keys
    assert on_world.verify_warmups == off_world.verify_warmups + 2 * len(RP.BUCKETS)


def test_poisoned_stand_ins_change_nothing_and_are_never_read():
    off, _ = _arms()
    guard = _StandInGuard()
    poisoned = _run("1", poison=True, guard=guard)
    _assert_same(off, poisoned)
    assert poisoned[3].get("fused", 0) > 70
    assert guard.reads == [], collections.Counter(guard.reads)


def test_guard_sees_a_read_stand_in():
    """Negative control: the guard records an op that reads a stand-in."""
    off, _ = _arms()
    guard = _StandInGuard()
    original = bsw.TpuBlockSpecWorker._plan_commit_writer

    def reading(self, win, bucket, ring, draft_result, variant, stand_ins):
        stand_ins[0].sum()
        return original(self, win, bucket, ring, draft_result, variant, stand_ins)

    _run(
        "1",
        guard=guard,
        extra=(patch.object(bsw.TpuBlockSpecWorker, "_plan_commit_writer", reading),),
    )
    assert guard.reads and set(guard.reads) == {"sum"}, guard.reads


def test_unselected_buckets_keep_the_separate_programs_bitwise():
    off, _ = _arms()
    on = _run("1", buckets="2,4")
    _assert_same(off, on)
    counts = on[3]
    assert counts.get("unselected", 0) > 0 and counts.get("fused", 0) > 0, counts
    assert sorted(on[0].forms) == ["bs2/greedy_top_k", "bs4/greedy_top_k"]
    launches = _compiled_launches(on[1])
    for step in _busy_steps(off[1]):
        names = launches[step]
        rows = [e for e in on[0].log if e[0] == "verify_in" and e[1] == step]
        fused = len(rows[0][2]) in (12, 24)
        assert ("commit_in_verify" in names) == fused, (step, names)


def _router_spy(seen):
    """Records, per compiled call outside a window, whether a router was set."""
    call = _Compiled.__call__

    def spy(self, *args, **kwargs):
        if _STATE.frozen and civ._ACTIVE[0] is None:
            seen.append(call_router.ROUTER[0] is not None)
        return call(self, *args, **kwargs)

    return patch.object(_Compiled, "__call__", spy)


def test_skip_unselected_keeps_programs_and_counts_and_routes_only_in_windows():
    """SGLANG_TPU_DSV41_COMMIT_IN_VERIFY_SKIP_UNSELECTED: bucket 1 (not selected)
    runs no window, the same programs launch at every step (fused at 12 and 24
    rows), outputs are bitwise those of the plain run, the engagement counts are
    the same, and a compiled call outside a window finds no router."""
    plain_seen, skip_seen = [], []
    plain = _run("1", buckets="2,4", extra=(_router_spy(plain_seen),))
    skip = _run(
        "1", buckets="2,4", skip_unselected=True, extra=(_router_spy(skip_seen),)
    )
    _assert_same(plain, skip)
    assert skip[3] == plain[3]
    assert skip[3].get("unselected", 0) > 5 and skip[3].get("fused", 0) > 50
    assert _compiled_launches(skip[1]) == _compiled_launches(plain[1])
    assert plain_seen and all(plain_seen)
    assert skip_seen and not any(skip_seen)
    assert skip[0].router_installed is False and plain[0].router_installed is True


def test_skip_unselected_check_mode_still_compares_fused_launches(caplog):
    caplog.set_level("INFO", logger=civ.logger.name)
    plain = _run("1", buckets="2,4")
    skip = _run("check", buckets="2,4", skip_unselected=True)
    _assert_same(plain, skip)
    lines = [r.getMessage() for r in caplog.records if "commit_in_verify_check" in r.getMessage()]
    assert lines and all("verify_bitwise=True writer_bitwise=True" in m for m in lines)


def test_rank_check_steps_keep_the_separate_programs_bitwise():
    off = _run("", rank_check=8)
    on = _run("1", rank_check=8)
    _assert_same(off, on)
    counts = on[3]
    assert counts.get("fallback:rank_check", 0) > 5, counts
    assert counts.get("fused", 0) > 60, counts
    # The rank check's steps ran the standalone accept, unfused, in both arms.
    assert (
        on[0].worker._accept_in_writer_rank_check_steps
        == (off[0].worker._accept_in_writer_rank_check_steps)
        > 5
    )


def test_a_form_not_warmed_keeps_the_separate_programs_bitwise():
    off, _ = _arms()
    original = bsw.TpuBlockSpecWorker._warmup_commit_in_verify

    def drop_bs4(self):
        original(self)
        civ.forget({"bs4/greedy_top_k"})

    on = _run(
        "1",
        extra=(
            patch.object(bsw.TpuBlockSpecWorker, "_warmup_commit_in_verify", drop_bs4),
        ),
    )
    _assert_same(off, on)
    assert on[3].get("fallback:form_unwarmed", 0) > 0 and on[3].get("fused", 0) > 0, on[
        3
    ]


def test_a_commit_off_the_plan_raises():
    """commit's writer call must be the planned one: another hidden-state
    tensor (the same values) raises, as the draft KV is already written."""
    original = bsw.TpuBlockSpecWorker._fused_accept_writer_outputs

    def cloned(self, *, target_hidden, rows, accept):
        return original(
            self, target_hidden=target_hidden.clone(), rows=rows, accept=accept
        )

    with pytest.raises(RuntimeError, match="not the planned one"):
        _run(
            "1",
            extra=(
                patch.object(
                    bsw.TpuBlockSpecWorker, "_fused_accept_writer_outputs", cloned
                ),
            ),
        )


def test_check_mode_compares_fused_launches_and_stays_bitwise(caplog):
    off, _ = _arms()
    with caplog.at_level("INFO", logger=civ.__name__):
        on = _run("check")
    _assert_same(off, on)
    checks = [
        r.getMessage()
        for r in caplog.records
        if "commit_in_verify_check" in r.getMessage()
    ]
    forms = on[0].forms
    assert len(checks) == sum(
        min(e.launches, civ.CHECK_LAUNCHES) for e in forms.values()
    )
    assert all("verify_bitwise=True writer_bitwise=True" in m for m in checks), checks
    warm = [
        r.getMessage()
        for r in caplog.records
        if "commit_in_verify_warm" in r.getMessage()
    ]
    assert len(warm) == len(RP.BUCKETS) and all("selfcheck=bitwise" in m for m in warm)
    decision = [
        r.getMessage()
        for r in caplog.records
        if "mode=check used=True" in r.getMessage()
    ]
    assert decision, "no engagement decision line"


def test_engagement_lines_count_fused_launches(caplog):
    with (
        caplog.at_level("INFO", logger=civ.__name__),
        patch.object(civ, "SUMMARY_STEPS", 20),
    ):
        on = _run("1")
    lines = [
        r.getMessage() for r in caplog.records if "engagement steps=" in r.getMessage()
    ]
    assert len(lines) >= 3, lines
    assert all("steps=20 fused=20 fallback=0" in m for m in lines), lines
    first = [
        r.getMessage() for r in caplog.records if "used=True step=" in r.getMessage()
    ]
    assert len(first) == sum(e.launches > 0 for e in on[0].forms.values()) == 3, first


def test_check_mode_fails_loud_when_steps_fall_back():
    original = bsw.TpuBlockSpecWorker._warmup_commit_in_verify

    def drop_all_but_bs1(self):
        original(self)
        civ.forget({f"bs{b}/greedy_top_k" for b in RP.BUCKETS if b != 1})

    with (
        patch.object(civ, "SUMMARY_STEPS", 20),
        pytest.raises(RuntimeError, match="fell back to the separate programs"),
    ):
        _run(
            "check",
            extra=(
                patch.object(
                    bsw.TpuBlockSpecWorker, "_warmup_commit_in_verify", drop_all_but_bs1
                ),
            ),
        )


def test_invalid_flag_value_raises():
    with RP.tpu_envs.SGLANG_TPU_DSV41_COMMIT_IN_VERIFY.override("yes"):
        with pytest.raises(ValueError, match="COMMIT_IN_VERIFY"):
            civ.mode()
    with RP.tpu_envs.SGLANG_TPU_DSV41_COMMIT_IN_VERIFY_BUCKETS.override("3"):
        with pytest.raises(ValueError, match="BUCKETS"):
            civ.selected_buckets((1, 2, 4))


def test_unset_buckets_leave_out_more_than_4_requests(caplog):
    """The flag alone takes the buckets up to 4 requests and names the ones it
    leaves out; a list can name every bucket."""
    flag = RP.tpu_envs.SGLANG_TPU_DSV41_COMMIT_IN_VERIFY_BUCKETS

    def lines():
        return [m for m in caplog.messages if "buckets left out" in m]

    with caplog.at_level("INFO", logger=civ.__name__), flag.override(""):
        assert civ.selected_buckets((1, 2, 4)) == (1, 2, 4)
        assert not lines()
        assert civ.selected_buckets((1, 2, 4, 6, 8)) == (1, 2, 4)
        assert len(lines()) == 1 and "left out: 6,8 " in lines()[0], lines()
        assert civ.selected_buckets((8,)) == ()
    caplog.clear()
    with caplog.at_level("INFO", logger=civ.__name__), flag.override("1,2,4,6,8"):
        assert civ.selected_buckets((1, 2, 4, 6, 8)) == (1, 2, 4, 6, 8)
        assert not lines()


def test_unset_buckets_keep_the_separate_programs_above_4_requests():
    off, _ = _arms()
    on = _run("1", buckets="")
    _assert_same(off, on)
    assert sorted(on[0].forms) == [f"bs{b}/greedy_top_k" for b in (1, 2, 4)]


def test_flags_are_keyed_and_default_off():
    """Off by default and keyed by compile_cache: the flag adds compiled
    programs (F-0086)."""
    from sglang_tpu import compile_cache
    from sglang_tpu.envs import envs as tpu_envs

    _, fields = compile_cache._scan_kernel_sources(compile_cache.kernel_source_roots())
    for flag in (
        tpu_envs.SGLANG_TPU_DSV41_COMMIT_IN_VERIFY,
        tpu_envs.SGLANG_TPU_DSV41_COMMIT_IN_VERIFY_BUCKETS,
    ):
        assert flag.default == ""
        assert flag.name in fields
        assert flag.name not in compile_cache._ENV_FIELDS_NOT_KEYED


def test_a_form_whose_fused_outputs_differ_is_dropped_at_warmup(caplog):
    """The warmup's selfcheck: a fused program whose writer outputs differ from
    the separate writer's is never served (here every form: the flag turns off)."""
    off, _ = _arms()
    original = civ._fused_forward

    def wrong(*args, **kwargs):
        verify_out, writer_out = original(*args, **kwargs)
        return verify_out, (writer_out[0] + 1, *writer_out[1:])

    with caplog.at_level("INFO", logger=civ.__name__):
        on = _run("1", extra=(patch.object(civ, "_fused_forward", wrong),))
    _assert_same(off, on)
    assert not on[0].worker._commit_in_verify and not on[0].router_installed
    assert "fused" not in on[3], on[3]
    messages = [r.getMessage() for r in caplog.records]
    assert sum(
        "commit_in_verify_warm" in m and "used=False" in m for m in messages
    ) == len(RP.BUCKETS)
    assert any("used=False why=no_form_warmed" in m for m in messages), messages


def test_a_form_that_failed_on_another_rank_is_dropped_on_every_rank():
    off, _ = _arms()

    def peer_failed_bs2(gathered, obj, group=None):
        gathered[0] = obj
        for i in range(1, len(gathered)):
            gathered[i] = ["bs2/greedy_top_k"]

    on = _run(
        "1",
        tp_size=8,
        extra=(patch.object(torch.distributed, "all_gather_object", peer_failed_bs2),),
    )
    _assert_same(off, on)
    assert "bs2/greedy_top_k" not in on[0].forms and "bs4/greedy_top_k" in on[0].forms
    assert on[3].get("fallback:form_unwarmed", 0) > 0 and on[3].get("fused", 0) > 0, on[
        3
    ]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
