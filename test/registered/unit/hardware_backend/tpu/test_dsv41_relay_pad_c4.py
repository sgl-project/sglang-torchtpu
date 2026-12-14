"""SGLANG_TPU_DSV41_RELAY_PAD with the c4 set: launch census and exactness.

Through the public entries on CPU, one DP rank under DP attention: the
scheduler's prepare_for_decode (HostPaddedDraftInput, LEAN_PREPARE_DECODE),
resolve_seq_lens_cpu / resolve_forward_inputs (the FutureMap, padded or not),
TpuSpecWorker.forward_batch_generation (_forward_decode, the idle-rank step,
extend), step (select_verify_rows_packed), the real draft()/verify()/_accept
(greedy)/commit() (DEVICE_DRAFT_RING_ROWS, SPEC_COMPILED_TAIL's Engram commit,
PACKED_RESULT_D2H's packed tail) and _pack_decode_result, then the scheduler's
publish (on_publish) / stash and filter / merge (the experimental-spec hooks'
row rebuild). Stubbed: the draft and verify forwards, the extend's target
forward, the draft KV writers (test compiled ops that also model the KV writes)
and the Engram history owner's construction (its commit is the real CPU op).

Every compiled op runs through compiled_op's direct-compile path with a
recording stand-in for direct_compile: one launch per call, its specialization
key, warmups (precompile) recorded. A torch-function mode records every eager
op on a device tensor outside compiled ops (one deferred-eager op each, an
upper bound on its flushes), host->device uploads and device reads.

- census: RELAY_PAD on never adds a launch vs off at any step (first step,
  bucket hit, bucket miss, bucket change by a DP peer, idle <-> busy, extend,
  idle extend, finish, retraction and re-admission); busy steady 4 -> 1
  launches for the relay family (Engram commit inputs + commit kernel,
  publish/stash index_copy_, the resolve gathers), idle -2;
- exactness: tokens, accept lengths, Engram history, draft KV writes and the
  verify inputs are identical on vs off, with the c4 set on in both arms;
- no serving specialization of a relay-family compiled op that warmup did not
  build (frozen after warmup).
"""

from __future__ import annotations

import collections
import contextlib
import functools
import os
import sys
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_flatten, tree_map

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.compilation import compiled_op as compiled_op_module
from sglang.srt.compilation.compiled_op import compiled_op
from sglang.srt.environ import envs as core_envs
from sglang.srt.managers import overlap_utils
from sglang.srt.managers.overlap_utils import FutureMap, RelayPayload
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang_tpu import overlap_utils_tpu
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.speculative import base_spec_worker
from sglang_tpu.experimental.speculative import block_spec_worker as bsw
from sglang_tpu.experimental.speculative import draft_info, mixed_step, relay_pad
from sglang_tpu.experimental.speculative.block_info import HostPaddedBlockDraftInput
from sglang_tpu.experimental.speculative.packed_result import (
    pack_result_device,
    unpack_host,
)
from sglang_tpu.experimental.speculative.spec_ops import (
    build_draft_block_inputs,
)
from sglang_tpu.experimental.speculative.spec_utils import spec_int_dtype  # noqa: E402
from sglang_tpu.models.deepseek_v41 import engram_device_history, engram_host

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

DEV = "cpu"
W = 6  # verify rows: DSpark gamma 5 + bonus
POOL = 17  # request pool rows; row 0 is the reserved padding row
COLS = 4096  # req_to_token columns per row
BUCKETS = (1, 2, 4, 8)
CAP = 16  # extend compile cap (rows)
TOKENS = 64  # extend token bucket
VOCAB = 97
HIDDEN = 4
NGRAM = 2  # Engram history columns (n - 1)
MASK_ID = VOCAB - 1

# The c4 set's switches this path reads (recipe deepseek_v41_flash_dspark_c4.py +
# the run's profile overrides). BAKE_SMALL_CONSTANTS and SKIP_DEAD_DP_UPLOADS act inside the model forwards (stubbed here); they are
# set so that any read on this path sees the c4 value.
C4_SET = {
    "SGLANG_TPU_DSV41_LEAN_PREPARE_DECODE": True,
    "SGLANG_TPU_DSV41_PACKED_RESULT_D2H": True,
    "SGLANG_TPU_DSV41_BAKE_SMALL_CONSTANTS": True,
    "SGLANG_TPU_DSV41_DRAFT_EMITS_VERIFY_TOKENS": True,
    "SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY": True,
    "SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED": True,
    "SGLANG_TPU_DSV41_SKIP_DEAD_DP_UPLOADS": True,  # P3'
    "SGLANG_TPU_DSV41_VERIFY_INPUT_PACK": True,
    "SGLANG_TPU_SPEC_COMPILED_TAIL": True,
    "SGLANG_TPU_SPEC_DEVICE_DRAFT_RING_ROWS": True,
    "SGLANG_TPU_SPEC_HOST_INPUT_MEMO": True,
    "SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY": True,
}

# Compiled ops of the relay family (and the per-step ops around it) whose
# serving keys must all be warm.
RELAY_FAMILY = (
    "gather_bucket_rows",
    "scatter_bucket_rows",
    "decode_relay_step",
    "commit_inputs_int32",
    "pad_state_rows",
)

_DSPARK = SimpleNamespace(
    is_none=lambda: False,
    is_some=lambda: True,
    is_ngram=lambda: False,
    is_eagle=lambda: False,
    is_eagle3=lambda: False,
    is_standalone=lambda: False,
    is_dspark=lambda: True,
    is_dflash_family=lambda: False,
    need_topk=lambda: False,
    supports_grammar_overlap=lambda: False,
    name="DSPARK",
)


# --- the census ----------------------------------------------------------------

_CENSUS: _Census | None = None
_HERE = os.path.abspath(__file__)
_TORCH_DIR = os.path.dirname(torch.__file__)
_METADATA = {
    "size",
    "dim",
    "numel",
    "stride",
    "storage_offset",
    "is_contiguous",
    "data_ptr",
    "untyped_storage",
    "element_size",
    "is_floating_point",
    "is_complex",
    "__len__",
    "__hash__",
    "__format__",
    "__repr__",
    "get_device",
    "nelement",
    "ndimension",
    "_is_view",
    "__reduce_ex__",
    "__deepcopy__",
    "__setstate__",
    "requires_grad_",
    "__get__",
    "__set__",
    "type",
    # Flag reads (compiled_op_fast_call's tensor fingerprint), not launches.
    "is_conj",
    "is_neg",
    "layout",
}
_VIEWS = {
    "view",
    "reshape",
    "narrow",
    "select",
    "unsqueeze",
    "squeeze",
    "expand",
    "flatten",
    "t",
    "transpose",
    "permute",
    "detach",
    "view_as",
    "as_strided",
    "split",
    "chunk",
    "unbind",
    "contiguous",
    "__iter__",
}
_READS = {
    "cpu",
    "item",
    "tolist",
    "numpy",
    "__int__",
    "__float__",
    "__bool__",
    "__index__",
}


_CENSUS_FRAMES = {"__torch_function__", "__call__", "record", "kernel", "_c_kernel"}


def _site() -> str:
    frame = sys._getframe(2)
    while frame is not None:
        name = frame.f_code.co_filename
        if not name.startswith(_TORCH_DIR) and not (
            name == _HERE and frame.f_code.co_name in _CENSUS_FRAMES
        ):
            if "sglang" in name:
                name = name[name.rindex("sglang") :]
            return f"{os.path.basename(name)}:{frame.f_lineno}:{frame.f_code.co_name}"
        frame = frame.f_back
    return "?"


def _sig(values) -> tuple:
    leaves, _ = tree_flatten(values)
    return tuple(
        (tuple(v.shape), str(v.dtype)) if isinstance(v, torch.Tensor) else repr(v)
        for v in leaves
    )


class _Census(TorchFunctionMode):
    """Launches of one run: compiled ops (one each), the eager ops on device
    tensors outside them, host->device uploads and device reads."""

    def __init__(self):
        super().__init__()
        self.events: list[tuple] = []
        self.warm: dict[str, set] = collections.defaultdict(set)
        self.eager_warm: set = set()
        self.phase = "init"
        self.step = None
        self._suppress = 0
        self._device = weakref.WeakValueDictionary()
        self.recording = True

    # device tensors ------------------------------------------------------------
    def mark(self, value):
        for leaf in tree_flatten(value)[0]:
            if isinstance(leaf, torch.Tensor):
                self._device[id(leaf)] = leaf
        return value

    def is_device(self, value) -> bool:
        return self._device.get(id(value)) is value

    def _any_device(self, args, kwargs) -> bool:
        return any(
            isinstance(v, torch.Tensor) and self.is_device(v)
            for v in tree_flatten((args, kwargs))[0]
        )

    @contextlib.contextmanager
    def suppressed(self):
        self._suppress += 1
        try:
            yield
        finally:
            self._suppress -= 1

    @contextlib.contextmanager
    def paused(self):
        """Host-side bookkeeping of the test itself (result reads): unrecorded."""
        recording, self.recording = self.recording, False
        try:
            yield
        finally:
            self.recording = recording

    def record(self, kind, name, key, site=None):
        if self.recording:
            self.events.append(
                (self.step, self.phase, kind, name, key, site or _site())
            )

    # the mode ------------------------------------------------------------------
    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if self._suppress:
            return func(*args, **kwargs)
        name = getattr(func, "__name__", str(func))
        if name in _METADATA:
            out = func(*args, **kwargs)
            if self._any_device(args, kwargs) and isinstance(out, torch.Tensor):
                self.mark(out)
            return out
        dev_in = self._any_device(args, kwargs)
        if name == "to" and args and isinstance(args[0], torch.Tensor):
            target = kwargs.get("device")
            for value in args[1:]:
                if isinstance(value, (str, torch.device)):
                    target = value
            out = func(*args, **kwargs)
            if target is not None and not self.is_device(args[0]):
                # An upload: a fresh device tensor, never the host one itself.
                if out is args[0]:
                    with self.suppressed():
                        out = out.clone()
                self.record("h2d", "to", _sig(args[0]))
                return self.mark(out)
            if self.is_device(args[0]):
                if out is not args[0]:
                    self.record("eager", "to", _sig(args[0]))
                return self.mark(out)
            return out
        if name in _READS and dev_in:
            self.record("d2h", name, _sig(args[:1]))
            return func(*args, **kwargs)
        factory_device = kwargs.get("device") is not None
        out = func(*args, **kwargs)
        if name == "copy_" and len(args) >= 2:
            dst, src = args[0], args[1]
            if self.is_device(dst) and not self.is_device(src):
                self.record("h2d", "copy_", _sig(src))
            elif self.is_device(src) and not self.is_device(dst):
                self.record("d2h", "copy_", _sig(src))
            elif self.is_device(dst):
                self.record("eager", "copy_", _sig(args))
            return out
        if dev_in or factory_device:
            if name in _VIEWS or (
                name == "__getitem__"
                and not any(
                    isinstance(v, torch.Tensor) for v in tree_flatten(args[1:])[0]
                )
            ):
                self.record("view", name, _sig(args[:1]))
            else:
                key = (name, _sig((args, kwargs)))
                if self.phase == "warmup":
                    self.eager_warm.add(key)
                self.record("eager", name, key[1])
            self.mark(out)
        return out


class _FakeDirect:
    """direct_compile's stand-in: runs the op eagerly as one launch."""

    def __init__(self, fn, *, specialization_key, name=None, **_):
        self.fn = fn
        self.name = getattr(fn, "__name__", str(fn))
        self.key = specialization_key

    @property
    def cache(self):
        return _CENSUS.warm[self.name]

    def precompile(self, *args, async_compile=False, **kwargs):
        _CENSUS.warm[self.name].add(self.key(*args, **kwargs))
        return None

    def __call__(self, *args, **kwargs):
        census = _CENSUS
        key = self.key(*args, **kwargs)
        if census.phase == "warmup":
            census.warm[self.name].add(key)  # an executed warmup compiles too
        census.record("compiled", self.name, key)
        with census.suppressed():
            out = self.fn(*args, **kwargs)
            out = tree_map(
                lambda t: t.clone() if isinstance(t, torch.Tensor) else t, out
            )
        return census.mark(out)


def _c_kernel(name, fn):
    """An eager custom-kernel call (the Engram commit outside a compiled op)."""

    @functools.wraps(fn)
    def kernel(*args):
        census = _CENSUS
        if census is None or census._suppress:
            return fn(*args)
        census.record("kernel", name, _sig(args))
        with census.suppressed():
            out = fn(*args)
        return census.mark(out)

    return kernel


@contextlib.contextmanager
def _census():
    global _CENSUS
    census = _Census()
    _CENSUS = census
    graph = SimpleNamespace(graph=SimpleNamespace(tpu_compile_tracer="direct"))
    try:
        with contextlib.ExitStack() as stack:
            stack.enter_context(
                patch.object(compiled_op_module, "is_tpu", lambda: True)
            )
            stack.enter_context(
                patch.object(compiled_op_module, "get_exec", lambda: graph)
            )
            stack.enter_context(
                patch.object(compiled_op_module, "direct_compile", _FakeDirect)
            )
            stack.enter_context(
                patch.object(compiled_op_module, "current_warmup_queue", lambda: None)
            )
            stack.enter_context(core_envs.SGLANG_ENABLE_TORCH_COMPILE.override(True))
            stack.enter_context(census)
            yield census
    finally:
        _CENSUS = None


# --- the test's device programs (stubs of the forwards) -------------------------


def _next_token(tokens, positions, history_sums):
    return (tokens * 31 + positions * 7 + history_sums * 3 + 5) % (VOCAB - 1)


@compiled_op()
def stub_draft_forward(bonus, seq_lens, live_mask, req_pool_indices, history, block):
    """The draft block forward: the target's greedy chain from the bonus token,
    with one draft corrupted at a position given by the length (so accept
    lengths vary with the relayed state)."""
    hist = history.sum(dim=1)[req_pool_indices]
    tokens = [bonus]
    for j in range(W - 1):
        tokens.append(_next_token(tokens[-1], seq_lens + j, hist))
    drafts = torch.stack(tokens[1:], dim=1)
    wrong = (seq_lens * 5 + bonus) % (W + 1)
    cols = torch.arange(W - 1)[None, :]
    drafts = torch.where(cols == wrong[:, None], (drafts + 1) % (VOCAB - 1), drafts)
    # In greedy_markov_drafts' dtype: int64, or int32 with EAGER_INT32_INPUTS.
    drafts = torch.where(live_mask[:, None], drafts, 0).to(spec_int_dtype())
    hidden = block.to(torch.float32).reshape(-1, 1).expand(-1, HIDDEN) * 0.5
    verify = torch.cat([bonus[:, None], drafts], dim=1).reshape(-1)
    return hidden.contiguous(), drafts, verify


@compiled_op()
def stub_verify_forward(tokens, positions, cache_locs, req_pool_indices, history):
    """The target verify forward: logits of _next_token (ENGRAM_STAGE_IN_VERIFY: the Engram history
    is read inside the verify program), hidden of the tokens."""
    rows = req_pool_indices.repeat_interleave(W)
    hist = history.sum(dim=1)[rows]
    target = _next_token(tokens, positions, hist)
    logits = torch.nn.functional.one_hot(target, VOCAB).to(torch.float32) * 8.0
    hidden = torch.stack(
        [tokens, positions, cache_locs, hist.to(torch.int64)], dim=1
    ).to(torch.float32)
    return logits, hidden


@compiled_op()
def stub_draft_kv(kv, hidden, cache_loc_2d, commit_lens):
    """The draft KV writer: accepted rows' hidden into their slots (others to
    slot 0, the reserved one)."""
    pbs = cache_loc_2d.shape[0]
    keep = torch.arange(W)[None, :] < commit_lens.to(torch.int64)[:, None]
    # index_copy takes a long index (int32 cache locs: EAGER_INT32_INPUTS).
    slots = torch.where(keep, cache_loc_2d, 0).reshape(-1).to(torch.int64)
    values = hidden.sum(dim=1).to(torch.int64).reshape(pbs * W)
    values = torch.where(keep.reshape(-1), values, 0)
    return kv.index_copy(0, slots, values), kv[:1] + 0


@compiled_op()
def stub_draft_kv_packed(kv, hidden, cache_loc_2d, commit_lens, pack_tokens):
    kv, tail = stub_draft_kv.__wrapped__(kv, hidden, cache_loc_2d, commit_lens)
    return kv, pack_result_device(pack_tokens, commit_lens, tail)


@compiled_op()
def stub_target_extend(last_tokens, positions, rows, history):
    """The extend's target forward: sampled tokens (int32, at the cap rows) and
    hidden at the token bucket."""
    hist = history.sum(dim=1)[rows]
    tokens = _next_token(last_tokens, positions, hist).to(torch.int32)
    hidden = torch.zeros((TOKENS, HIDDEN), dtype=torch.float32)
    return tokens, hidden


@compiled_op()
def stub_extend_history(history, rows, values):
    """The extend's Engram history rows of the admitted prompts."""
    return history.index_copy(0, rows, values)


@compiled_op()
def stub_extend_draft_kv(kv, hidden):
    return kv + 0, kv[:1] + 0


# --- the world -------------------------------------------------------------------


class _Hasher:
    pad_row = POOL

    def __init__(self):
        self.history = torch.zeros((POOL + 1, NGRAM), dtype=torch.int32)


class _Req:
    def __init__(self, rid, prompt_len, max_new):
        self.rid = rid
        self.prompt_len = prompt_len
        self.max_new = max_new
        self.output: list[int] = []
        self.row = None
        self.kv = SimpleNamespace(kv_committed_len=0, kv_allocated_len=0)
        self.decode_batch_idx = 0
        self.lora_id = None

    def finished(self):
        return len(self.output) >= self.max_new


class _World:
    """One DP rank: the scheduler's batches, FutureMap and the spec worker
    (``tp8``: one rank of the TP8 layout instead: attention DP 1, no DP
    attention, no DP peers)."""

    def __init__(self, relay_on: bool, census: _Census, *, tp8: bool = False):
        self.relay_on = relay_on
        self.census = census
        self.tp8 = tp8
        req_to_token = (
            torch.arange(POOL, dtype=torch.int64)[:, None] * COLS
            + torch.arange(COLS, dtype=torch.int64)[None, :]
            + 1
        )
        self.pool = SimpleNamespace(
            req_to_token=req_to_token, host_resident=True, size=POOL
        )
        self.free_rows = list(range(1, POOL))
        self.hasher = _Hasher()
        census.mark(self.hasher.history)
        owner = object.__new__(engram_device_history.EngramDeviceHistory)
        owner._hasher_ref = weakref.ref(self.hasher)
        owner._ops = {
            "commit": _c_kernel(
                "engram_commit",
                engram_device_history._cpu_ops(
                    pad_row=POOL, pad_id=0, image_token_id=None
                )["commit"],
            )
        }
        owner.pad_row = POOL
        owner.device = torch.device(DEV)
        self.owner = owner
        self.kv = census.mark(torch.zeros((POOL * COLS + 1,), dtype=torch.int64))
        self.worker = self._worker()
        self.future_map = self._future_map()
        self.running = None  # the running decode batch
        self.pending = None  # (reqs, result) of the previous step, processed next
        self.log: list = []

    # construction ------------------------------------------------------------------
    def _worker(self):
        w = object.__new__(bsw.TpuBlockSpecWorker)
        w.num_drafts = W - 1
        w.num_verify_rows = W
        w.device = DEV
        w._bucket = None
        w._relay_write_index = None
        w._idle_inputs = {}
        w._step_host_rows = None
        w._target_has_linear_attn = False
        w._rank_check_interval = 0
        w._dp_attention = not self.tp8
        w._attn_tp_size = 8 if self.tp8 else 1
        w._verify_top_k_width = None
        w._sampled_drafts = False
        w._simulate_acc_len = 0
        w._simulate_real_tokens = False
        w._sim_accept_logged = set()
        w._block_verification = False
        w._bsearch_filtering = True
        w._verify_ct = 0
        w._spec_algorithm = _DSPARK
        w._relay_pad = tpu_envs.SGLANG_TPU_DSV41_RELAY_PAD.get()
        w._fresh_relay_rows = (
            tpu_envs.SGLANG_TPU_SPEC_FRESH_RELAY_ROWS.get() and not w._relay_pad
        )
        w._verify_input_pack = base_spec_worker._verify_input_pack_decision(w)
        w._spec_int_dtype = spec_int_dtype()
        w._packed_result_d2h = tpu_envs.SGLANG_TPU_DSV41_PACKED_RESULT_D2H.get()
        w._compiled_tail_flag = tpu_envs.SGLANG_TPU_SPEC_COMPILED_TAIL.get()
        w._draft_verify_tokens_flag = (
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_EMITS_VERIFY_TOKENS.get()
        )
        w._mask_token_id = MASK_ID
        w._step_start_rows = bsw._step_start_rows_decision(w)
        w._step_start_ring = False
        w._draft_block_width = W
        w._rng_step = torch.zeros((1,), dtype=torch.int64).to(DEV)
        w._tp_sync = SimpleNamespace(sync=lambda site, t: t, enabled=lambda site: False)
        runner = SimpleNamespace(
            attn_backend=object(),
            ngram_embedding_manager=SimpleNamespace(engram_hasher=self.hasher),
            spec_algorithm=_DSPARK,
            req_to_token_pool=self.pool,
            max_running_requests=BUCKETS[-1],
            model_config=SimpleNamespace(vocab_size=VOCAB),
            compile_policy=None,
        )
        w._target_worker = SimpleNamespace(
            model_runner=runner,
            device=DEV,
            forward_batch_generation=self._target_extend,
        )
        w._block_draft_worker = SimpleNamespace(
            draft_context=contextlib.nullcontext,
            write_draft_kv=self._write_draft_kv,
            swa_ring_pool=object(),  # DEVICE_DRAFT_RING_ROWS engages
            full_to_swa=None,
        )
        w._draft_runner = SimpleNamespace(attn_backend=object())
        w._b_bucketer = lambda: SimpleNamespace(
            buckets=list(BUCKETS),
            max_val=BUCKETS[-1],
            next_bucket=lambda n: next(b for b in BUCKETS if b >= n),
        )
        w._bucket_sizes = lambda: tuple(BUCKETS)
        w._compile_policy = lambda: SimpleNamespace(_extend_compile_cap=lambda: CAP)
        w._check_supported = lambda **kw: None
        w._forward_draft_block = self._forward_draft_block
        w._forward_target_verify = self._forward_target_verify
        w._write_extend_draft_kv = self._write_extend_draft_kv
        # init_cuda_graphs' first lines (the per-bucket draft counts, the relay).
        w._all_drafts = {
            pbs: torch.full((pbs,), W - 1, dtype=torch.int32, device=DEV)
            for pbs in BUCKETS
        }
        if w._relay_pad:
            relay_pad.configure(max(BUCKETS[-1], CAP))
        else:
            relay_pad.configure(None)
        w._init_step_start_ring()  # init_cuda_graphs' first line
        return w

    def _future_map(self):
        from sglang_tpu.hooks.experimental_spec import materialize_future_map

        base = FutureMap(DEV, _DSPARK, self.pool, needs_cpu_seq_lens=False)
        base._use_dynamic_index = True
        base.tpu_direct_handoff = None
        base.tpu_published_seq_lens = None
        with (
            patch(
                "sglang_tpu.hooks.experimental_spec.is_experimental_spec",
                lambda algo: True,
            ),
            patch(
                "sglang_tpu.compilation.recompilation_checker.snapshot_recompilation_baseline",
                lambda: None,
            ),
            patch.object(torch.accelerator, "synchronize", lambda: None),
        ):
            fm = materialize_future_map(base, _DSPARK, DEV, self.pool)
        fm._use_dynamic_index = True
        fm.tpu_direct_handoff = None
        fm.tpu_published_seq_lens = None
        assert isinstance(fm, relay_pad.PaddedSpecFutureMap) == self.relay_on
        self.census.mark([fm.new_seq_lens_buf, fm.output_tokens_buf])
        return fm

    def warmup(self):
        """The worker's warmups for the ops on this path (init_cuda_graphs)."""
        w = self.worker
        self.census.phase = "warmup"
        with patch.object(base_spec_worker, "eager_warmup", _eager_warmup):
            w._warmup_logical_bs_ops()
            w._warmup_relay_and_results()
            if w._relay_pad:
                w._warmup_relay_pad()
            w._warmup_device_draft_ring_rows()
            w._warmup_engram_commit_ids()
        self.census.phase = "serve"

    # stubs ------------------------------------------------------------------------------
    def _forward_draft_block(self, *, state, live_mask, rows, verify_input):
        w = self.worker
        start = w._step_start
        if start is not None and start.rows is rows:
            # As TpuBlockSpecWorker._forward_draft_block: STEP_START_ROWS' inputs.
            inputs = start.draft_inputs
        else:
            inputs = build_draft_block_inputs(
                state.bonus_tokens, rows, state.seq_lens, live_mask, MASK_ID, W
            )
        with self.census.paused():
            self.log.append(
                (
                    "draft_in",
                    self.census.step,
                    [t.tolist() for t in inputs],
                )
            )
        hidden, drafts, verify = stub_draft_forward(
            state.bonus_tokens,
            state.seq_lens,
            live_mask,
            state.req_pool_indices,
            self.hasher.history,
            inputs.input_ids,
        )
        pbs = state.seq_lens.shape[0]
        return (
            hidden.view(pbs, W, -1),
            drafts,
            None,
            verify if w._emits_verify_tokens() else None,
        )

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
        logits, hidden = stub_verify_forward(
            verify_tokens,
            rows.flat_positions,
            rows.flat_cache_locs,
            bucket_state.req_pool_indices,
            self.hasher.history,
        )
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
        out = SimpleNamespace(
            next_token_logits=logits,
            hidden_states=hidden,
            has_next_token_global_top_k=False,
        )
        out.trim_next_token_outputs = lambda n: None
        return out

    def _write_draft_kv(
        self,
        *,
        target_hidden,
        positions,
        cache_loc,
        cache_loc_2d,
        commit_lens,
        pack_tokens=None,
    ):
        with self.census.paused():
            # The draft ring rows (commit's, or STEP_START_ROWS').
            self.log.append(
                (
                    "draft_kv_rows",
                    self.census.step,
                    positions.tolist(),
                    cache_loc.tolist(),
                    cache_loc_2d.tolist(),
                )
            )
        if pack_tokens is None:
            self.kv, tail = stub_draft_kv(
                self.kv, target_hidden, cache_loc_2d, commit_lens
            )
        else:
            self.kv, tail = stub_draft_kv_packed(
                self.kv, target_hidden, cache_loc_2d, commit_lens, pack_tokens
            )
        return tail

    def _write_extend_draft_kv(self, batch, target_hidden):
        self.kv, tail = stub_extend_draft_kv(self.kv, target_hidden)
        return tail

    def _target_extend(self, batch, *, capture_hidden_mode, pp_proxy_tensors):
        reqs = batch.reqs
        last = torch.zeros((CAP,), dtype=torch.int64)
        pos = torch.zeros((CAP,), dtype=torch.int64)
        rows = torch.zeros((CAP,), dtype=torch.int64)
        hist_rows = torch.zeros((max(len(reqs), 1),), dtype=torch.int64)
        hist_vals = torch.zeros((max(len(reqs), 1), NGRAM), dtype=torch.int32)
        for i, req in enumerate(reqs):
            ctx = req.prompt_len + len(req.output)
            last[i] = (req.rid * 13 + ctx) % (VOCAB - 1)
            pos[i] = ctx - 1
            rows[i] = req.row
            hist_rows[i] = req.row
            hist_vals[i] = torch.tensor([req.rid % 7, ctx % 11], dtype=torch.int32)
        if reqs:
            self.hasher.history = stub_extend_history(
                self.hasher.history,
                hist_rows.to(DEV, non_blocking=True),
                hist_vals.to(DEV, non_blocking=True),
            )
        tokens, hidden = stub_target_extend(
            last.to(DEV, non_blocking=True),
            pos.to(DEV, non_blocking=True),
            rows.to(DEV, non_blocking=True),
            self.hasher.history,
        )
        pbs = max(len(reqs), 1)
        pbs = next(b for b in BUCKETS if b >= pbs)
        from sglang.srt.managers.utils import GenerationBatchResult

        logits = SimpleNamespace(hidden_states=hidden, hidden_states_token_indices=None)
        return GenerationBatchResult(
            logits_output=logits, next_token_ids=tokens[:pbs], can_run_cuda_graph=False
        )

    # scheduler -------------------------------------------------------------------------
    def _batch(self, reqs, mode):
        rows = torch.tensor([r.row for r in reqs], dtype=torch.int64)
        batch = SimpleNamespace(
            reqs=list(reqs),
            forward_mode=mode,
            is_extend_in_batch=mode == ForwardMode.EXTEND,
            mixed_verify=None,
            mixed_verify_batch=None,
            has_grammar=False,
            return_logprob=False,
            device=DEV,
            enable_overlap=True,
            host_pad_bs=lambda n: next(b for b in BUCKETS if b >= n),
            spec_algorithm=_DSPARK,
            req_to_token_pool=self.pool,
            token_to_kv_pool_allocator=SimpleNamespace(page_size=1),
            tree_cache=None,
            maybe_evict_swa=lambda: None,
            sampling_info=SimpleNamespace(
                is_all_greedy=True,
                penalizer_orchestrator=SimpleNamespace(is_required=False),
            ),
            req_pool_indices_cpu=rows,
            req_pool_indices=rows.to(DEV, non_blocking=True) if reqs else None,
            seq_lens=None,
            seq_lens_cpu=None,
            seq_lens_sum=None,
            orig_seq_lens=None,
            input_ids=None,
            out_cache_loc=None,
            multimodal_inputs=None,
            prefill_input_ids_cpu=None,
            mix_running_indices=None,
            global_num_tokens=None,
            global_num_tokens_for_logprob=None,
            spec_info=None,
            mm_input_ids_cpu=None,
        )
        batch.batch_size = lambda: len(batch.reqs)
        return batch

    def _forward(self, batch, peer_max, phase="forward"):
        # The TP8 layout has no DP attention: no synced DP sizes.
        batch.global_num_tokens = None if self.tp8 else [len(batch.reqs), peer_max]
        future_indices = batch.req_pool_indices
        on_publish = (
            functools.partial(self.future_map.publish, future_indices)
            if future_indices is not None
            else (lambda lens: None)
        )
        self.census.phase = phase
        with patch.object(base_spec_worker, "is_host_padded", lambda info: True):
            result = self.worker.forward_batch_generation(batch, on_publish=on_publish)
        if future_indices is not None and result.next_draft_input is not None:
            self.census.phase = "stash"
            self.future_map.stash(
                future_indices, RelayPayload.from_draft_input(result.next_draft_input)
            )
        return result

    def _process(self):
        """The previous step's result(s) on the host (the copy worker's D2H): a
        MIXED step leaves two, processed prefill then decode as the scheduler's
        process_batch_result does."""
        if self.pending is None:
            return
        pending = self.pending
        self.pending = None
        for item in pending if isinstance(pending, list) else [pending]:
            self._process_one(*item)

    def _process_one(self, reqs, result, kind):
        with self.census.paused():
            if kind == "extend":
                tokens = result.next_token_ids.tolist()
                for i, req in enumerate(reqs):
                    req.output.append(int(tokens[i]))
                self.log.append(
                    ("extend_out", [r.rid for r in reqs], tokens[: len(reqs)])
                )
                return
            packed = getattr(result, "_tpu_packed_result", None)
            if packed is not None:
                ids, lens, block_lens = unpack_host(packed.tensor.cpu(), packed)
                assert torch.equal(lens, block_lens)
            else:
                ids, lens = result.next_token_ids.cpu(), result.accept_lens.cpu()
            ids = ids.view(len(reqs), W).tolist()
            lens = lens.tolist()
            for req, row, n in zip(reqs, ids, lens):
                req.output.extend(row[:n])
                req.kv.kv_committed_len += n
            self.log.append(("decode_out", [r.rid for r in reqs], ids, lens))

    def _filter(self, keep):
        batch = self.running
        if len(keep) == len(batch.reqs):
            return
        self.census.phase = "filter"
        keep_cpu = [i for i, r in enumerate(batch.reqs) if r in keep]
        keep_dev = torch.tensor(keep_cpu, dtype=torch.int64).to(DEV, non_blocking=True)
        batch.reqs = [batch.reqs[i] for i in keep_cpu]
        if not batch.reqs:
            self.running = None
            return
        batch.req_pool_indices_cpu = batch.req_pool_indices_cpu[keep_cpu]
        if batch.seq_lens_cpu is not None:
            batch.seq_lens_cpu = batch.seq_lens_cpu[keep_cpu]
        # The experimental-spec hooks: rows rebuilt from the host mirror.
        batch.req_pool_indices = batch.req_pool_indices_cpu.to(DEV, non_blocking=True)
        batch.seq_lens = None
        batch.spec_info.filter_batch(
            new_indices=keep_dev,
            new_indices_cpu=keep_cpu,
            future_indices=batch.req_pool_indices,
        )

    def _merge(self, other):
        self.census.phase = "merge"
        if self.running is None:
            self.running = other
            other.forward_mode = ForwardMode.DECODE
            other.is_extend_in_batch = False
            return
        batch = self.running
        batch.reqs = batch.reqs + other.reqs
        batch.req_pool_indices_cpu = torch.cat(
            [batch.req_pool_indices_cpu, other.req_pool_indices_cpu]
        )
        batch.seq_lens_cpu = None
        batch.req_pool_indices = batch.req_pool_indices_cpu.to(DEV, non_blocking=True)
        batch.seq_lens = None
        batch.spec_info.merge_batch(
            other.spec_info, future_indices=batch.req_pool_indices
        )

    def _free(self, req):
        self.free_rows.append(req.row)
        self.free_rows.sort()
        req.row = None

    # steps -------------------------------------------------------------------------------
    def extend(self, reqs, peer_max=0, retracted=()):
        """An extend round: this rank admits ``reqs`` (none: an idle extend)."""
        self._finish_and_retract(retracted)
        for req in reqs:
            req.row = self.free_rows.pop(0)
            req.kv.kv_committed_len = req.prompt_len + len(req.output)
            req.kv.kv_allocated_len = COLS  # pre-reserved: no allocation
        batch = self._batch(reqs, ForwardMode.EXTEND)
        if reqs:
            lens = torch.tensor(
                [r.kv.kv_committed_len for r in reqs], dtype=torch.int64
            )
            pbs = next(b for b in BUCKETS if b >= len(reqs))
            padded = torch.zeros((pbs,), dtype=torch.int64)
            padded[: len(reqs)] = lens
            batch.seq_lens = padded.to(DEV, non_blocking=True)[: len(reqs)]
            batch.seq_lens_cpu = lens
            batch.seq_lens_sum = int(lens.sum())
        else:
            # DP padding's idle extend: no rows.
            batch.seq_lens = torch.zeros((0,), dtype=torch.int64).to(DEV)
            batch.seq_lens_cpu = torch.zeros((0,), dtype=torch.int64)
            batch.seq_lens_sum = 0
        # The scheduler resolves a prefill's inputs too (spec_info None).
        self.census.phase = "resolve"
        overlap_utils.resolve_forward_inputs(batch, self.future_map)
        result = self._forward(batch, peer_max)
        self._process()
        if reqs:
            spec = result.next_draft_input
            spec.future_indices = batch.req_pool_indices
            batch.spec_info = spec
            batch.seq_lens = None  # the next resolve's (rows rebuilt on merge)
            self._merge(batch)
            self.pending = (list(reqs), result, "extend")

    def decode(self, peer_max=0, retracted=()):
        self._finish_and_retract(retracted)
        batch = self.running
        if batch is None:
            # An idle DP rank: its peers decode.
            idle = self._batch([], ForwardMode.IDLE)
            idle.spec_info = HostPaddedBlockDraftInput(
                bonus_tokens=torch.zeros((0,), dtype=torch.int64),
                new_seq_lens=torch.zeros((0,), dtype=torch.int64),
            )
            self._forward(idle, peer_max)
            self._process()
            return
        self.census.phase = "prepare"
        batch.forward_mode = ForwardMode.DECODE
        batch.spec_info.prepare_for_decode(batch)
        self.census.phase = "resolve"
        self.future_map.resolve_seq_lens_cpu(batch, stream_ordered=True)
        overlap_utils.resolve_forward_inputs(batch, self.future_map)
        future_indices = batch.req_pool_indices
        result = self._forward(batch, peer_max)
        batch.spec_info = result.next_draft_input
        batch.spec_info.future_indices = future_indices
        self._process()
        self.pending = (list(batch.reqs), result, "decode")

    def _idle_like(self, batch, **overrides):
        """mixed_step.idle_like on the test's batches: an IDLE batch with the
        container's DP sync fields (and ``overrides``)."""
        idle = self._batch([], ForwardMode.IDLE)
        idle.seq_lens = torch.zeros((0,), dtype=torch.int64).to(DEV)
        idle.seq_lens_cpu = torch.zeros((0,), dtype=torch.int64)
        idle.seq_lens_sum = 0
        idle.spec_info = HostPaddedBlockDraftInput(
            bonus_tokens=torch.zeros((0,), dtype=torch.int64),
            new_seq_lens=torch.zeros((0,), dtype=torch.int64),
        )
        for name in ("global_num_tokens", "is_extend_in_batch"):
            setattr(idle, name, getattr(batch, name))
        for name, value in overrides.items():
            setattr(idle, name, value)
        return idle

    def mixed(self, prompt_reqs, peer_prompt=0, peer_verify=0, retracted=()):
        """A MIXED step (Scheduler: the mixed prefill + verify DP step and its
        run / process paths): this rank's prompt batch (``prompt_reqs``; none: a
        verify-only rank) carrying its running batch prepared for decode (none:
        a prompt-only rank; neither: an idle container). ``peer_*``: the DP
        peer's prompt requests / verify requests from the decision gather."""
        from sglang.srt.speculative.mixed_verify import MixedVerifyPlan

        self._finish_and_retract(retracted)
        self.worker.__dict__.setdefault("_mixed_steps", 0)
        verify = self.running
        if verify is not None:
            self.census.phase = "prepare"
            verify.forward_mode = ForwardMode.DECODE
            verify.spec_info.prepare_for_decode(verify)
        prompt = None
        if prompt_reqs:
            for req in prompt_reqs:
                req.row = self.free_rows.pop(0)
                req.kv.kv_committed_len = req.prompt_len + len(req.output)
                req.kv.kv_allocated_len = COLS
            prompt = self._batch(prompt_reqs, ForwardMode.EXTEND)
            lens = torch.tensor(
                [r.kv.kv_committed_len for r in prompt_reqs], dtype=torch.int64
            )
            pbs = next(b for b in BUCKETS if b >= len(prompt_reqs))
            padded = torch.zeros((pbs,), dtype=torch.int64)
            padded[: len(prompt_reqs)] = lens
            prompt.seq_lens = padded.to(DEV, non_blocking=True)[: len(prompt_reqs)]
            prompt.seq_lens_cpu = lens
            prompt.seq_lens_sum = int(lens.sum())
        n_verify = len(verify.reqs) if verify is not None else 0
        n_prompt = len(prompt_reqs)
        assert n_verify or peer_verify, "MIXED needs a verifying rank"
        assert n_prompt or peer_prompt, "MIXED needs a prefilling rank"
        plan = MixedVerifyPlan(
            n_prompt_rows=n_prompt,
            n_verify=n_verify,
            num_verify_rows=W,
            global_prompt_rows=(n_prompt, peer_prompt),
            global_verify_bs=(n_verify, peer_verify),
        )
        if prompt is not None:
            container = prompt
            prompt.mixed_verify_batch = verify
            if verify is not None:
                verify.mixed_verify = plan
        elif verify is not None:
            container = verify
        else:
            container = self._idle_like(
                SimpleNamespace(global_num_tokens=None, is_extend_in_batch=True)
            )
        container.mixed_verify = plan
        container.global_num_tokens = [n_prompt, peer_prompt]
        container.is_extend_in_batch = True
        # Resolve: the prompt part as a prefill, the verify part as the decode
        # batch it is.
        self.census.phase = "resolve"
        if prompt is not None:
            overlap_utils.resolve_forward_inputs(prompt, self.future_map)
        if verify is not None:
            self.future_map.resolve_seq_lens_cpu(verify, stream_ordered=True)
            overlap_utils.resolve_forward_inputs(verify, self.future_map)
        fm = self.future_map
        kwargs = {}
        if container.req_pool_indices is not None:
            kwargs["on_publish"] = functools.partial(
                fm.publish, container.req_pool_indices
            )
        if prompt is not None and verify is not None:
            kwargs["on_publish_verify"] = functools.partial(
                fm.publish, verify.req_pool_indices
            )
        self.census.phase = "forward"
        with (
            patch.object(base_spec_worker, "is_host_padded", lambda info: True),
            patch.object(mixed_step, "idle_like", self._idle_like),
        ):
            result = self.worker.forward_batch_generation(container, **kwargs)
        verify_result = None
        if verify is not None:
            verify_result = result if prompt is None else result.mixed_verify_result
        # Stash: the step's payload, then the verify part's under its own rows.
        self.census.phase = "stash"
        if prompt is not None:
            fm.stash(
                prompt.req_pool_indices,
                RelayPayload.from_draft_input(result.next_draft_input),
            )
        if verify is not None:
            fm.stash(
                verify.req_pool_indices,
                RelayPayload.from_draft_input(verify_result.next_draft_input),
            )
        self._process()
        pending = []
        if prompt is not None:
            pending.append((list(prompt_reqs), result, "extend"))
        if verify is not None:
            pending.append((list(verify.reqs), verify_result, "decode"))
            verify.spec_info = verify_result.next_draft_input
            verify.spec_info.future_indices = verify.req_pool_indices
            verify.mixed_verify = None
            # The step's DP sync fields are recomputed every step (the
            # verify-only container is the running batch itself).
            verify.is_extend_in_batch = False
        if prompt is not None:
            spec = result.next_draft_input
            spec.future_indices = prompt.req_pool_indices
            prompt.spec_info = spec
            prompt.seq_lens = None
            prompt.mixed_verify = None
            prompt.mixed_verify_batch = None
            self._merge(prompt)
        self.pending = pending or None

    def _finish_and_retract(self, retracted):
        if self.running is None:
            return
        keep = [r for r in self.running.reqs if not r.finished() and r not in retracted]
        gone = [r for r in self.running.reqs if r not in keep]
        self._filter(keep)
        for req in gone:
            self._free(req)

    def snapshot(self):
        with self.census.paused():
            return (
                self.hasher.history[:POOL].clone(),
                self.kv.clone(),
            )


_HOST_SEQ_LENS = bsw._host_seq_lens


def _host_seq_lens_tpu(batch):
    """bsw._host_seq_lens as on TPU: there batch.seq_lens is a device tensor, so
    the mirror answers (on CPU its device.type check would pick the device one)."""
    if batch.seq_lens_cpu is None:
        return None
    return _HOST_SEQ_LENS(
        SimpleNamespace(
            seq_lens=torch.empty(batch.seq_lens.shape, device="meta"),
            seq_lens_cpu=batch.seq_lens_cpu,
            seq_lens_sum=batch.seq_lens_sum,
        )
    )


_FUTURE_MAP_INIT = FutureMap.__init__


def _tpu_future_map_init(self, *args, **kwargs):
    """FutureMap as the TPU platform builds it: index_copy_ stores and the
    direct-handoff fields."""
    _FUTURE_MAP_INIT(self, *args, **kwargs)
    self._use_dynamic_index = True
    self.tpu_direct_handoff = None
    self.tpu_published_seq_lens = None


@contextlib.contextmanager
def _eager_warmup():
    """base_spec_worker.eager_warmup off TPU: materialize is a no-op read."""
    yield lambda tensor: None


# --- the scripted run ------------------------------------------------------------


def _script():
    """(label, step) pairs covering the c4 cases; identical for both arms."""
    reqs = {i: _Req(i, prompt_len=40 + 9 * i, max_new=60 + 13 * i) for i in range(1, 7)}
    steps = [
        ("idle_decode_first", lambda w: w.decode(peer_max=2)),
        ("extend_first", lambda w: w.extend([reqs[1]], peer_max=1)),
        ("decode_first_miss", lambda w: w.decode(peer_max=1)),
        ("decode_hit", lambda w: w.decode(peer_max=1)),
        ("decode_hit", lambda w: w.decode(peer_max=1)),
        ("bucket_up_by_peer", lambda w: w.decode(peer_max=3)),
        ("bucket_up_hit", lambda w: w.decode(peer_max=3)),
        ("bucket_down_by_peer", lambda w: w.decode(peer_max=1)),
        ("idle_extend_peer", lambda w: w.extend([], peer_max=2)),
        ("decode_after_idle_extend", lambda w: w.decode(peer_max=1)),
        ("extend_merge", lambda w: w.extend([reqs[2], reqs[3]], peer_max=1)),
        ("decode_merge_miss", lambda w: w.decode(peer_max=1)),
        ("decode_hit", lambda w: w.decode(peer_max=2)),
        ("decode_hit", lambda w: w.decode(peer_max=2)),
        ("retract_filter_miss", lambda w: w.decode(peer_max=2, retracted=(reqs[2],))),
        ("decode_hit", lambda w: w.decode(peer_max=2)),
        ("readmit_retracted", lambda w: w.extend([reqs[2], reqs[4]], peer_max=2)),
        ("decode_readmit_miss", lambda w: w.decode(peer_max=2)),
    ]
    steps += [("decode_run", lambda w: w.decode(peer_max=2))] * 30
    steps += [
        ("retract_all", lambda w: w.decode(peer_max=3, retracted=tuple(reqs.values()))),
        ("idle_decode", lambda w: w.decode(peer_max=3)),
        ("idle_decode", lambda w: w.decode(peer_max=1)),
        (
            "readmit_after_idle",
            lambda w: w.extend([reqs[1], reqs[5], reqs[6]], peer_max=1),
        ),
        ("decode_busy_after_idle", lambda w: w.decode(peer_max=1)),
    ]
    steps += [("decode_run", lambda w: w.decode(peer_max=4))] * 60
    steps += [("drain_idle", lambda w: w.decode(peer_max=1))] * 4
    return steps


def _tp8_script():
    """(label, step) pairs of the TP8 layout (attention DP 1): every rank runs
    the whole batch, so there is no idle rank, no idle extend and no bucket
    change by a peer; bucket changes come from the batch itself (extends,
    merges, finishes, retraction and re-admission into freed pool rows)."""
    reqs = {i: _Req(i, prompt_len=40 + 9 * i, max_new=60 + 13 * i) for i in range(1, 7)}
    steps = [
        ("extend_first", lambda w: w.extend([reqs[1]])),
        ("decode_first_miss", lambda w: w.decode()),
        ("decode_hit", lambda w: w.decode()),
        ("decode_hit", lambda w: w.decode()),
        ("extend_merge", lambda w: w.extend([reqs[2], reqs[3]])),
        ("decode_merge_miss", lambda w: w.decode()),
        ("decode_hit", lambda w: w.decode()),
        ("retract_filter_miss", lambda w: w.decode(retracted=(reqs[2],))),
        ("decode_hit", lambda w: w.decode()),
        ("readmit_retracted", lambda w: w.extend([reqs[2], reqs[4]])),
        ("decode_readmit_miss", lambda w: w.decode()),
    ]
    steps += [("decode_run", lambda w: w.decode())] * 30
    steps += [
        ("extend_more", lambda w: w.extend([reqs[5], reqs[6]])),
        ("decode_bucket_up", lambda w: w.decode()),
    ]
    steps += [("decode_run", lambda w: w.decode())] * 60
    return steps


def _tp_draws(world):
    """SGLANG_TPU_SPEC_TARGET_TP_DETERMINISTIC on the world's worker as
    TpuSpecWorker.__init__ sets it up under the TP8 layout (one group of eight,
    no DP attention): the extend counter and rolling digest, the rank check on,
    and SpecTpSync with every site enabled, recording each broadcast on
    world.broadcasts."""
    w = world.worker
    world.broadcasts = []
    w._tp_target_draws = True
    w._extend_draws = 0
    w._extend_digest = torch.zeros((), dtype=torch.int64).to(DEV)
    w._fold_next_extend = False
    w._rank_check_interval = 256
    w._tp_group = SimpleNamespace(world_size=1)  # the rank check's gather: skipped
    w._tp_sync = SimpleNamespace(
        sync=lambda site, t: world.broadcasts.append(site) or t,
        enabled=lambda site: True,
    )


def _run(relay_on: bool, *, flags=None, script=None, step_start_rows=False, tp8=False):
    """One arm over ``script`` (default: the c4 script; ``tp8``: the TP8 layout's
    world with TP-deterministic draws and _tp8_script)."""
    flags = dict(C4_SET if flags is None else flags)
    flags["SGLANG_TPU_DSV41_RELAY_PAD"] = relay_on
    flags["SGLANG_TPU_DSV41_STEP_START_ROWS"] = step_start_rows
    bsw._STEP_START_ROWS_LOGGED.clear()
    relay_pad._reset_for_tests()
    with contextlib.ExitStack() as stack:
        for name, value in flags.items():
            stack.enter_context(getattr(tpu_envs, name).override(value))
        stack.enter_context(get_parallel().override(moe_ep_size=8, moe_tp_size=1))
        stack.enter_context(patch.object(overlap_utils, "_is_tpu", True))
        for name in (
            "device_accept_resolved_tpu",
            "resolve_device_accept_seq_lens_tpu",
        ):
            stack.enter_context(
                patch.object(
                    overlap_utils, name, getattr(overlap_utils_tpu, name), create=True
                )
            )
        stack.enter_context(patch.object(FutureMap, "__init__", _tpu_future_map_init))
        stack.enter_context(
            patch.object(draft_info, "max_speculative_num_draft_tokens", lambda: W)
        )
        stack.enter_context(
            patch.object(
                base_spec_worker, "max_speculative_num_draft_tokens", lambda: W
            )
        )
        stack.enter_context(
            patch.object(
                draft_info,
                "get_spec",
                lambda: SimpleNamespace(speculative_draft_window_size=None),
            )
        )
        stack.enter_context(
            patch.object(engram_host, "device_history", lambda hasher: world.owner)
        )
        stack.enter_context(
            patch(
                "sglang.srt.speculative.spec_utils.spec_need_hidden_states",
                lambda: False,
            )
        )
        stack.enter_context(patch.object(bsw, "_host_seq_lens", _host_seq_lens_tpu))
        if tp8:
            from sglang_tpu import attn_tp_runtime

            stack.enter_context(
                patch.object(attn_tp_runtime, "dsv41_tp8_layout_enabled", lambda: True)
            )
            stack.enter_context(get_parallel().override(attn_dp_rank=0))
        census = stack.enter_context(_census())
        world = _World(relay_on, census, tp8=tp8)
        if tp8:
            _tp_draws(world)
            # The extend draw's one-program ends (fused_eager.submit_pending),
            # recorded (not a launch kind: the queued ops before it are one
            # program under DEFER_AND_FUSE) with copies of what they launch.
            world.submits = []

            def submit_pending(tensors):
                with census.suppressed():
                    copies = [t.clone() for t in tensors]
                census.record("submit", "submit_pending", _sig(copies))
                world.submits.append((census.step, copies))
                return False

            stack.enter_context(
                patch.object(base_spec_worker, "submit_pending", submit_pending)
            )
        world.warmup()
        outputs = []
        default_script = _tp8_script() if tp8 else _script()
        for index, (label, step) in enumerate(script or default_script):
            census.step = (index, label)
            step(world)
            outputs.append(world.snapshot())
        census.step = (len(outputs), "flush")
        world._process()
    relay_pad._reset_for_tests()
    return world, census, outputs


# --- readouts ------------------------------------------------------------------------

_LAUNCH_KINDS = ("compiled", "kernel", "eager")


def _per_step(census):
    steps = collections.OrderedDict()
    for step, phase, kind, name, key, site in census.events:
        if step is None:
            continue
        steps.setdefault(step, []).append((phase, kind, name, key, site))
    return steps


def _launches(events):
    return [e for e in events if e[1] in _LAUNCH_KINDS]


def _is_canon_clone(event):
    """compiled_op's _canonical_tensor clone of a non-canonical argument. Whether
    an argument arrives non-canonical depends on the platform (under TPU an
    int32 [rows, 2] argument sometimes does) and on the step, not on the ops a
    flag adds or removes, so structural counts leave these out; they are checked
    separately (canon_clones)."""
    return (
        event[1] == "eager" and event[2] == "clone" and "_canonical_tensor" in event[4]
    )


def _structural(events):
    """Launches less canonicalizing clones."""
    return [e for e in _launches(events) if not _is_canon_clone(e)]


def canon_clones(events):
    return sum(1 for e in _launches(events) if _is_canon_clone(e))


def _relay_family(events):
    """The launches RELAY_PAD replaces or adds."""
    out = []
    for phase, kind, name, key, site in events:
        if kind == "compiled" and name in RELAY_FAMILY:
            out.append(name)
        elif kind == "kernel":
            out.append(name)
        elif kind == "eager" and phase in ("resolve", "forward", "publish", "stash"):
            if name in ("index_copy_", "__getitem__", "__ne__", "to", "pad"):
                out.append(f"eager:{name}@{phase}")
    return sorted(out)


@functools.cache
def _runs():
    return _run(False), _run(True)


# --- tests -----------------------------------------------------------------------------


def test_outputs_identical_with_the_c4_set():
    (off_world, _, off_snaps), (on_world, _, on_snaps) = _runs()
    assert off_world.log == on_world.log
    decode_outs = [e for e in off_world.log if e[0] == "decode_out"]
    assert len(decode_outs) > 80
    lens = {n for e in decode_outs for n in e[3]}
    assert len(lens) > 2, lens  # accept lengths vary
    for step, ((h_off, kv_off), (h_on, kv_on)) in enumerate(zip(off_snaps, on_snaps)):
        assert torch.equal(h_off, h_on), step
        assert torch.equal(kv_off, kv_on), step
    assert int(off_snaps[-1][0].abs().sum()) > 0


# --- the TP8 layout (layout 2: attention DP 1, TP-deterministic draws) ---------------
#
# One rank of the TP8 layout with the Engram device history: no DP attention, the
# prompt's first token drawn TP-deterministically (no SPEC_TARGET broadcast, the
# tokens folded into the rank-check digest), relay pad on vs off with the c4 set.


@functools.cache
def _tp8_runs():
    return _run(False, tp8=True), _run(True, tp8=True)


def test_tp8_layout_relay_outputs_identical_without_a_target_broadcast():
    """Tokens, accept lengths, Engram history, draft KV writes and verify inputs
    are identical relay on vs off at every step; neither arm broadcasts
    SPEC_TARGET (the relay's extend sync, _sync_target_tokens_at_cap, draws like
    the plain sync); both fold every extend's first tokens into the same nonzero
    digest and consume the fold flag."""
    (off_world, _, off_snaps), (on_world, _, on_snaps) = _tp8_runs()
    assert off_world.log == on_world.log
    decode_outs = [e for e in off_world.log if e[0] == "decode_out"]
    assert len(decode_outs) > 60
    assert len({n for e in decode_outs for n in e[3]}) > 2  # accept lengths vary
    for step, ((h_off, kv_off), (h_on, kv_on)) in enumerate(zip(off_snaps, on_snaps)):
        assert torch.equal(h_off, h_on), step
        assert torch.equal(kv_off, kv_on), step
    assert int(off_snaps[-1][0].abs().sum()) > 0
    from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

    target = SpecTpSyncSite.SPEC_TARGET
    assert target not in off_world.broadcasts and target not in on_world.broadcasts
    assert off_world.broadcasts == on_world.broadcasts
    off, on = off_world.worker, on_world.worker
    extends = sum(1 for e in off_world.log if e[0] == "extend_out")
    assert off._extend_draws == on._extend_draws == extends > 0
    assert int(on._extend_digest) == int(off._extend_digest) != 0
    assert not on._fold_next_extend and not off._fold_next_extend


def test_tp8_layout_extend_ends_its_draw_program_like_warmup():
    """Every busy extend ends its draw program with ONE submit, as
    _warm_tp_extend_draw ends warmup's: relay on, the cap tokens (exactly
    [cap], the carried dtype: the drawn tokens, then zeros) and the digest; relay
    off, sync_target_tokens' [tokens, digest]. The digests launched are equal."""
    (off_world, _, _), (on_world, _, _) = _tp8_runs()
    extends = [e for e in off_world.log if e[0] == "extend_out"]
    # The extends' submits (relay off, a decode's bucket miss also submits its
    # live mask: _bucket_state, a bool tensor alone).
    serve = [
        [
            w
            for w in world.submits
            if w[0] is not None and not (len(w[1]) == 1 and w[1][0].dtype == torch.bool)
        ]
        for world in (off_world, on_world)
    ]
    assert len(serve[0]) == len(serve[1]) == len(extends)
    for (step_off, off), (step_on, on), (_, rids, tokens) in zip(*serve, extends):
        assert step_off == step_on and len(off) == len(on) == 2
        cap_tokens = on[0]
        assert (
            tuple(cap_tokens.shape) == (CAP,) and cap_tokens.dtype == spec_int_dtype()
        )
        assert cap_tokens[: len(rids)].tolist() == tokens
        assert not cap_tokens[off[0].shape[0] :].any()
        assert torch.equal(off[1], on[1])


def test_tp8_layout_census_never_rises():
    """Decode steps: never a launch more relay on. Extend steps: the relay's
    scatter replaces the two live-count FutureMap stores; its only extra eager op
    is the pad of the drawn tokens to the cap rows (the plain pair sync does not
    pad at attention DP 1), queued before the draw program's submit, so it is
    part of that one program, not a launch (the test's meta-device mirror of the
    host seq lens, _host_seq_lens_tpu, is a test artifact)."""
    rises = _rises(_tp8_runs())
    (_, _, _), (_, on, _) = _tp8_runs()
    on_steps = _per_step(on)
    for step, (_, _, extra) in rises.items():
        assert "extend" in step[1] or "readmit" in step[1], (step, extra)
        assert extra == {
            ("eager", "pad"): 1,
            ("eager", "empty"): 1,
            ("compiled", "scatter_bucket_rows"): 1,
        }, (step, extra)
        events = on_steps[step]
        names = [(e[1], e[2]) for e in events]
        pad = names.index(("eager", "pad"))
        submit = names.index(("submit", "submit_pending"))
        assert pad < submit < names.index(("compiled", "scatter_bucket_rows"))
        # No eager op between the pad and the submit but the carried-dtype cast.
        between = [n for n in names[pad + 1 : submit] if n[0] == "eager"]
        assert between in ([], [("eager", "to")]), (step, between)
        counts = collections.Counter(names)
        assert counts[("eager", "index_copy_")] == 0, (step, counts)


def test_tp8_layout_serving_relay_programs_were_warmed_per_bucket():
    """Every relay-family compiled op serving runs at the TP8 layout was built by
    warmup at its bucket (decode_relay_step over the device history's commit,
    gather_bucket_rows, scatter_bucket_rows at the extend cap); relay on runs
    no live-count relay op (no eager index_copy_ / gather / mask) at any decode."""
    (_, off, _), (_, on, _) = _tp8_runs()
    for census in (off, on):
        served = collections.defaultdict(set)
        for step, phase, kind, name, key, site in census.events:
            if kind == "compiled" and phase != "warmup" and step is not None:
                served[name].add(key)
        for name in RELAY_FAMILY:
            missing = served.get(name, set()) - census.warm.get(name, set())
            assert not missing, (name, missing)
    on_steps = _per_step(on)
    buckets = set()
    for step, events in on_steps.items():
        family = _relay_family(events)
        if "extend" not in step[1] and "readmit" not in step[1]:
            assert not [f for f in family if f.startswith("eager:")], (step, family)
        for phase, kind, name, key, site in events:
            if kind == "compiled" and name == "decode_relay_step":
                buckets.add(key)
    # Buckets 1, 2 and 4 reached (the c4 world's batch buckets up to 4 requests).
    assert len(buckets) >= 3, buckets
    on_ops = {e[3] for e in on.events if e[2] == "compiled" and e[0] is not None}
    assert {"decode_relay_step", "gather_bucket_rows", "scatter_bucket_rows"} <= on_ops


# The per-bucket step ops whose first serving launch must not be the executable's
# first execute (base_spec_worker._warm_execute).
STEP_OPS = (
    "select_verify_rows_packed",
    "select_verify_rows",
    "select_step_rows_packed",
    "build_verify_tokens",
    "pad_state_rows",
    "live_result_rows",
    "draft_ring_rows",
    "gather_bucket_rows",
    "scatter_bucket_rows",
    "decode_relay_step",
)


def _executed(census, *, warmup: bool) -> dict:
    """{op: keys} of the compiled-op launches (executes, not precompiles) in the
    warmup phase or in serving."""
    out = collections.defaultdict(set)
    for step, phase, kind, name, key, site in census.events:
        if kind != "compiled":
            continue
        if warmup and phase == "warmup" and step is None:
            out[name].add(key)
        elif not warmup and phase != "warmup" and step is not None:
            out[name].add(key)
    return out


def test_tp8_layout_warmup_executes_every_served_step_op_key():
    """The TP8 layout (warmup always executes the step ops there):
    every step op key serving launches, relay on and off, was executed (not only
    compiled) at warmup on the same input forms, so no serving launch is an
    executable's first execute (a phase-start stall)."""
    for _, census, _ in _tp8_runs():
        warm, served = _executed(census, warmup=True), _executed(census, warmup=False)
        checked = 0
        for name in STEP_OPS:
            missing = served.get(name, set()) - warm.get(name, set())
            assert not missing, (name, missing)
            checked += len(served.get(name, ()))
        assert checked >= 6, served.keys()
    on = _tp8_runs()[1][1]
    assert {"decode_relay_step", "gather_bucket_rows", "scatter_bucket_rows"} <= set(
        _executed(on, warmup=True)
    )


def test_warmup_execute_is_off_outside_the_tp8_layout():
    """DP8: the step-op warmups only compile (the verify-rows op is executed by
    the existing accept warmup chain either way)."""
    (_, off, _), (_, on, _) = _runs()
    compile_only = set(STEP_OPS) - {"select_verify_rows_packed"}
    for census in (off, on):
        warm = _executed(census, warmup=True)
        assert not any(warm.get(name) for name in compile_only), dict(warm)


def _rises(runs=None):
    (_, off, _), (_, on, _) = runs or _runs()
    off_steps, on_steps = _per_step(off), _per_step(on)
    assert list(off_steps) == list(on_steps)
    rises = {}
    for step in off_steps:
        lo, ln = _launches(off_steps[step]), _launches(on_steps[step])
        if len(ln) > len(lo):
            extra = collections.Counter(e[1:3] for e in ln) - collections.Counter(
                e[1:3] for e in lo
            )
            rises[step] = (len(lo), len(ln), dict(extra))
    return rises


def test_launch_census_never_rises():
    """Every step, idle extend (no prompts on this rank, a peer prefills) included."""
    rises = _rises()
    assert not rises, rises
    (_, off, _), (_, on, _) = _runs()
    off_steps, on_steps = _per_step(off), _per_step(on)
    idle_extends = [s for s in off_steps if s[1] == "idle_extend_peer"]
    assert idle_extends
    for step in idle_extends:
        assert len(_launches(on_steps[step])) == len(_launches(off_steps[step]))


def test_busy_steady_relay_family_4_to_1_and_idle_minus_2():
    """Every decode step's relay-family launches: busy hit, busy miss (first
    step after an extend, merge, filter, retraction, a peer's bucket change)
    and idle rank."""
    (_, off, _), (_, on, _) = _runs()
    off_steps, on_steps = _per_step(off), _per_step(on)
    steady = [
        "commit_inputs_int32",
        "eager:__getitem__@resolve",
        "eager:__getitem__@resolve",
        "eager:index_copy_@forward",
        "eager:index_copy_@stash",
        "engram_commit",
    ]
    expected = {
        "hit": (steady, ["decode_relay_step"]),
        "miss": (
            sorted(steady + ["pad_state_rows"]),
            ["decode_relay_step", "gather_bucket_rows"],
        ),
        "idle": (["commit_inputs_int32", "engram_commit"], []),
    }
    seen = collections.Counter()
    for step in off_steps:
        if "extend" in step[1] or "readmit" in step[1]:
            continue
        f_off, f_on = _relay_family(off_steps[step]), _relay_family(on_steps[step])
        kind = next(k for k, (want, _) in expected.items() if f_off == want)
        assert f_on == expected[kind][1], (step, kind, f_on)
        seen[kind] += 1
    assert seen["hit"] > 50 and seen["miss"] >= 8 and seen["idle"] >= 5, seen


def test_no_new_relay_family_specializations_after_warmup():
    (_, off, _), (_, on, _) = _runs()
    for census in (off, on):
        served = collections.defaultdict(set)
        for step, phase, kind, name, key, site in census.events:
            if kind == "compiled" and phase != "warmup" and step is not None:
                served[name].add(key)
        for name in RELAY_FAMILY:
            missing = served.get(name, set()) - census.warm.get(name, set())
            assert not missing, (name, missing)
    on_ops = {e[3] for e in on.events if e[2] == "compiled" and e[0] is not None}
    assert {"decode_relay_step", "gather_bucket_rows", "scatter_bucket_rows"} <= on_ops


# --- RELAY_PAD + STEP_START_ROWS together ---------------------------------------
#
# Both edit TpuBlockSpecWorker.commit / step: the step-start op builds the verify
# rows, the draft block inputs and commit's draft ring rows from the bucket state
# that RELAY_PAD's gather (or cached bucket) provides, and commit then runs the
# relay step. Arms: the c4 set with both flags on vs both off.

STEP_START_OPS = ("select_step_rows_packed",)
REPLACED_BY_STEP_START = (
    "select_verify_rows_packed",
    "build_draft_block_inputs",
    "draft_ring_rows",
)


@functools.cache
def _joint_runs():
    return _run(False), _run(True, step_start_rows=True)


def test_joint_outputs_identical():
    """Tokens, accept lengths, Engram history, KV writes, verify inputs, draft
    block inputs and draft ring rows: identical at every step."""
    (off_world, _, off_snaps), (on_world, _, on_snaps) = _joint_runs()
    kinds = collections.Counter(e[0] for e in off_world.log)
    assert kinds["draft_in"] > 100 and kinds["draft_kv_rows"] > 100, kinds
    assert kinds["decode_out"] > 80 and kinds["verify_in"] > 100, kinds
    assert off_world.log == on_world.log
    for step, ((h_off, kv_off), (h_on, kv_on)) in enumerate(zip(off_snaps, on_snaps)):
        assert torch.equal(h_off, h_on), step
        assert torch.equal(kv_off, kv_on), step


def test_joint_census_never_rises():
    rises = _rises(_joint_runs())
    assert not rises, rises


def _joint_cycle_counts():
    """Launches per decode step by kind of step, both arms."""
    (_, off, _), (_, on, _) = _joint_runs()
    off_steps, on_steps = _per_step(off), _per_step(on)
    out = collections.defaultdict(list)
    for step in off_steps:
        if "extend" in step[1] or "readmit" in step[1]:
            kind = "idle_extend" if step[1] == "idle_extend_peer" else "extend"
        else:
            fam = _relay_family(off_steps[step])
            if fam == ["commit_inputs_int32", "engram_commit"]:
                kind = "idle"
            elif "pad_state_rows" in fam:
                kind = "busy_miss"
            else:
                kind = "busy_hit"
        out[kind].append(
            (
                len(_structural(off_steps[step])),
                len(_structural(on_steps[step])),
                step,
            )
        )
    return out


def test_joint_busy_and_cached_idle_cycles():
    """Busy hit: relay family 6 -> 1 and step-start 3 -> 1 (-7 ops). Steady
    cached idle: the Engram commit inputs + kernel (relay) and the draft block
    inputs + ring rows (step-start, cached with the idle rows) are gone (-4)."""
    (_, _, _), (_, on, _) = _joint_runs()
    on_steps = _per_step(on)
    counts = _joint_cycle_counts()
    assert len(counts["busy_hit"]) > 50
    (_, off, _) = _joint_runs()[0]
    off_steps = _per_step(off)
    for off_n, on_n, step in counts["busy_hit"]:
        assert on_n == off_n - 7, (step, off_n, on_n)
        # Canonicalizing clones (platform-dependent, 0 on CPU) are bounded by
        # the clone-taking compiled ops each arm launches.
        for steps in (off_steps, on_steps):
            ev = _launches(steps[step])
            assert canon_clones(ev) <= sum(1 for e in ev if e[1] == "compiled"), step
    cached = [
        c
        for c in counts["idle"]
        if not any(e[2] == "select_step_rows_packed" for e in on_steps[c[2]])
    ]
    assert len(cached) >= 20
    for off_n, on_n, step in cached:
        assert on_n == off_n - 4, (step, off_n, on_n)


def test_joint_no_new_specializations_after_warmup():
    (_, off, _), (_, on, _) = _joint_runs()
    for census, names in (
        (off, RELAY_FAMILY),
        (on, RELAY_FAMILY + STEP_START_OPS),
    ):
        served = collections.defaultdict(set)
        for step, phase, kind, name, key, site in census.events:
            if kind == "compiled" and phase != "warmup" and step is not None:
                served[name].add(key)
        for name in names:
            missing = served.get(name, set()) - census.warm.get(name, set())
            assert not missing, (name, missing)
    on_served = {e[3] for e in on.events if e[2] == "compiled" and e[0] is not None}
    assert {
        "select_step_rows_packed",
        "decode_relay_step",
        "gather_bucket_rows",
    } <= on_served
    # The step-start op replaces these three on every serving step.
    assert not on_served & set(REPLACED_BY_STEP_START), on_served


# --- SGLANG_TPU_SPEC_FRESH_RELAY_ROWS (relay pad off, DP8 c128/c256) -------------------
#
# DP8 c256 (relay pad off, --enable-mixed-chunk)
# compiled tt_jit_index_copy_as_strided while serving: one parameter of int64[16] or
# int64[24] (the step bucket), at aten.index_copy_((65,), 0, (k,), (k,)) in
# FutureMap._store <- stash, k = 4, 6, 8, 13: the eager store materializing a [:k]
# view of the [padded_bs] bonus tokens (_pack_decode_result) at a bucket a DP peer
# enlarged past the rank's own (pad_bs(k) < padded_bs). Warmup builds that view
# program only at the rank's own bucket (the to_copy_as_strided family). Which flush
# materializes the view on its own (vs fusing it into the store) is TorchTPU
# scheduling the CPU census cannot model, so these tests pin the input form instead:
# with the flag no publish / stash ever receives a view, and every store input form
# and live_relay_rows key served was built by the warmup.

# A c256 shape: a rank's own bucket below the bucket its DP peers set.
FRESH_BUCKETS = (1, 2, 4, 8, 16, 24)
FRESH_POOL = 33
FRESH_CAP = 24

# The DSV4.1 DP8 c256 recipe's switches on this path (relay pad off, STEP_START_ROWS).
C256_SET = {
    name: value
    for name, value in C4_SET.items()
    if name
    not in (
        "SGLANG_TPU_DSV41_PACKED_RESULT_D2H",
        "SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY",
    )
}


def _fresh_script():
    """(label, step) pairs reaching (live, bucket) pairs like the diagnostic's:
    (6, 16) and (13, 24) (peer-enlarged), (19, 24), then every live count 1..8
    under a bucket-16 peer; extends, merges, retraction, bucket moves by a peer."""
    reqs = {
        i: _Req(i, prompt_len=30 + 7 * i, max_new=400 + 11 * i) for i in range(1, 20)
    }

    def retract(*ids):
        return tuple(reqs[i] for i in ids)

    steps = [
        ("extend_6", lambda w: w.extend([reqs[i] for i in range(1, 7)], peer_max=6)),
        ("decode_6_at_16", lambda w: w.decode(peer_max=12)),
        ("decode_6_at_16_hit", lambda w: w.decode(peer_max=12)),
        ("bucket_24_by_peer", lambda w: w.decode(peer_max=20)),
        ("bucket_8_own", lambda w: w.decode(peer_max=1)),
        ("extend_merge_4", lambda w: w.extend([reqs[i] for i in range(7, 11)], 9)),
        ("decode_10_at_24", lambda w: w.decode(peer_max=20)),
        ("extend_merge_4b", lambda w: w.extend([reqs[i] for i in range(11, 15)], 9)),
        ("extend_merge_5", lambda w: w.extend([reqs[i] for i in range(15, 20)], 9)),
        ("decode_19_at_24", lambda w: w.decode(peer_max=19)),
        ("decode_19_hit", lambda w: w.decode(peer_max=19)),
        ("filter_13_at_24", lambda w: w.decode(20, retracted=retract(*range(14, 20)))),
        ("decode_13_hit", lambda w: w.decode(peer_max=20)),
        ("bucket_16_by_peer", lambda w: w.decode(peer_max=13)),
        ("decode_13_own", lambda w: w.decode(peer_max=1)),
        ("filter_8_at_16", lambda w: w.decode(12, retracted=retract(*range(9, 14)))),
    ]
    for live in range(7, 0, -1):
        steps.append(
            (
                f"filter_{live}_at_16",
                functools.partial(
                    lambda w, gone: w.decode(16, retracted=retract(gone)), gone=live + 1
                ),
            )
        )
        steps.append((f"decode_{live}_hit", lambda w: w.decode(peer_max=16)))
    steps += [("decode_run", lambda w: w.decode(peer_max=16))] * 4
    return steps


def _form(t: torch.Tensor) -> tuple:
    """A store input's form: an own buffer, or a view (base shape, offset, shape)."""
    if t._base is not None or t.storage_offset() != 0 or not t.is_contiguous():
        base = t._base if t._base is not None else t
        return ("view", tuple(base.shape), t.storage_offset(), tuple(t.shape), t.dtype)
    return ("own", tuple(t.shape), t.dtype)


_STORE = FutureMap._store


def _fresh_run(fresh: bool, *, int32: bool = False):
    """The c256 path (relay pad off) over _fresh_script, recording every FutureMap
    store: (step, phase, buffer, index form, value form, values)."""
    stores = []
    holder = {}

    def store(self, buf, indices, values):
        census = holder.get("census")
        role = (
            "seq_lens"
            if buf is self.new_seq_lens_buf
            else "tokens"
            if buf is self.output_tokens_buf
            else "other"
        )
        if census is not None:
            with census.paused():
                stores.append(
                    (
                        census.step,
                        census.phase,
                        role,
                        _form(indices),
                        _form(values),
                        indices.tolist(),
                        values.tolist(),
                    )
                )
        return _STORE(self, buf, indices, values)

    def entry(role, real):
        # The value as the scheduler hands it to publish / stash, before their
        # cast to the buffer dtype (EAGER_INT32_INPUTS casts there, eagerly).
        def call(self, future_indices, value, *args, **kwargs):
            census = holder.get("census")
            tensor = value if role == "seq_lens" else value.bonus_tokens
            if census is not None and future_indices.shape[0] > 0:
                stores.append(
                    (census.step, f"{census.phase}:entry", role, None, _form(tensor))
                )
            return real(self, future_indices, value, *args, **kwargs)

        return call

    real_census = _census

    @contextlib.contextmanager
    def recording_census():
        with real_census() as census:
            holder["census"] = census
            yield census

    flags = dict(C256_SET)
    flags["SGLANG_TPU_SPEC_FRESH_RELAY_ROWS"] = fresh
    flags["SGLANG_TPU_DSV41_EAGER_INT32_INPUTS"] = int32
    module = sys.modules[__name__]
    with (
        patch.object(module, "BUCKETS", FRESH_BUCKETS),
        patch.object(module, "POOL", FRESH_POOL),
        patch.object(module, "CAP", FRESH_CAP),
        patch.object(_Hasher, "pad_row", FRESH_POOL),
        patch.object(module, "_census", recording_census),
        patch.object(FutureMap, "_store", store),
        patch.object(FutureMap, "publish", entry("seq_lens", FutureMap.publish)),
        patch.object(FutureMap, "stash", entry("tokens", FutureMap.stash)),
    ):
        world, census, outputs = _run(
            False, flags=flags, script=_fresh_script(), step_start_rows=True
        )
    return world, census, outputs, stores


@functools.cache
def _fresh_runs(int32: bool = False):
    return _fresh_run(False, int32=int32), _fresh_run(True, int32=int32)


def _serving(stores, *, entries=False):
    return [
        s
        for s in stores
        if s[0] is not None
        and not s[1].startswith("warmup")
        and s[1].endswith(":entry") == entries
    ]


def _view_entry_forms(stores):
    return {
        (s[2], s[4][1], s[4][3])
        for s in _serving(stores, entries=True)
        if s[4][0] == "view"
    }


@pytest.mark.parametrize("int32", [False, True])
def test_fresh_relay_rows_hand_no_view_to_a_futuremap_store(int32):
    (_, _, _, off), (_, _, _, on) = _fresh_runs(int32)
    # Off: the diagnostic's forms, [:k] views of a peer-enlarged [padded_bs]
    # (int64: straight into the store's index_copy_; int32: into its cast).
    off_views = _view_entry_forms(off)
    pairs = [(6, 16), (13, 24), (10, 24), (19, 24), *((k, 16) for k in range(1, 9))]
    for k, bucket in pairs:
        assert ("tokens", (bucket,), (k,)) in off_views, (k, bucket, off_views)
        assert ("seq_lens", (bucket,), (k,)) in off_views, (k, bucket, off_views)
    # On: every decode step's publish / stash value (and index) is an own buffer.
    # (An extend publishes batch.seq_lens, a [:bs] view of the batch padding at
    # the rank's own bucket: unchanged, as the warmup's extend relays build it.)
    decode = [s for s in _serving(on) if not s[0][1].startswith("extend")]
    entries = [
        s for s in _serving(on, entries=True) if not s[0][1].startswith("extend")
    ]
    assert len(decode) > 50 and len(entries) == len(decode)
    bad = [s[:5] for s in decode if s[3][0] != "own" or s[4][0] != "own"]
    bad += [s[:5] for s in entries if s[4][0] != "own"]
    assert not bad, bad[:5]


@pytest.mark.parametrize("int32", [False, True])
def test_fresh_relay_rows_served_store_forms_and_ops_were_warmed(int32):
    (_, _, _, _), (_, census, _, stores) = _fresh_runs(int32)
    # The decode steps' stores (the extend's are not this flag's).
    warm = {s[2:5] for s in stores if s[1] in ("warmup", "warmup:entry")}
    served = {
        s[2:5]
        for s in _serving(stores) + _serving(stores, entries=True)
        if not s[0][1].startswith("extend")
    }
    assert served and not served - warm, sorted(served - warm, key=repr)
    keys = collections.defaultdict(set)
    for step, phase, kind, name, key, site in census.events:
        if kind == "compiled" and phase != "warmup" and step is not None:
            keys[name].add(key)
    assert keys["live_relay_rows"], dict(keys)
    assert "live_result_rows" not in keys
    for name in ("live_relay_rows", "pad_state_rows"):
        missing = keys[name] - census.warm[name]
        assert not missing, (name, missing)


@pytest.mark.parametrize("int32", [False, True])
def test_fresh_relay_rows_same_values_and_launches(int32):
    (w_off, c_off, snaps_off, s_off), (w_on, c_on, snaps_on, s_on) = _fresh_runs(int32)
    assert w_off.log == w_on.log
    lives = {len(e[1]) for e in w_off.log if e[0] == "decode_out"}
    assert {*range(1, 9), 10, 13, 19} <= lives, lives
    for step, ((h0, kv0), (h1, kv1)) in enumerate(zip(snaps_off, snaps_on)):
        assert torch.equal(h0, h1), step
        assert torch.equal(kv0, kv1), step
    # The same stores, in order, with the same rows and values.
    assert [(s[0], s[1], s[2], s[5], s[6]) for s in _serving(s_off)] == [
        (s[0], s[1], s[2], s[5], s[6]) for s in _serving(s_on)
    ]
    # One live rows program for another: no step launches more.
    per_off, per_on = _per_step(c_off), _per_step(c_on)
    assert per_off.keys() == per_on.keys()
    for step in per_off:
        n_off = len(_launches(per_off[step]))
        n_on = len(_launches(per_on[step]))
        assert n_on == n_off, (step, n_off, n_on)
    # No eager op key the flag-off arm or the warmup never ran.
    eager = lambda c: {  # noqa: E731
        (name, key)
        for step, phase, kind, name, key, site in c.events
        if kind == "eager" and step is not None and phase != "warmup"
    }
    new = eager(c_on) - eager(c_off) - {(n, k) for n, k in c_on.eager_warm}
    assert not new, sorted(new, key=repr)


def test_fresh_relay_rows_off_arm_and_ignored_with_relay_pad():
    (_, c_off, _, _), _ = _fresh_runs(False)
    served = {e[3] for e in c_off.events if e[2] == "compiled" and e[0] is not None}
    assert "live_relay_rows" not in served and "live_result_rows" in served
    flags = dict(C4_SET)
    flags["SGLANG_TPU_SPEC_FRESH_RELAY_ROWS"] = True
    world, census, _ = _run(True, flags=flags)
    assert not world.worker._fresh_relay_rows
    assert "live_relay_rows" not in {e[3] for e in census.events if e[2] == "compiled"}


# --- SGLANG_TPU_DSV41_RELAY_PAD_MIXED (c128 / c256: mixed prefill + verify steps) ----
#
# The relay pad serving MIXED steps (base_spec_worker._forward_mixed: verify half,
# then prompt half): a rank holding both halves, a verify-only rank, a prompt-only
# rank and an idle rank, between plain decodes and extends; relay pad (+ the flag)
# on vs off.

MIXED_KINDS = ("mixed_both", "mixed_verify_only", "mixed_prompt_only", "mixed_idle")


def _mixed_script():
    reqs = {i: _Req(i, prompt_len=36 + 7 * i, max_new=70 + 9 * i) for i in range(1, 11)}

    def gone(*ids):
        return tuple(reqs[i] for i in ids)

    steps = [
        ("extend_first", lambda w: w.extend([reqs[1]], peer_max=1)),
        ("decode", lambda w: w.decode(peer_max=1)),
        ("decode", lambda w: w.decode(peer_max=1)),
        ("mixed_both", lambda w: w.mixed([reqs[2]], peer_prompt=1, peer_verify=1)),
        ("decode_after_mixed", lambda w: w.decode(peer_max=2)),
        ("decode", lambda w: w.decode(peer_max=2)),
        ("mixed_verify_only", lambda w: w.mixed([], peer_prompt=2, peer_verify=1)),
        ("decode_after_mixed", lambda w: w.decode(peer_max=2)),
        ("mixed_both", lambda w: w.mixed([reqs[3], reqs[4]], 1, peer_verify=3)),
        ("mixed_both", lambda w: w.mixed([reqs[5]], peer_prompt=2, peer_verify=5)),
        ("decode_after_mixed", lambda w: w.decode(peer_max=3)),
    ]
    steps += [("decode", lambda w: w.decode(peer_max=3))] * 8
    steps += [
        ("retract_all", lambda w: w.decode(peer_max=3, retracted=gone(*range(1, 6)))),
        ("mixed_prompt_only", lambda w: w.mixed([reqs[6]], 1, peer_verify=2)),
        ("decode_after_mixed", lambda w: w.decode(peer_max=2)),
        ("decode", lambda w: w.decode(peer_max=2)),
        ("retract_all", lambda w: w.decode(peer_max=2, retracted=gone(6))),
        ("mixed_idle", lambda w: w.mixed([], peer_prompt=1, peer_verify=2)),
        ("idle_decode", lambda w: w.decode(peer_max=2)),
        ("extend", lambda w: w.extend([reqs[7], reqs[8]], peer_max=1)),
        ("decode", lambda w: w.decode(peer_max=1)),
        ("mixed_both", lambda w: w.mixed([reqs[9], reqs[10]], 1, peer_verify=1)),
        ("decode_after_mixed", lambda w: w.decode(peer_max=1)),
        ("mixed_verify_only", lambda w: w.mixed([], peer_prompt=3, peer_verify=8)),
        ("decode_after_mixed", lambda w: w.decode(peer_max=1)),
    ]
    steps += [("decode", lambda w: w.decode(peer_max=2))] * 40
    return steps


def relay_pad_mixed_on():
    """The flag on (for harnesses that build their own flag set)."""
    return tpu_envs.SGLANG_TPU_DSV41_RELAY_PAD_MIXED.override(True)


def _mixed_flags(relay_on):
    flags = dict(C4_SET)
    flags["SGLANG_TPU_DSV41_RELAY_PAD_MIXED"] = relay_on
    return flags


@functools.cache
def _mixed_runs():
    return (
        _run(False, flags=_mixed_flags(False), script=_mixed_script()),
        _run(True, flags=_mixed_flags(True), script=_mixed_script()),
    )


def test_mixed_steps_outputs_identical():
    """Tokens, accept lengths, verify / draft inputs, draft KV and the Engram
    history identical relay on vs off after every step, MIXED steps of every
    rank kind included; both arms ran every MIXED step through _forward_mixed."""
    (off_world, _, off_snaps), (on_world, _, on_snaps) = _mixed_runs()
    assert off_world.log == on_world.log
    kinds = collections.Counter(e[0] for e in off_world.log)
    assert kinds["decode_out"] > 50 and kinds["extend_out"] >= 7, kinds
    n_mixed = sum(1 for label, _ in _mixed_script() if label in MIXED_KINDS)
    assert off_world.worker._mixed_steps == on_world.worker._mixed_steps == n_mixed
    for step, ((h_off, kv_off), (h_on, kv_on)) in enumerate(zip(off_snaps, on_snaps)):
        assert torch.equal(h_off, h_on), step
        assert torch.equal(kv_off, kv_on), step
    assert int(off_snaps[-1][0].abs().sum()) > 0


def test_mixed_steps_relay_family():
    """MIXED steps: relay pad off, each half's live-count stores (publish in the
    forward, stash); on, none: the verify half relays in its compiled decode
    step and the prompt half in its compiled extend scatter (after the eager pad
    + cast of its drawn tokens to the cap, as every relay-pad extend). No step
    launches more relay pad on."""
    (_, off, _), (_, on, _) = _mixed_runs()
    off_steps, on_steps = _per_step(off), _per_step(on)
    rises = _rises(_mixed_runs())
    assert not rises, rises
    seen = collections.Counter()
    for step in off_steps:
        if step[1] not in MIXED_KINDS:
            continue
        f_off, f_on = _relay_family(off_steps[step]), _relay_family(on_steps[step])
        stores_off = [f for f in f_off if f.startswith("eager:index_copy_")]
        eager_on = [f for f in f_on if f.startswith("eager:")]
        # The prompt half's relay extend pads its drawn tokens to the cap (an
        # idle prompt half too) and casts them when it has prompts, as every
        # relay-pad extend; no FutureMap store or gather.
        allowed = ["eager:pad@forward"]
        if step[1] in ("mixed_both", "mixed_prompt_only"):
            allowed.append("eager:to@forward")
        assert eager_on == allowed, (step, f_on)
        if step[1] != "mixed_idle":
            assert stores_off, (step, f_off)
        if step[1] in ("mixed_both", "mixed_verify_only"):
            assert "decode_relay_step" in f_on, (step, f_on)
        if step[1] in ("mixed_both", "mixed_prompt_only"):
            assert "scatter_bucket_rows" in f_on, (step, f_on)
        seen[step[1]] += 1
    assert set(seen) == set(MIXED_KINDS), seen


def test_mixed_steps_resolve_stays_deferred():
    """Relay pad on, every resolve (the first decode after a MIXED step and its
    merge included) is deferred to the worker (defers_resolve): never an eager
    FutureMap gather; a decode after a MIXED step takes the compiled bucket
    gather on a composition change (relay pad off: the pad_state_rows miss)."""
    (_, off, _), (_, on, _) = _mixed_runs()
    off_steps, on_steps = _per_step(off), _per_step(on)
    after = 0
    for step in on_steps:
        family = _relay_family(on_steps[step])
        assert not [f for f in family if f.endswith("@resolve")], (step, family)
        if step[1] == "decode_after_mixed":
            after += 1
            if "pad_state_rows" in _relay_family(off_steps[step]):
                assert "gather_bucket_rows" in family, (step, family)
    assert after >= 5, after


def test_mixed_steps_no_new_specializations_after_warmup():
    (_, off, _), (_, on, _) = _mixed_runs()
    for census in (off, on):
        served = collections.defaultdict(set)
        for step, phase, kind, name, key, site in census.events:
            if kind == "compiled" and phase != "warmup" and step is not None:
                served[name].add(key)
        for name in RELAY_FAMILY:
            missing = served.get(name, set()) - census.warm.get(name, set())
            assert not missing, (name, missing)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
