"""SGLANG_TPU_DSV41_LAUNCH_PREP_CUT: graph precompile replays the prep serving runs.

The REAL prep runs here (DecoderTpuCompilePolicy._run_one into its compiled
forward, the compiled-forward shim's padding, DeepseekV4's
prepare_forward_batch, the spec worker's sample hook and sampling warmup) under
a dispatch mode that models TorchTPU's deferred eager mode on the meta device
(the stand-in TPU): an op with a meta result is deferred, an upload is a buffer,
and a launch takes the deferred queue as pinned TorchTPU does (_DeferredTrace).
The tests compare the programs warmup and serving launch at each cut.

This CPU model only approximates pinned TorchTPU's queue. It checks the wiring
(which cut fires where, over which input forms) and catches regressions (each
fix's test fails without it), but it does NOT prove that warmup and serving
compile the same programs: the TPU post-warm compile census is the gate.

Serving's side runs the steps the spec worker and ModelRunner run before the
prep, in their order (the bucket-built verify batch of _build_verify_batch:
set_dp_attention_metadata, set_live_verify_rows; ModelRunner's local count).
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import types
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from sglang.srt.environ import envs as srt_envs
from sglang.srt.layers.dp_attention import DpPaddingMode
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu import fused_eager
from sglang_tpu.compilation import compiled_forward_shim as shim
from sglang_tpu.compilation import decoder_compile_policy as dcp
from sglang_tpu.compilation.bucketer import Bucketer
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.hooks.fused_ep_live_rows import lower_local_count
from sglang_tpu.models.deepseek_v41 import compile_policy

register_tpu_ci(est_time=20, suite="stage-a-test-tpu-unit", chips=1)

_TPU = torch.device("meta")
_VOCAB, _HIDDEN, _PAD_ID = 64, 8, 3
_DP = 8
# DSpark verify width (j-c2a824ba: verify buckets 6 .. 384).
_WIDTH = 6
# c4-like and c256-like decode batch buckets per DP rank (largest: 64 rows).
_BS_BUCKETS = (1, 2, 4, 8, 16, 32, 64)
_TOKEN_BUCKETS = (64, 128, 256, 512, 1024, 2048)


class _Stop(Exception):
    """Raised by the stand-in compiled forward: the prep and its cut are over."""


@dataclasses.dataclass(eq=False)
class _Op:
    index: int
    name: str
    inputs: tuple
    outputs: tuple
    launched: bool = False
    storages: tuple = ()


# Factory fills TorchTPU keeps as deferred constants (never queued on their own).
_CONSTANT_OPS = frozenset(
    {
        "zeros",
        "ones",
        "full",
        "empty",
        "empty_strided",
        "scalar_tensor",
        "zeros_like",
        "ones_like",
        "full_like",
        "empty_like",
        "new_zeros",
        "new_ones",
        "new_full",
        "new_empty",
    }
)


def _storage(t: torch.Tensor) -> int:
    return t.untyped_storage()._cdata


class _DeferredTrace(TorchDispatchMode):
    """An approximation of TorchTPU's deferred eager mode on the meta device (see
    the module doc: it checks wiring, it does not prove program equality).

    State is per storage, as TorchTPU's: a view reads its base's state (a view of a
    buffer is not pending), an in-place write (a slice write included) makes the
    storage's latest value a new deferred op over its previous one, and an
    upload makes it a buffer. A Scalar argument is a program parameter; int
    arguments (dims, sizes, pads) are part of the program."""

    def __init__(self):
        super().__init__()
        self.ops: list[_Op] = []
        self._producer: dict[int, _Op] = {}
        # Weak references to every device tensor, by storage: an op whose storage
        # nothing references any more is dropped, never launched (TorchTPU frees a
        # deferred node with its last tensor).
        self._refs: dict[int, list[weakref.ref]] = {}
        self.programs: list[list[tuple]] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        described = self._describe(func, args, kwargs)
        out = func(*args, **kwargs)
        outs = [t for t in tree_leaves(out) if isinstance(t, torch.Tensor)]
        if not any(t.device == _TPU for t in outs):
            return out
        for t in outs:
            key = _storage(t)
            self._refs.setdefault(key, []).append(
                weakref.ref(t, lambda ref, key=key: self._release(key))
            )
        schema = func._schema
        aliases = [r.alias_info for r in schema.returns]
        if func.overloadpacket in (
            torch.ops.aten._to_copy,
            torch.ops.aten.copy_,
        ) and any(
            isinstance(t, torch.Tensor) and t.device.type == "cpu"
            for t in tree_leaves((args, kwargs))
        ):
            # An upload: a buffer once queued, not a program.
            for t in outs:
                self._producer.pop(_storage(t), None)
            return out
        if aliases and all(a is not None and not a.is_write for a in aliases):
            # A view: its storage's state is its base's.
            return out
        op = _Op(
            index=len(self.ops),
            name=func.overloadpacket.__name__,
            inputs=described,
            outputs=tuple((tuple(t.shape), t.dtype) for t in outs),
        )
        self.ops.append(op)
        op.storages = tuple(_storage(t) for t in outs)
        for t in outs:
            self._producer[_storage(t)] = op
        return out

    def _describe(self, func, args, kwargs) -> tuple:
        values = []
        for i, arg in enumerate(func._schema.arguments):
            if arg.kwarg_only or i >= len(args):
                if arg.name not in kwargs:
                    continue
                value = kwargs[arg.name]
            else:
                value = args[i]
            kind = str(arg.type)
            for leaf in tree_leaves(value):
                # A number in a number / Tensor slot is a lifted parameter; an
                # int in an int slot (a dim, size or pad) shapes the program.
                values.append(self._input(leaf, scalar="int" not in kind))
        return tuple(values)

    def _input(self, x, *, scalar: bool):
        if isinstance(x, torch.Tensor):
            if x.device.type == "cpu":
                return ("host", tuple(x.shape), x.dtype)
            view = (tuple(x.shape), x.stride(), x.storage_offset(), x.dtype)
            op = self._producer.get(_storage(x))
            if op is not None and not op.launched:
                return ("op", op, *view)
            return ("buffer", _storage(x), *view)
        if isinstance(x, (bool, int, float)):
            # A Scalar is a program parameter (the served HLO's s64[] args).
            return ("scalar", type(x).__name__) if scalar else ("int", x)
        return ("const", repr(x))

    def _release(self, key: int) -> None:
        """A storage's last traced tensor died: forget it, so a new storage that
        reuses its address starts clean."""
        refs = self._refs.get(key, ())
        if all(ref() is None for ref in refs):
            self._refs.pop(key, None)
            self._producer.pop(key, None)

    def _live(self, op: _Op) -> bool:
        """Whether a tensor still references the storage op last wrote."""
        return any(
            self._producer.get(key) is op
            and any(ref() is not None for ref in self._refs.get(key, ()))
            for key in op.storages
        )

    def is_pending(self, t) -> bool:
        if not isinstance(t, torch.Tensor) or t.device != _TPU:
            return False
        op = self._producer.get(_storage(t))
        return op is not None and not op.launched

    def flush(self) -> list[tuple] | None:
        """A compiled execute's materialization: every pending op as one program."""
        return self.launch(None)

    def launch(self, tensors) -> list[tuple] | None:
        """Launch the deferred program of ``tensors`` (None: of every pending op);
        its normalized ops."""
        if tensors is None:
            roots = [op for op in self.ops if not op.launched]
        else:
            roots = [self._producer[_storage(t)] for t in tensors if self.is_pending(t)]
        # TorchTPU (events_queue.cc PrepareTraversals) takes its deferred-op queue
        # in issue order through the last requested node: every live op up to it
        # joins the program, dependency or not; dead ops (no tensor left) are
        # dropped. Constants (zeros / full / ...) are never queued: one joins
        # right before its first reader, or at the end when requested unread.
        last = max((op.index for op in roots), default=-1)
        taken = {
            op.index: op
            for op in [
                *roots,
                *(
                    op
                    for op in self.ops
                    if op.index <= last
                    and not op.launched
                    and op.name not in _CONSTANT_OPS
                    and self._live(op)
                ),
            ]
        }
        stack = list(taken.values())
        while stack:
            op = stack.pop()
            for x in op.inputs:
                if x[0] == "op" and not x[1].launched and x[1].index not in taken:
                    taken[x[1].index] = x[1]
                    stack.append(x[1])
        if not taken:
            return None
        ordered = []
        for op in sorted(taken.values(), key=lambda op: op.index):
            if op.name in _CONSTANT_OPS:
                continue
            for x in op.inputs:
                if x[0] == "op" and x[1].name in _CONSTANT_OPS and x[1] not in ordered:
                    ordered.append(x[1])
            ordered.append(op)
        ordered += [
            op for op in roots if op.name in _CONSTANT_OPS and op not in ordered
        ]
        position = {op.index: i for i, op in enumerate(ordered)}
        buffers: dict[int, int] = {}
        program = []
        for op in ordered:
            inputs = []
            for x in op.inputs:
                if x[0] == "op":
                    inputs.append(("op", position[x[1].index], *x[2:]))
                elif x[0] == "buffer":
                    # Numbered by first use: aliasing is part of the signature.
                    k = buffers.setdefault(x[1], len(buffers))
                    inputs.append(("buffer", k, *x[2:]))
                else:
                    inputs.append(x)
            program.append((op.name, tuple(inputs), op.outputs))
        for op in ordered:
            # A constant read inside stays a constant (re-run by later readers);
            # only a requested one becomes a buffer.
            op.launched = op.name not in _CONSTANT_OPS or op in roots
        self.programs.append(program)
        return program


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(_VOCAB, _HIDDEN, device=_TPU)
        self.vision = None
        # DSpark draft: forward_embed reads hc_mult copies of each token's embedding.
        self.embed_tokens = self.embed
        self.hc_mult = 2
        # The DSpark target captures these layers' hidden for the draft (the
        # extend's hidden: one hidden_size slot per layer).
        self.model = SimpleNamespace(
            dspark_layers_to_capture=[1, 2, 3], engram_hasher=None
        )

    def get_input_embeddings(self):
        return self.embed


def _bucketers():
    return (
        Bucketer(name="Token", buckets=list(_TOKEN_BUCKETS)),
        Bucketer(name="Bs", buckets=list(_BS_BUCKETS)),
    )


def _policy(
    *,
    extend_bs: int = _BS_BUCKETS[-1],
    draft: bool = False,
    model_type: str = "deepseek_v41",
    spec_algorithm: SpeculativeAlgorithm = SpeculativeAlgorithm.DSPARK,
    tracer: str = "direct",
    use_engram: bool = False,
):
    model = _Model()
    hf_config = SimpleNamespace(
        model_type=model_type,
        vision_n_layers=0,
        vocab_size=_VOCAB,
        image_token_id=None,
        engram_pad_token_id=_PAD_ID,
        hidden_size=_HIDDEN,
    )
    from sglang_tpu.sampler import TpuSampler

    runner = SimpleNamespace(
        device=_TPU,
        dtype=torch.bfloat16,
        sampler=TpuSampler(),
        model=model,
        model_config=SimpleNamespace(
            hf_config=hf_config,
            use_engram=use_engram,
            model_is_mrope=False,
            vocab_size=_VOCAB,
        ),
        is_draft_worker=draft,
        attn_backend=SimpleNamespace(decoder_replay=False),
        token_to_kv_pool_allocator=SimpleNamespace(
            free_pages=torch.arange(4, dtype=torch.int32)
        ),
        req_to_token_pool=SimpleNamespace(),
        spec_algorithm=spec_algorithm,
        pp_group=None,
        prepare_dummy_forward_batch=lambda forward_batch: forward_batch,
    )

    runner.attn_backend.init_forward_metadata = lambda forward_batch: None

    def compiled_forward(*args, **kwargs):
        model.forwarded = (args, kwargs)
        raise _Stop

    model.forward = compiled_forward
    t_bucketer, b_bucketer = _bucketers()
    policy = compile_policy.DeepseekV4DecoderTpuCompilePolicy(
        model_runner=runner,
        t_bucketer=t_bucketer,
        b_bucketer=b_bucketer,
        owner=model,
        tracer=tracer,
    )
    policy.extend_bs = extend_bs
    # The model's prep is the policy's (DecoderTpuCompilePolicy.install chains it).
    model.prepare_forward_batch = policy.prepare_forward_batch
    return policy


def _served_ignored_argnames(*, host_pad: bool = True, draft: bool = False):
    """The ignored argnames of the policy serving actually builds: tpu_graph_runner
    composes the speculative mixin IN FRONT of the decoder policy
    (_augment_spec_policy: type(..., (mixin, policy), {})), so a method the mixin
    defines without super() shadows the policy's."""
    from sglang_tpu.graph_runner.tpu_graph_runner import (
        _resolve_spec_compile_policy_mixin,
    )

    with tpu_envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(True):
        mixin = _resolve_spec_compile_policy_mixin(SpeculativeAlgorithm.DSPARK)
    composed = type(
        "SpecDeepseekV4DecoderTpuCompilePolicy",
        (mixin, compile_policy.DeepseekV4DecoderTpuCompilePolicy),
        {},
    )
    policy = object.__new__(composed)
    policy._host_pad_prep = host_pad
    policy.is_draft_worker = draft
    return policy._ignored_argnames()


class _VerifySpec:
    """The verify spec_info fields the prep reads."""

    def __init__(self, rows: int, *, device_built: bool):
        make = (
            (lambda: torch.zeros(rows, dtype=torch.int64, device=_TPU))
            if device_built
            else (lambda: torch.empty(rows, dtype=torch.int64, device=_TPU))
        )
        self.num_tokens_per_req = _WIDTH
        self.draft_token = make()
        self.positions = make()
        self.hidden_states = None

    def record_padding(self, **kwargs):
        pass


@contextlib.contextmanager
def _env(
    trace: _DeferredTrace,
    *,
    cut: bool = True,
    live_rows: bool = False,
    draft: bool = False,
    host_pad: bool = True,
    sample_cut: bool | None = None,
    stage_cut: bool | None = None,
):
    """DP attention (8 ranks, rank 0), the cut flag, and submit as the trace's launch.
    ``live_rows``: fused EP routes a verify's live rows only (the recipes'
    SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS, with its set_local_num_token_non_padded hook)."""

    with contextlib.ExitStack() as stack:
        stack.enter_context(tpu_envs.SGLANG_TPU_DSV41_LAUNCH_PREP_CUT.override(cut))
        stack.enter_context(tpu_envs.SGLANG_TPU_DP_COUNT_CACHE.override(False))
        # Precompile calls the forward synchronously (its stand-in stops there).
        stack.enter_context(srt_envs.SGLANG_DIRECT_COMPILE_ASYNC.override(False))
        stack.enter_context(tpu_envs.SGLANG_TPU_DSV41_HOST_PAD_PREP.override(host_pad))
        # The extend sample / stage cuts (their own items): on with the base flags
        # unless a case says otherwise.
        base = cut and host_pad
        stack.enter_context(
            tpu_envs.SGLANG_TPU_DSV41_EXTEND_SAMPLE_CUT.override(
                base if sample_cut is None else sample_cut
            )
        )
        stack.enter_context(
            tpu_envs.SGLANG_TPU_DSV41_EXTEND_STAGE_CUT.override(
                base if stage_cut is None else stage_cut
            )
        )
        stack.enter_context(
            tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.override(True)
        )
        # The meta stand-in holds no data to copy out; the dummies' values do not
        # shape the program.
        stack.enter_context(
            patch.object(
                compile_policy,
                "_to_host",
                lambda t: torch.zeros(t.shape, dtype=t.dtype),
            )
        )
        # The served deployment (DSpark on the TPU spec worker, DP8 / EP8): the
        # flags refuse any other.
        override = get_context().override_server_args(
            tp_size=_DP, dp_size=1, attn_dp_size=_DP, ep_size=_DP, page_size=1
        )
        override.install()
        stack.callback(override.restore)
        stack.enter_context(
            get_parallel().override(
                tp_rank=0,
                attn_dp_rank=0,
                attn_tp_rank=0,
                # The sampler's TP sync groups (the extend sample's draw).
                tp_group=SimpleNamespace(device_group=None),
                attn_tp_group=SimpleNamespace(device_group=None),
            )
        )
        for target in (
            "sglang.srt.layers.dp_attention.is_dp_attention_enabled",
            "sglang_tpu.compilation.decoder_compile_policy.is_dp_attention_enabled",
        ):
            stack.enter_context(patch(target, return_value=True))
        stack.enter_context(
            patch.object(dcp, "enable_num_token_non_padded", return_value=True)
        )
        from sglang_tpu import sampler as tpu_sampler

        # The policy's sample-cut switch is process state: restored after each case.
        stack.enter_context(patch.object(tpu_sampler, "_extend_sample_cut", False))
        # fused_eager's own submit_pending runs: its pending check and its launch
        # are the trace's (the meta device is not "tpu").
        stack.enter_context(
            patch.object(
                fused_eager,
                "pending",
                lambda tensors: [t for t in tensors if trace.is_pending(t)],
            )
        )
        stack.enter_context(
            patch.object(fused_eager, "submit", lambda t: trace.launch(list(t)))
        )
        if draft:
            # The draft's embedding is DSpark's (the model stand-in is the draft).
            stack.enter_context(
                patch.object(compile_policy, "DeepseekV4ForCausalLMDSpark", _Model)
            )
        if live_rows:
            stack.enter_context(tpu_envs.SGLANG_TPU_DSV41_FUSED_EP.override(True))
            stack.enter_context(
                tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS.override(True)
            )
            original = ForwardBatch.set_local_num_token_non_padded

            def hooked(forward_batch, *, sharded):
                return lower_local_count(original, forward_batch, sharded=sharded)

            stack.enter_context(
                patch.object(ForwardBatch, "set_local_num_token_non_padded", hooked)
            )
        yield


def _cut_program(trace: _DeferredTrace) -> list[tuple]:
    """The program the prep's cut launched (the last launch)."""
    assert trace.programs, "the prep launched nothing"
    return trace.programs[-1]


def _warm(mode: ForwardMode, *, num_tokens: int, bs: int, engram: bool = False, **env):
    """Graph precompile's _run_one for one bucket, into its compiled forward (a
    stand-in that records its call on ``trace.forwarded`` and stops)."""
    trace = _DeferredTrace()
    with _env(trace, **env):
        policy = _policy(draft=env.get("draft", False))
        if engram:
            policy._engram_hasher = SimpleNamespace(max_ngram_size=_NGRAM)
        if env.get("draft"):
            make = policy._make_dummy_forward_batch

            def draft_dummy(*args, **kwargs):
                # As the spec policies' draft dummy: only the local count.
                batch = make(*args, **kwargs)
                batch.global_num_token_non_padded = None
                return batch

            policy._make_dummy_forward_batch = draft_dummy
        with trace:
            spec = (
                _VerifySpec(num_tokens, device_built=True)
                if mode.is_target_verify()
                else None
            )
            with pytest.raises(_Stop):
                policy._run_one(
                    num_tokens=num_tokens,
                    bs=bs,
                    mode=mode,
                    spec_info=spec,
                    logits_output_mode=dcp.LogitsOutputMode.FULL_VOCAB,
                )
        trace.forwarded = policy.model_runner.model.forwarded
    return trace


def _verify_batch(pad_b: int, real_b: int) -> ForwardBatch:
    """The spec worker's TARGET_VERIFY batch, built at the [pad_b, W] bucket
    (_build_verify_batch: padded rows hold pool row 0, the host pads them): every
    source field a buffer."""
    rows = pad_b * _WIDTH
    spec = _VerifySpec(rows, device_built=False)
    req_pool_indices_cpu = torch.zeros(pad_b, dtype=torch.int64)
    req_pool_indices_cpu[:real_b] = torch.arange(1, real_b + 1)
    return ForwardBatch(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=pad_b,
        input_ids=spec.draft_token,
        req_pool_indices=req_pool_indices_cpu.to(_TPU),
        req_pool_indices_cpu=req_pool_indices_cpu,
        seq_lens=torch.empty(pad_b, dtype=torch.int64, device=_TPU),
        seq_lens_cpu=torch.ones(pad_b, dtype=torch.int64),
        seq_lens_sum=pad_b,
        orig_seq_lens=None,
        out_cache_loc=torch.empty(rows, dtype=torch.int32, device=_TPU),
        positions=spec.positions,
        return_logprob=False,
        capture_hidden_mode=CaptureHiddenMode.FULL,
        spec_info=spec,
        spec_algorithm=SpeculativeAlgorithm.DSPARK,
        mm_inputs=None,
        # init_new's upload of the global count.
        global_num_token_non_padded=torch.tensor(rows, dtype=torch.int32).to(_TPU),
        global_num_token_non_padded_cpu=rows,
    )


def _serve_verify(pad_b: int, real_b: int, **env):
    """Serving's verify, from the worker's bucket batch to the prep's cut."""
    from sglang_tpu.models.deepseek_v41.fused_ep_op import set_live_verify_rows

    trace = _DeferredTrace()
    with _env(trace, **env):
        policy = _policy()
        forward_batch = _verify_batch(pad_b, real_b)
        rows = pad_b * _WIDTH
        with trace:
            # _build_verify_batch: set_bucket_dp_metadata, set_live_verify_rows.
            policy.set_dp_attention_metadata(
                forward_batch, rows, pad_b, ForwardMode.TARGET_VERIFY
            )
            set_live_verify_rows(forward_batch, real_b * _WIDTH)
            # ModelRunner._prepare_eager_forward_batch: the local count.
            dcp.derive_local_num_token_non_padded(forward_batch)
            # EagerRunner._execute_extend: the model's prep.
            policy.model_runner.model.prepare_forward_batch(forward_batch)
    return trace, forward_batch


def _op_names(program):
    return [name for name, _, _ in program]


def _assert_forward_takes_the_batch_inputs(trace: _DeferredTrace) -> None:
    """The compiled forward gets the batch's (prepped, uploaded) tokens and
    positions, as EagerRunner passes them in serving: the same tensors, on the
    device."""
    args, _ = trace.forwarded
    forward_batch = args[2]
    assert args[0] is forward_batch.input_ids and args[1] is forward_batch.positions
    assert args[0].device == _TPU and args[1].device == _TPU


@pytest.mark.parametrize("live_rows", [False, True])
@pytest.mark.parametrize("pad_b", [1, 4, 64])
@pytest.mark.parametrize("real_b", ["full", "partial"])
def test_verify_cut_program_equals_warmup(pad_b, real_b, live_rows):
    """(a) real_b == pad_b and (b) real_b < pad_b (the worker pads on the host to the
    bucket), at c4 and c256 (64 rows per DP rank) buckets, with and without fused
    EP's live verify rows (a host-built local count, no clamp): one program, the
    same as warmup's."""
    live = pad_b if real_b == "full" or pad_b == 1 else pad_b - 1
    served, _ = _serve_verify(pad_b, live, live_rows=live_rows)
    warmed = _warm(
        ForwardMode.TARGET_VERIFY,
        num_tokens=pad_b * _WIDTH,
        bs=pad_b,
        live_rows=live_rows,
    )
    serve_cut, warm_cut = _cut_program(served), _cut_program(warmed)
    assert serve_cut == warm_cut
    _assert_forward_takes_the_batch_inputs(warmed)
    # Serving's sources are buffers: its only launch is the cut.
    assert len(served.programs) == 1
    # The prep group: DP counts, id clamp + embedding, and the local count's clamp
    # unless fused EP's live rows built it on the host.
    names = _op_names(serve_cut)
    assert names.count("full") == 2 and "embedding" in names
    assert ("clamp" in names) is not live_rows
    assert "constant_pad_nd" not in names


def _serve_draft(pad_b: int, real_b: int):
    """Serving's DSpark draft-rows forward (forward_draft_rows): a TARGET_VERIFY batch
    of the draft at the bucket, its local count a cached device scalar."""
    trace = _DeferredTrace()
    with _env(trace, draft=True):
        policy = _policy(draft=True)
        forward_batch = _verify_batch(pad_b, real_b)
        forward_batch.global_num_token_non_padded = None
        forward_batch.num_token_non_padded = torch.tensor(
            real_b * _WIDTH, dtype=torch.int32
        ).to(_TPU)
        rows = pad_b * _WIDTH
        with trace:
            policy.set_dp_attention_metadata(
                forward_batch, rows, pad_b, ForwardMode.TARGET_VERIFY
            )
            policy.model_runner.model.prepare_forward_batch(forward_batch)
    return trace


@pytest.mark.parametrize("pad_b", [4, 64])
def test_draft_rows_cut_program_equals_warmup(pad_b):
    """(d) The host-padded spec path's draft forward: no global count, a buffer
    local count, DSpark's repeated embedding; warmup launches the same program."""
    served = _serve_draft(pad_b, pad_b - 1)
    warmed = _warm(
        ForwardMode.TARGET_VERIFY, num_tokens=pad_b * _WIDTH, bs=pad_b, draft=True
    )
    assert _cut_program(served) == _cut_program(warmed)
    names = _op_names(_cut_program(served))
    assert "repeat" in names and "clamp" not in names


# Under attention DP an extend pads to the largest batch bucket (install()'s extend_bs).
_EXTEND_CAP = _BS_BUCKETS[-1]
_NGRAM = 3
_RNG = torch.Generator().manual_seed(0)


def _extend_batch(
    real_q: int, real_b: int, *, host_padded_sampling: bool = True
) -> tuple[ForwardBatch, dict]:
    # Predecessor rows as the host-rows hasher / the fold leave them (on the
    # host at the live request count, SGLANG_TPU_DSV41_HOST_PAD_PREP).
    """A spec worker's HOST_PADDED extend as ForwardBatch.init_new builds it: the
    extend lengths, positions and slots on the host (the worker's placement), the
    prompt on the host (SGLANG_TPU_DSV41_HOST_PAD_PREP), seq_lens /
    orig_seq_lens / req_pool_indices uploaded at the live request count. Returns
    the batch and the host values of its uploaded rows."""
    from sglang_tpu.experimental.sampling.sampling_batch_info import (
        HostPaddedSamplingInfo,
    )

    lens = [real_q // real_b] * real_b
    lens[-1] += real_q - sum(lens)
    seq_lens = torch.tensor(lens, dtype=torch.int64)
    slots = torch.arange(1, real_b + 1, dtype=torch.int64)
    ids = torch.randint(0, _VOCAB, (real_q,), generator=_RNG)
    extend_seq_lens = seq_lens.to(torch.int32)
    start = torch.zeros(real_b, dtype=torch.int32)
    start[1:] = torch.cumsum(extend_seq_lens, 0)[:-1]
    batch = ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=real_b,
        input_ids=ids.clone(),
        req_pool_indices=slots.to(_TPU),
        req_pool_indices_cpu=slots.clone(),
        seq_lens=seq_lens.to(_TPU),
        seq_lens_cpu=seq_lens.clone(),
        seq_lens_sum=real_q,
        orig_seq_lens=seq_lens.to(torch.int32).to(_TPU),
        out_cache_loc=torch.arange(real_q, dtype=torch.int32),
        positions=torch.cat([torch.arange(n) for n in lens]),
        return_logprob=False,
        extend_num_tokens=real_q,
        extend_seq_lens=extend_seq_lens,
        extend_prefix_lens=torch.zeros(real_b, dtype=torch.int32),
        extend_start_loc=start,
        extend_seq_lens_cpu=list(lens),
        extend_prefix_lens_cpu=[0] * real_b,
        extend_logprob_start_lens_cpu=[0] * real_b,
        capture_hidden_mode=CaptureHiddenMode.FULL,
        sampling_info=(
            object.__new__(HostPaddedSamplingInfo) if host_padded_sampling else None
        ),
        spec_info=None,
        spec_algorithm=SpeculativeAlgorithm.DSPARK,
        mm_inputs=None,
        global_num_token_non_padded=torch.tensor(real_q, dtype=torch.int32).to(_TPU),
        global_num_token_non_padded_cpu=real_q,
        engram_history=torch.zeros((real_b, _NGRAM - 1), dtype=torch.int32),
    )
    return batch, {"input_ids": ids, "seq_lens": seq_lens, "req_pool_indices": slots}


def _serve_extend(
    real_q: int,
    real_b: int,
    max_q: int,
    *,
    host_padded_sampling=True,
    **env,
):
    """Serving's extend, from init_new's batch to the prep's cut: the DP fields as
    prepare_mlp_sync_batch leaves them (MAX_LEN at the busiest rank's tokens),
    ModelRunner's local count, the model's prep. Records the host values uploaded."""
    trace = _DeferredTrace()
    uploads = {}
    with _env(trace, **env):
        policy = _policy()
        forward_batch, host = _extend_batch(
            real_q, real_b, host_padded_sampling=host_padded_sampling
        )
        upload = policy._upload_field

        def record_upload(batch, name, value):
            uploads[name] = value.clone()
            upload(batch, name, value)

        policy._upload_field = record_upload
        with trace:
            forward_batch.dp_padding_mode = DpPaddingMode.MAX_LEN
            forward_batch.is_extend_in_batch = True
            forward_batch.global_num_tokens_cpu = [max_q] * _DP
            forward_batch.original_global_num_tokens_cpu = [real_q] + [max_q] * (
                _DP - 1
            )
            forward_batch.global_num_tokens_gpu = torch.empty(
                _DP, dtype=torch.int64, device=_TPU
            )
            forward_batch.global_num_tokens_for_logprob_cpu = [real_b] * _DP
            forward_batch.global_num_tokens_for_logprob_gpu = torch.empty(
                _DP, dtype=torch.int64, device=_TPU
            )
            if forward_batch.global_num_token_non_padded is not None:
                dcp.derive_local_num_token_non_padded(forward_batch)
            policy.model_runner.model.prepare_forward_batch(forward_batch)
    return trace, forward_batch, host, uploads


@pytest.mark.parametrize(
    "real_q,real_b,max_q,bucket",
    [(300, 2, 300, 512), (37, 1, 120, 128), (1500, 3, 1900, 2048)],
)
def test_extend_cut_program_equals_warmup_with_host_padding(
    real_q, real_b, max_q, bucket
):
    """(c) An extend with fewer requests than the extend cap and fewer tokens than
    its bucket: with SGLANG_TPU_DSV41_HOST_PAD_PREP the device sees only bucket
    shapes, and warmup's extend at the bucket launches the same program."""
    served, *_ = _serve_extend(real_q, real_b, max_q)
    warmed = _warm(ForwardMode.EXTEND, num_tokens=bucket, bs=_EXTEND_CAP)
    serve_cut = _cut_program(served)
    assert serve_cut == _cut_program(warmed)
    # The host path rebinds the batch's tokens and positions to their uploads.
    _assert_forward_takes_the_batch_inputs(warmed)
    names = _op_names(serve_cut)
    # No device padding and no device DP counts: uploads of host-padded fields.
    assert "constant_pad_nd" not in names and "full" not in names
    assert "embedding" in names


def test_host_padding_keeps_the_values():
    """The host-padded uploads hold what the device padding computes: the live
    rows bitwise unchanged, the padded rows zero (inert: pool row 0, length 0,
    token 0), so the embedding of every live row is unchanged."""
    _, forward_batch, host, uploads = _serve_extend(300, 2, 300)
    assert forward_batch.orig_seq_lens is None
    for name, value in host.items():
        device_padded = shim._zero_pad_dim0(value, uploads[name].shape[0])
        assert torch.equal(uploads[name], device_padded), name
    table = torch.nn.Embedding(_VOCAB, _HIDDEN)
    live = host["input_ids"].shape[0]
    assert torch.equal(table(uploads["input_ids"])[:live], table(host["input_ids"]))


def test_prompt_stays_on_the_host_only_for_a_host_padded_v41_extend():
    """The scheduler-side half of (c): with the flag, a V4.1 spec-worker extend keeps
    its prompt on the host (the test above starts from that batch); nothing else
    changes placement, and nothing does with the flag off."""
    from sglang_tpu.tpu_platform import _dsv41_host_pads_prompt

    def batch(model_type="deepseek_v41", mode=ForwardMode.EXTEND, host_pad_bs=4):
        return SimpleNamespace(
            forward_mode=mode,
            host_pad_bs=host_pad_bs,
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type=model_type)
            ),
        )

    with tpu_envs.SGLANG_TPU_DSV41_HOST_PAD_PREP.override(True):
        assert _dsv41_host_pads_prompt(batch())
        assert not _dsv41_host_pads_prompt(batch(host_pad_bs=None))
        assert not _dsv41_host_pads_prompt(batch(model_type="deepseek_v4"))
        assert not _dsv41_host_pads_prompt(batch(mode=ForwardMode.MIXED))
    assert not _dsv41_host_pads_prompt(batch())


def test_host_prompt_without_host_padded_sampling_still_uploads_everything():
    """A batch the scheduler left on the host without HOST_PADDED sampling info (a
    prefill-only extend has none) must still upload every host field and the DP
    counts: the runner keys on the prompt's placement, as the scheduler decided
    it, so no prep output reaches the compiled forward on the host."""
    served, forward_batch, *_ = _serve_extend(300, 2, 300, host_padded_sampling=False)
    for t in compile_policy._launch_prep_tensors(forward_batch):
        assert not isinstance(t, torch.Tensor) or t.device == _TPU
    assert "full" not in _op_names(_cut_program(served))


_REFUSED = {
    "model": ({"model_type": "deepseek_v4"}, {}, {}, "not DeepSeek-V4.1"),
    "tracer": ({"tracer": "dynamo"}, {}, {}, "not 'direct'"),
    "disaggregation": ({}, {"disaggregation_mode": "prefill"}, {}, "disaggregated"),
    "spec": ({"spec_algorithm": SpeculativeAlgorithm.DFLASH}, {}, {}, "not DSpark"),
    "spec_worker": (
        {},
        {},
        {
            "SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER": False,
            "SGLANG_TPU_HOST_PADDING_NO_D2H": False,
        },
        "not DSpark",
    ),
    "attention_tp": ({}, {"attn_dp_size": 4}, {}, "attention is not DP 8"),
    "ep": ({}, {"ep_size": 1}, {}, "MoE is not EP"),
    "pp": ({}, {"pp_size": 2}, {}, "pipeline parallelism"),
    "cp": ({}, {"attn_cp_size": 2}, {}, "context parallelism"),
    "mixed_chunk": ({}, {"enable_mixed_chunk": True}, {}, "mixed chunk"),
    "fused_mixed": ({}, {}, {"SGLANG_TPU_MIXED_VERIFY_FUSED": True}, "mixed chunk"),
    "device_history": (
        {},
        {},
        {"SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY": False},
        "Engram device history is off",
    ),
    "cut_alone": (
        {},
        {},
        {
            "SGLANG_TPU_DSV41_HOST_PAD_PREP": False,
            "SGLANG_TPU_DSV41_EXTEND_SAMPLE_CUT": False,
            "SGLANG_TPU_DSV41_EXTEND_STAGE_CUT": False,
        },
        "needs SGLANG_TPU_DSV41_HOST_PAD_PREP",
    ),
    # Each extend cut is its own item on top of both base flags.
    "sample_cut_alone": (
        {},
        {},
        {
            "SGLANG_TPU_DSV41_HOST_PAD_PREP": False,
            "SGLANG_TPU_DSV41_EXTEND_STAGE_CUT": False,
        },
        "EXTEND_SAMPLE_CUT / SGLANG_TPU_DSV41_EXTEND_STAGE_CUT need",
    ),
    "stage_cut_alone": (
        {},
        {},
        {
            "SGLANG_TPU_DSV41_LAUNCH_PREP_CUT": False,
            "SGLANG_TPU_DSV41_EXTEND_SAMPLE_CUT": False,
        },
        "EXTEND_SAMPLE_CUT / SGLANG_TPU_DSV41_EXTEND_STAGE_CUT need",
    ),
}


def test_extend_cuts_stay_off_without_their_own_flags(caplog):
    """Warm B's base flags alone (every c4 stack's lane a) engage neither extend cut:
    no sample-cut switch, no folded-gather warm, no stage-cut engagement line; each
    extend cut engages only with its own flag."""
    from sglang_tpu import sampler as tpu_sampler

    for sample, stage in ((False, False), (True, False), (False, True)):
        caplog.clear()
        with (
            _env(_DeferredTrace(), sample_cut=sample, stage_cut=stage),
            caplog.at_level("INFO", logger=compile_policy.logger.name),
            # An Engram target (the stage cut's line needs a hasher to stage with).
            patch.object(
                _Model,
                "__init__",
                lambda self, _init=_Model.__init__: (
                    _init(self),
                    setattr(self.model, "engram_hasher", object()),
                )[0],
            ),
        ):
            policy = _policy(use_engram=True)
            assert tpu_sampler.extend_sample_cut_enabled() is sample
            assert policy._extend_stage_cut is stage
        lines = [r.message for r in caplog.records]
        assert any("site=launch_prep" in m for m in lines)
        assert any("site=extend_sample_cut" in m for m in lines) is sample
        assert any("site=extend_stage_cut" in m for m in lines) is stage


def test_sample_cut_switch_follows_the_latest_target_policy():
    """The sampler's switch is process state: a later target policy with the flag
    off turns it off (not an enable-only latch); a draft policy leaves it alone."""
    from sglang_tpu import sampler as tpu_sampler

    with _env(_DeferredTrace(), sample_cut=True):
        _policy()
        assert tpu_sampler.extend_sample_cut_enabled()
        with tpu_envs.SGLANG_TPU_DSV41_EXTEND_SAMPLE_CUT.override(False):
            _policy(draft=True)
            assert tpu_sampler.extend_sample_cut_enabled()  # the draft leaves it
            _policy()
            assert not tpu_sampler.extend_sample_cut_enabled()
        # Any other target policy (here a DeepSeek-V4 one) starts it off too.
        tpu_sampler.set_extend_sample_cut(True)
        with (
            tpu_envs.SGLANG_TPU_DSV41_LAUNCH_PREP_CUT.override(False),
            tpu_envs.SGLANG_TPU_DSV41_HOST_PAD_PREP.override(False),
            tpu_envs.SGLANG_TPU_DSV41_EXTEND_SAMPLE_CUT.override(False),
            tpu_envs.SGLANG_TPU_DSV41_EXTEND_STAGE_CUT.override(False),
        ):
            _policy(model_type="deepseek_v4")
        assert not tpu_sampler.extend_sample_cut_enabled()


@pytest.mark.parametrize("case", sorted(_REFUSED))
def test_flags_refuse_outside_the_served_deployment(case, caplog):
    """Outside DeepSeek-V4.1 DSpark on the TPU spec worker at DP8 / EP8 (no PP, CP
    or mixed chunk), or the cut without host padding, warmup's replay does not
    match serving's prep, so policy init refuses the flags."""
    policy_kw, server_args, flags, message = _REFUSED[case]
    trace = _DeferredTrace()
    with contextlib.ExitStack() as stack:
        stack.enter_context(_env(trace))
        if server_args:
            override = get_context().override_server_args(
                **{
                    "tp_size": _DP,
                    "dp_size": 1,
                    "attn_dp_size": _DP,
                    "ep_size": _DP,
                    "page_size": 1,
                    **server_args,
                }
            )
            override.install()
            stack.callback(override.restore)
        for name, value in flags.items():
            stack.enter_context(getattr(tpu_envs, name).override(value))
        with pytest.raises(ValueError, match=message):
            _policy(**policy_kw)
    # The served deployment constructs, and says so once (the engagement line).
    with (
        _env(_DeferredTrace()),
        caplog.at_level("INFO", logger=compile_policy.logger.name),
    ):
        _policy()
    assert any(
        "site=launch_prep cut=True host_pad=True draft=False used=True" in r.message
        for r in caplog.records
    )


@pytest.mark.parametrize("host_pad", [False, True])
def test_host_rows_are_not_a_direct_compile_input(host_pad):
    """Host padding keeps an extend's Engram predecessor rows on the host, and the
    device history's stage consumes them before the compiled forward:
    direct_compile must not take them as an input (it rejects host tensors; TPU
    j-28264760 failed precompile on exactly this). Off, the inputs are unchanged."""
    ignored = _served_ignored_argnames(host_pad=host_pad)
    for name in (
        "forward_batch.engram_history",
        "forward_batch.encoder_swa_row_floor",
        "forward_batch.encoder_swa_compress_rows",
    ):
        assert (name in ignored) is host_pad, name
    assert "forward_batch.sampling_info" in ignored
    assert "forward_batch.spec_info" in ignored  # the mixin's own extra name


def _host_inputs(forward_batch) -> list[str]:
    """The batch's tensor fields still on the host that direct_compile would take
    as inputs (it rejects them): fields not in the policy's ignored argnames."""
    ignored = {
        name.removeprefix("forward_batch.") for name in _served_ignored_argnames()
    }
    return sorted(
        name
        for name, value in vars(forward_batch).items()
        if isinstance(value, torch.Tensor)
        and value.device.type == "cpu"
        and name not in ignored
    )


def test_no_host_tensor_reaches_the_compiled_forward():
    """With host padding, every host-built extend field is uploaded or ignored by
    the time the compiled forward runs: serving's busy and idle extends and
    warmup's extend (TPU j-28264760 failed precompile on the host Engram rows)."""
    _, served, *_ = _serve_extend(300, 2, 300)
    _, idle = _serve_idle_extend(512)
    warmed = _warm(ForwardMode.EXTEND, num_tokens=512, bs=_EXTEND_CAP, engram=True)
    for forward_batch in (served, idle, warmed.forwarded[0][2]):
        assert _host_inputs(forward_batch) == []


def _direct_compile_module():
    """direct_compile's pure input-flattening pieces on a host without TorchTPU
    (the module imports torch_tpu at load): its own source of _selector_path, run
    as is, plus its ForwardBatch pytree registration (register_dataclass)."""
    import ast
    import inspect
    import types
    from typing import Any

    from jax import tree_util

    import sglang_tpu.compilation as compilation

    path = os.path.join(os.path.dirname(compilation.__file__), "direct_compile.py")
    tree = ast.parse(open(path).read())
    fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_selector_path"
    )
    namespace = {"inspect": inspect, "tree_util": tree_util, "Any": Any}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), path, "exec"), namespace)
    try:  # direct_compile registers it at import
        tree_util.register_dataclass(ForwardBatch)
    except ValueError:
        pass  # already registered
    return types.SimpleNamespace(_selector_path=namespace["_selector_path"])


def _direct_compile_host_leaves(forward_args, forward_kwargs) -> list[str]:
    """direct_compile's step 1 on the compiled forward's real call, with its own
    code (sglang_tpu.compilation.direct_compile): flatten (attention metadata,
    input_ids, positions, forward_batch, ...) as a pytree (ForwardBatch is a
    registered dataclass), drop the policy's ignored argnames by their resolved
    paths, and return the paths of tensor leaves that are host tensors, which
    direct_compile rejects ("Unsupported direct_compile input type Tensor at ...")."""
    import inspect

    from jax import tree_util

    dc = _direct_compile_module()

    def trace_forward(  # decoder_compile_policy's traced entry, same parameters
        attention_metadata,
        input_ids,
        positions,
        forward_batch,
        *args,
        attention_rank_tensors=(),
        **kwargs,
    ):
        pass

    ignored_names = _served_ignored_argnames()
    call_args = (None, *forward_args)
    call_kwargs = dict(forward_kwargs)
    signature = inspect.signature(trace_forward)
    leaves, _ = tree_util.tree_flatten_with_path((call_args, call_kwargs))
    ignored = tuple(
        dc._selector_path(signature, call_args, call_kwargs, name)
        for name in ignored_names
    )
    return [
        tree_util.keystr(path)
        for path, leaf in leaves
        if isinstance(leaf, torch.Tensor)
        and leaf.device.type == "cpu"
        and not any(path[: len(prefix)] == prefix for prefix in ignored)
    ]


@pytest.mark.parametrize("kind", ["verify", "extend", "idle_extend", "warm_extend"])
def test_direct_compile_takes_no_host_tensor(kind):
    """Both flags on, the compiled forward's call as direct_compile flattens it:
    serving's verify, extend and idle extend, and warmup's extend through _run_one.
    No host tensor survives as a graph input (TPU j-28264760 failed precompile on
    the host Engram rows; the stand-in forward hid it from the earlier tests)."""
    if kind == "verify":
        trace = _warm(ForwardMode.TARGET_VERIFY, num_tokens=4 * 6, bs=4)
        args, kwargs = trace.forwarded
    elif kind == "warm_extend":
        trace = _warm(ForwardMode.EXTEND, num_tokens=512, bs=_EXTEND_CAP, engram=True)
        args, kwargs = trace.forwarded
    else:
        if kind == "extend":
            _, forward_batch, *_ = _serve_extend(300, 2, 300)
        else:
            _, forward_batch = _serve_idle_extend(512)
        args, kwargs = (
            (forward_batch.input_ids, forward_batch.positions, forward_batch),
            {},
        )
    assert isinstance(args[2], ForwardBatch)  # flattened field by field
    assert _direct_compile_host_leaves(args, kwargs) == []


def _stage_extend_rows(trace: _DeferredTrace, forward_batch: ForwardBatch):
    """The device history's extend rows (EngramDeviceHistory._extend_rows and its
    casts, after the cut) for ``forward_batch``: the rows and their program."""
    from sglang_tpu.models.deepseek_v41.engram_device_history import (
        EngramDeviceHistory,
    )

    owner = SimpleNamespace(
        device=_TPU,
        _async_upload=True,
        _async_upload_logged=True,
        history=torch.empty((128, _NGRAM - 1), dtype=torch.int32, device=_TPU),
    )
    for name in ("_int32", "_upload_int32", "_tokens_int32"):
        setattr(
            owner, name, types.MethodType(getattr(EngramDeviceHistory, name), owner)
        )
    with trace:
        req = owner._int32(forward_batch.req_pool_indices)
        rows = EngramDeviceHistory._extend_rows(
            owner, forward_batch.engram_history, req
        )
    return rows, trace.launch([rows])


@pytest.mark.parametrize("real_b", [1, 3])
def test_extend_engram_rows_reach_the_device_history_as_warmup_s(real_b):
    """Serving's predecessor rows (live request count, on the host) and warmup's
    (host rows at the extend cap) take the same branch: padded on the host and
    uploaded at the bucket, no device program (not warmup's history gather, nor a
    device pad per request count)."""
    served, forward_batch, *_ = _serve_extend(300, real_b, 300)
    serve_rows, serve_program = _stage_extend_rows(served, forward_batch)
    warmed = _warm(ForwardMode.EXTEND, num_tokens=512, bs=_EXTEND_CAP, engram=True)
    warm_rows, warm_program = _stage_extend_rows(warmed, warmed.forwarded[0][2])
    assert serve_program is None and warm_program is None
    assert serve_rows.shape == warm_rows.shape == (_EXTEND_CAP, _NGRAM - 1)


def test_a_stray_host_prompt_fails_loudly():
    """Only the scheduler's spec-worker extend (or precompile's) leaves a prompt on
    the host; a draft extend with one is a path the gate does not know, and it must
    fail instead of silently taking host uploads."""
    with _env(_DeferredTrace()):
        policy = _policy(draft=True)
        forward_batch, _ = _extend_batch(300, 2)
        with pytest.raises(RuntimeError, match="host prompt"):
            policy._host_pads_prompt(forward_batch)


def _serve_idle_extend(max_q: int):
    """An idle DP rank in an extend step: prepare_for_idle's empty batch (HOST_PADDED
    sampling, no rows), relabeled EXTEND and materialized as one dummy request of
    the busiest rank's tokens by prepare_mlp_sync_batch (materialize_dp_idle_extend),
    then ModelRunner's local count and the model's prep."""
    from sglang_tpu.experimental.sampling.sampling_batch_info import (
        HostPaddedSamplingInfo,
    )

    trace = _DeferredTrace()
    with _env(trace):
        policy = _policy()
        policy._engram_hasher = SimpleNamespace(max_ngram_size=_NGRAM)
        empty = torch.empty(0, dtype=torch.int64, device=_TPU)
        forward_batch = ForwardBatch(
            forward_mode=ForwardMode.IDLE,
            batch_size=0,
            input_ids=empty,
            req_pool_indices=empty.clone(),
            req_pool_indices_cpu=torch.empty(0, dtype=torch.int64),
            seq_lens=empty.clone(),
            seq_lens_cpu=torch.empty(0, dtype=torch.int64),
            seq_lens_sum=0,
            orig_seq_lens=torch.empty(0, dtype=torch.int32, device=_TPU),
            out_cache_loc=empty.clone(),
            positions=empty.clone(),
            return_logprob=False,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            sampling_info=object.__new__(HostPaddedSamplingInfo),
            spec_info=None,
            spec_algorithm=SpeculativeAlgorithm.DSPARK,
            mm_inputs=None,
            global_num_token_non_padded=torch.tensor(0, dtype=torch.int32).to(_TPU),
            global_num_token_non_padded_cpu=0,
        )
        with trace:
            # prepare_mlp_sync_batch: the relabel, the dummy request, its counts.
            forward_batch.forward_mode = ForwardMode.EXTEND
            assert policy.materialize_dp_idle_extend(forward_batch, max_q)
            forward_batch.orig_seq_lens = torch.tensor(
                [max_q], dtype=torch.int32, device=forward_batch.seq_lens.device
            )
            forward_batch.dp_padding_mode = DpPaddingMode.MAX_LEN
            forward_batch.is_extend_in_batch = True
            forward_batch.global_num_tokens_cpu = [max_q] * _DP
            forward_batch.original_global_num_tokens_cpu = [0] + [max_q] * (_DP - 1)
            forward_batch.global_num_tokens_gpu = torch.empty(
                _DP, dtype=torch.int64, device=_TPU
            )
            forward_batch.global_num_tokens_for_logprob_cpu = [1] * _DP
            forward_batch.global_num_tokens_for_logprob_gpu = torch.empty(
                _DP, dtype=torch.int64, device=_TPU
            )
            dcp.derive_local_num_token_non_padded(forward_batch)
            policy.model_runner.model.prepare_forward_batch(forward_batch)
    return trace, forward_batch


@pytest.mark.parametrize("max_q,bucket", [(300, 512), (1900, 2048)])
def test_idle_extend_rank_matches_warmup(max_q, bucket):
    """An idle DP rank synced into an extend launches warmup's prep program at the
    cut, and its Engram rows take warmup's branch (host rows padded to the bucket),
    not an unwarmed history gather."""
    served, forward_batch = _serve_idle_extend(max_q)
    warmed = _warm(ForwardMode.EXTEND, num_tokens=bucket, bs=_EXTEND_CAP, engram=True)
    assert _cut_program(served) == _cut_program(warmed)
    serve_rows, serve_program = _stage_extend_rows(served, forward_batch)
    warm_rows, warm_program = _stage_extend_rows(warmed, warmed.forwarded[0][2])
    assert serve_program is None and warm_program is None
    assert serve_rows.shape == warm_rows.shape


_DSPARK_WIDTH = 3 * _HIDDEN  # three captured layers (the fake model's)


def _host_padded_sampling(pbs: int, variant: str = "temperature"):
    """HOST_PADDED sampling at the batch bucket, as the spec worker builds it:
    temperature-only by default; "greedy" (every row), "mixed" (greedy and
    stochastic rows), "top_k", "seeded" for the modes the cut does not admit."""
    from sglang_tpu.experimental.sampling.sampling_batch_info import (
        HostPaddedSamplingInfo,
    )

    temperatures = torch.full((pbs, 1), 0.7)
    greedy = variant == "greedy"
    any_greedy = greedy or (variant == "mixed" and pbs > 1)
    if any_greedy:
        temperatures[0 if not greedy else slice(None)] = 1.0
    info = HostPaddedSamplingInfo(
        temperatures=temperatures,
        top_ps=torch.ones(pbs),
        top_ks=torch.full((pbs,), 2 if variant == "top_k" else -1, dtype=torch.int32),
        min_ps=torch.zeros(pbs),
        is_all_greedy=greedy,
        is_any_greedy=any_greedy,
        need_top_p_sampling=False,
        need_top_k_sampling=variant == "top_k",
        need_min_p_sampling=False,
        vocab_size=_VOCAB,
        device=_TPU,
        host_pad_bs=lambda bs: bs,
        real_batch_size=pbs,
        sampling_params_on_cpu=False,
    )
    if variant == "seeded":
        info.sampling_seed = torch.arange(pbs, dtype=torch.int64)
    return info


def _sample_runner(policy):
    """ModelRunner.sample's reads of its runner: the sampler, no observers."""
    from sglang.srt.model_executor.model_runner import ModelRunner

    runner = SimpleNamespace(
        sampler=policy.model_runner.sampler,
        sampling_observer=None,
        watermark_state=None,
        uocr_greedy_graph=None,
        canary_manager=None,
        ngram_embedding_manager=SimpleNamespace(
            update_after_decode=lambda **kwargs: None
        ),
    )
    runner._preprocess_logits = types.MethodType(ModelRunner._preprocess_logits, runner)
    return runner


def _serve_extend_sample(*, real_b: int, tokens: int, folded: bool):
    """Serving's extend tail on the target: the forward's outputs (buffers), the
    folded-row gather (hooks.drop_tpu_dsv41_folded_rows), then ModelRunner.sample
    through the spec worker's hook, the logits at the batch bucket off the cap."""
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang_tpu.hooks import experimental_spec
    from sglang_tpu.models.deepseek_v41 import hooks

    trace = _DeferredTrace()
    pbs = next(b for b in _BS_BUCKETS if b >= real_b)
    with _env(trace):
        policy = _policy()
        seq_lens = torch.empty(_EXTEND_CAP, dtype=torch.int64, device=_TPU)
        forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            sampling_info=_host_padded_sampling(pbs),
            seq_lens=seq_lens[:real_b],
            seq_lens_cpu=torch.full((real_b,), 7),
            ngram_embedding_info=None,
            return_logprob=False,
            top_logprobs_nums=None,
            token_ids_logprobs=None,
        )
        output = LogitsProcessorOutput(
            next_token_logits=torch.empty(
                (_EXTEND_CAP, _VOCAB), dtype=torch.float32, device=_TPU
            )[:pbs],
            hidden_states=torch.empty(
                (tokens, _DSPARK_WIDTH), dtype=torch.bfloat16, device=_TPU
            ),
        )
        with trace:
            if folded:
                hooks.drop_tpu_dsv41_folded_rows(
                    None,
                    logits_output=output,
                    folded=SimpleNamespace(
                        keep_rows=torch.arange(tokens - 5, dtype=torch.int64),
                        num_rows=tokens - 5,
                    ),
                )
            experimental_spec.sample_host_padded_grammar(
                ModelRunner.sample, _sample_runner(policy), output, forward_batch
            )
    # The compiled draw's execute materializes everything still pending.
    trace.draw = trace.flush()
    trace.programs.pop()
    return trace


def _warm_extend_sample():
    """Startup's builds of the same programs, op-level: the policy's folded-row
    gather warm at every extend bucket, and the spec worker's real extend sampling
    warmup (BaseSpecWorker._warmup_extend_sampling: every batch bucket and
    sampling variant), its D2H copies launching their values (the meta stand-in
    holds no data)."""
    from sglang_tpu.experimental.speculative import base_spec_worker

    trace = _DeferredTrace()

    @contextlib.contextmanager
    def no_d2h():
        # A D2H copy materializes its value (and drains what is queued before it).
        yield lambda value: trace.launch([value])

    with (
        _env(trace),
        tpu_envs.SGLANG_TPU_SAMPLE_DRAW_ROW_BUCKETS.override(False),
        patch.object(base_spec_worker, "eager_warmup", no_d2h),
    ):
        policy = _policy()
        worker = SimpleNamespace(
            target_worker=SimpleNamespace(model_runner=policy.model_runner),
            device=_TPU,
            _dp_attention=False,
            _relay_pad=False,
            _compile_policy=lambda: policy,
            _pad_bs=lambda bs: next(b for b in _BS_BUCKETS if b >= bs),
            sync_target_tokens=lambda ids: ids,
        )
        worker_cls = base_spec_worker.TpuSpecWorker
        for name in ("_warmup_sampling_info", "_warmup_extend_logits"):
            setattr(worker, name, types.MethodType(getattr(worker_cls, name), worker))
        with trace:
            policy._warm_folded_row_gather()
            worker_cls._warmup_extend_sampling(worker)
    return trace


@pytest.mark.parametrize("folded", [False, True])
@pytest.mark.parametrize("real_b,tokens", [(1, 512), (3, 1024), (2, 2048)])
def test_extend_sample_programs_equal_warmup(real_b, tokens, folded):
    """Group P: the extend's sample launches the folded-row gather (token bucket)
    and the temperature softmax (batch bucket) as programs warmup builds; no
    program carries the live request count (the dead positions op stays on the
    host)."""
    served = _serve_extend_sample(real_b=real_b, tokens=tokens, folded=folded)
    warmed = _warm_extend_sample()
    gathers = [p for p in warmed.programs if "index" in _op_names(p)]
    softmax = [p for p in warmed.programs if "_softmax" in _op_names(p)]
    served_gathers = [p for p in served.programs if "index" in _op_names(p)]
    served_softmax = [p for p in served.programs if "_softmax" in _op_names(p)]
    # Every served program is one warmup built: the gather when folded (at its
    # token bucket), the softmax at the batch bucket.
    assert len(served_gathers) == int(folded) and len(served_softmax) == 1
    assert len(served.programs) == len(served_gathers) + len(served_softmax)
    assert all(p in gathers for p in served_gathers)
    assert served_softmax[0] in softmax
    # What the draw's execute finds pending: the draw itself, nothing keyed by
    # the live request count (positions) or left over from the softmax / gather.
    leftover = set(_op_names(served.draw))
    assert not leftover & {"sub", "index", "_softmax"}


def _stage_cut(trace: _DeferredTrace, forward_batch):
    """The Engram shim's device-history stage (_forward_device_history) on the
    prepped batch, with a stand-in hash over the inputs the real one reads (slots,
    tokens, positions); the forward itself is not run."""
    from sglang_tpu.compilation.compiled_forward_shim import CompiledForwardShim

    def stage(input_ids, fb):
        req = fb.req_pool_indices.to(torch.int32)
        ids = input_ids.to(torch.int32)
        pos = fb.positions.to(torch.int32)
        words = (ids * 3 + pos).repeat_interleave(3) + req.sum()
        return (words, words + 1)

    owner = SimpleNamespace(
        stage=stage,
        # ENGRAM_STAGE_IN_VERIFY off: stage() serves (473c65139e calls this first).
        stage_in_verify=lambda input_ids, fb: None,
        num_layers=2,
        num_cols=3,
        history=torch.empty((128, _NGRAM - 1), dtype=torch.int32, device=_TPU),
    )
    launched = len(trace.programs)
    with (
        _env(trace),
        patch.object(CompiledForwardShim, "_forward", lambda self, *a, **k: None),
    ):
        shim = object.__new__(compile_policy._EngramCompiledForwardShim)
        shim.policy = _policy()
        with trace:
            shim._forward_device_history(
                owner,
                None,
                forward_batch.input_ids,
                forward_batch.positions,
                forward_batch,
            )
    return trace.programs[launched:]


@pytest.mark.parametrize("pad_b", [1, 4, 64])
def test_verify_engram_stage_is_not_cut(pad_b):
    """Group H skips the verify stage (its compiled stage / the merged verify
    boundary own it): no launch after a verify's stage, at warmup or in serving."""
    served, serve_batch = _serve_verify(pad_b, max(1, pad_b - 1))
    warmed = _warm(ForwardMode.TARGET_VERIFY, num_tokens=pad_b * _WIDTH, bs=pad_b)
    assert _stage_cut(served, serve_batch) == []
    assert _stage_cut(warmed, warmed.forwarded[0][2]) == []


@pytest.mark.parametrize("real_b", [1, 3])
def test_extend_engram_stage_is_cut_as_warmup_s(real_b):
    """Group H (extend only): the extend's hash and history commit launch as one
    program after the stage; with host padding its inputs are bucket buffers, so
    the program is warmup's, whatever the request count."""
    served, serve_batch, *_ = _serve_extend(300, real_b, 300)
    warmed = _warm(ForwardMode.EXTEND, num_tokens=512, bs=_EXTEND_CAP, engram=True)
    serve_stage = _stage_cut(served, serve_batch)
    warm_stage = _stage_cut(warmed, warmed.forwarded[0][2])
    assert len(serve_stage) == 1 and serve_stage == warm_stage


def _public_sample(
    *,
    cut: bool,
    mode: ForwardMode,
    pbs: int,
    real_b: int,
    folded: bool,
    variant: str = "temperature",
):
    """ModelRunner.sample with the spec worker's hook (what serving calls), on CPU
    tensors, the policy built with SGLANG_TPU_DSV41_LAUNCH_PREP_CUT on or off.
    Every CPU tensor counts as pending and launches are recorded, so the cuts run
    (CPU has no deferral: this checks values and which cuts fire, not TPU
    numerics). The global generator is seeded; requests are unseeded unless the
    variant says so. Returns the token ids, the probabilities written over the
    logits, the (gathered) hidden and the launches."""
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang_tpu.hooks import experimental_spec
    from sglang_tpu.models.deepseek_v41 import hooks

    launches = []
    with (
        _env(_DeferredTrace(), cut=cut),
        patch.object(
            fused_eager,
            "pending",
            lambda tensors: [t for t in tensors if isinstance(t, torch.Tensor)],
        ),
        patch.object(fused_eager, "submit", lambda t: launches.append(list(t))),
    ):
        policy = _policy()
        from sglang_tpu import sampler as tpu_sampler

        assert tpu_sampler.extend_sample_cut_enabled() is cut
        info = _host_padded_sampling(pbs, variant)
        info.device = "cpu"
        torch.manual_seed(0)
        logits = torch.randn(_EXTEND_CAP, _VOCAB)
        tokens = 512
        output = LogitsProcessorOutput(
            next_token_logits=logits[:pbs],
            hidden_states=torch.randn(tokens, _DSPARK_WIDTH).to(torch.bfloat16),
        )
        if folded:
            hooks.drop_tpu_dsv41_folded_rows(
                None,
                logits_output=output,
                folded=SimpleNamespace(
                    keep_rows=torch.randperm(tokens - 9), num_rows=tokens - 9
                ),
            )
        forward_batch = SimpleNamespace(
            forward_mode=mode,
            sampling_info=info,
            positions=torch.arange(pbs),
            seq_lens=torch.arange(10, 10 + real_b),
            seq_lens_cpu=torch.arange(10, 10 + real_b),
            ngram_embedding_info=None,
            return_logprob=False,
            top_logprobs_nums=None,
            token_ids_logprobs=None,
        )
        ids = experimental_spec.sample_host_padded_grammar(
            ModelRunner.sample, _sample_runner(policy), output, forward_batch
        )
    return ids, logits, output.hidden_states, launches


@pytest.mark.parametrize(
    "mode,pbs,real_b,folded,variant",
    [
        (ForwardMode.TARGET_VERIFY, 4, 4, False, "temperature"),
        (ForwardMode.EXTEND, 1, 1, False, "temperature"),
        (ForwardMode.EXTEND, 4, 3, False, "temperature"),
        (ForwardMode.EXTEND, 64, 37, False, "temperature"),
        (ForwardMode.EXTEND, 4, 3, True, "temperature"),
        (ForwardMode.EXTEND, 64, 64, True, "temperature"),
        (ForwardMode.EXTEND, 4, 3, True, "greedy"),
        (ForwardMode.EXTEND, 4, 3, True, "mixed"),
        (ForwardMode.EXTEND, 4, 3, False, "top_k"),
    ],
)
def test_public_sample_is_bitwise_unchanged_by_the_cut(
    mode, pbs, real_b, folded, variant
):
    """Through the entry serving calls, the cut flag changes no value: token ids,
    the probabilities over the logits rows and the gathered hidden are bitwise
    equal with the flag on and off. The cuts fire only for the admitted sample (a
    temperature-only extend); greedy, mixed greedy / stochastic and filtered
    samples take the plain path (a seeded one too: test_cut_admission)."""
    kw = dict(mode=mode, pbs=pbs, real_b=real_b, folded=folded, variant=variant)
    *on, on_launches = _public_sample(cut=True, **kw)
    *off, off_launches = _public_sample(cut=False, **kw)
    for a, b in zip(on, off):
        assert a.dtype == b.dtype and torch.equal(a, b)
    admitted = mode == ForwardMode.EXTEND and variant == "temperature"
    # The forward-tail cut, then the softmax cut.
    assert len(on_launches) == (2 if admitted else 0)
    assert off_launches == []


@pytest.mark.parametrize(
    "variant,admitted",
    [
        ("temperature", True),
        ("greedy", False),
        ("mixed", False),
        ("top_k", False),
        ("seeded", False),
    ],
)
def test_cut_admission(variant, admitted):
    """The softmax cut admits only the sample warmup builds (temperature-only, all
    stochastic, unseeded, over the full batch-bucket rows); live-row logits too few
    for the sampling rows (an eager multimodal head) are refused as well."""
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang_tpu.sampler import TpuSampler

    info = _host_padded_sampling(4, variant)
    full = LogitsProcessorOutput(next_token_logits=torch.zeros(4, _VOCAB))
    live = LogitsProcessorOutput(next_token_logits=torch.zeros(3, _VOCAB))
    assert TpuSampler.admits_cut(info, full) is admitted
    assert not TpuSampler.admits_cut(info, live)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
