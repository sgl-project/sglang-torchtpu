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

import collections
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
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu import fused_eager
from sglang_tpu.compilation import compiled_forward_shim as shim
from sglang_tpu.compilation import decoder_compile_policy as dcp
from sglang_tpu.compilation.bucketer import Bucketer
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.hooks.fused_ep_live_rows import lower_local_count
from sglang_tpu.models.deepseek_v41 import compile_policy

register_cpu_ci(est_time=80, suite="base-a-test-cpu")

_TPU = torch.device("meta")
_VOCAB, _HIDDEN, _PAD_ID = 64, 8, 3
_DP = 8  # set per test by _attention_dp (8 and 16)
_SERVE_RANK = 0  # the serving rank, set per test by _serving_rank (first and last)
# DSpark verify width (verify buckets 6 .. 384).
_WIDTH = 6
# c4-like and c256-like decode batch buckets per DP rank (largest: 64 rows).
_BS_BUCKETS = (1, 2, 4, 8, 16, 32, 64)
_TOKEN_BUCKETS = (64, 128, 256, 512, 1024, 2048)


@pytest.fixture(autouse=True, params=(8, 16), ids=("dp8", "dp16"))
def _attention_dp(request, monkeypatch):
    """Every replay at attention DP 8 (4 chips) and 16 (8 chips, 2 hosts): the
    launch-prep flags serve both, so warmup's programs must equal serving's at each."""
    monkeypatch.setitem(globals(), "_DP", request.param)


@pytest.fixture(autouse=True, params=("first", "last"))
def _serving_rank(request, monkeypatch, _attention_dp):
    """Serving on global rank 0 and on the last rank (15 at DP 16: the second host),
    each against warmup on rank 0: no rank index may reach a prep program."""
    monkeypatch.setitem(
        globals(), "_SERVE_RANK", 0 if request.param == "first" else _DP - 1
    )


def _per_rank(own, other):
    """A per-rank count list with the serving rank's own count at its index."""
    counts = [other] * _DP
    counts[_SERVE_RANK] = own
    return counts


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
        # D2H model, off unless a test sets d2h = []: a device-to-host copy
        # drains the live queue (recorded here: the drained program or None) and
        # returns the host values register() gave its storage (zeros otherwise:
        # the meta stand-in holds no data).
        self.d2h: list | None = None
        self._host_values: dict[int, torch.Tensor] = {}

    def register(self, t: torch.Tensor, values: torch.Tensor) -> None:
        """``values`` are the data of device tensor ``t`` (contiguous, offset 0)."""
        assert t.is_contiguous() and t.storage_offset() == 0
        self._host_values[_storage(t)] = values.reshape(-1).to(t.dtype)

    def _d2h_source(self, func, args, kwargs):
        packet = func.overloadpacket
        if packet is torch.ops.aten._to_copy:
            src = args[0]
            device = kwargs.get("device")
            if (
                isinstance(src, torch.Tensor)
                and src.device == _TPU
                and device is not None
                and torch.device(device).type == "cpu"
            ):
                return src
        if packet is torch.ops.aten.copy_:
            dst, src = args[0], args[1]
            if (
                isinstance(src, torch.Tensor)
                and src.device == _TPU
                and dst.device.type == "cpu"
            ):
                return src
        return None

    def _host_value(self, src: torch.Tensor) -> torch.Tensor:
        flat = self._host_values.get(_storage(src))
        if flat is None:
            return torch.zeros(src.shape, dtype=src.dtype)
        return flat.as_strided(src.shape, src.stride(), src.storage_offset()).clone()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if self.d2h is not None:
            src = self._d2h_source(func, args, kwargs)
            if src is not None:
                self.d2h.append(self.drain())
                host = self._host_value(src)
                if func.overloadpacket is torch.ops.aten.copy_:
                    return args[0].copy_(host)
                dtype = kwargs.get("dtype")
                return host if dtype is None else host.to(dtype)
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
        return self._launch_roots(roots)

    def drain(self) -> list[tuple] | None:
        """A D2H read: every live deferred op issued so far as one program (dead
        ops dropped, constants only where an op reads them), as TorchTPU's
        materialization takes its queue."""
        return self._launch_roots(
            [
                op
                for op in self.ops
                if not op.launched and op.name not in _CONSTANT_OPS and self._live(op)
            ]
        )

    def _launch_roots(self, roots: list[_Op]) -> list[tuple] | None:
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
        # The verify block (DFlashVerifyInput.draft_token_num), as warmup's dummy
        # verify input and serving's carry it.
        self.draft_token_num = _WIDTH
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
    rank: int = 0,
    tp8: bool = False,
):
    """DP attention (_DP ranks, global rank ``rank``), the cut flag, and submit as the
    trace's launch.
    ``live_rows``: fused EP routes a verify's live rows only (the recipes'
    SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS, with its set_local_num_token_non_padded hook).
    ``tp8``: layout 2 instead: the TP8 layout (tp 8, attention TP 8 on global rank
    ``rank``, attention DP 1, no DP attention, MoE EP 4) with host Engram (Engram
    HBM off, no device history)."""

    with contextlib.ExitStack() as stack:
        stack.enter_context(tpu_envs.SGLANG_TPU_DSV41_LAUNCH_PREP_CUT.override(cut))
        stack.enter_context(tpu_envs.SGLANG_TPU_DP_COUNT_CACHE.override(False))
        # Precompile calls the forward synchronously (its stand-in stops there).
        stack.enter_context(srt_envs.SGLANG_DIRECT_COMPILE_ASYNC.override(False))
        stack.enter_context(tpu_envs.SGLANG_TPU_DSV41_HOST_PAD_PREP.override(host_pad))
        # The extend sample / stage cuts (their own items): on with the base flags
        # unless a case says otherwise (the TP8 layout refuses the sample cut).
        base = cut and host_pad
        if tp8 and sample_cut is None:
            sample_cut = False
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
            tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.override(not tp8)
        )
        if tp8:
            stack.enter_context(tpu_envs.SGLANG_TPU_DSV41_TP8_LAYOUT.override(True))
            stack.enter_context(tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM.override("off"))
            stack.enter_context(
                patch("sglang_tpu.attn_tp_runtime._serves_dsv41", return_value=True)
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
        # The served deployment (DSpark on the TPU spec worker, DP8 / EP8 or DP16 /
        # EP16): the flags refuse any other.
        override = get_context().override_server_args(
            **(
                dict(tp_size=8, dp_size=1, attn_dp_size=1, ep_size=4, page_size=1)
                if tp8
                else dict(
                    tp_size=_DP, dp_size=1, attn_dp_size=_DP, ep_size=_DP, page_size=1
                )
            )
        )
        override.install()
        stack.callback(override.restore)
        stack.enter_context(
            get_parallel().override(
                tp_rank=rank,
                attn_dp_rank=0 if tp8 else rank,
                attn_tp_rank=rank if tp8 else 0,
                # The sampler's TP sync groups (the extend sample's draw).
                tp_group=SimpleNamespace(device_group=None),
                attn_tp_group=SimpleNamespace(device_group=None),
            )
        )
        for target in (
            "sglang.srt.layers.dp_attention.is_dp_attention_enabled",
            "sglang_tpu.compilation.decoder_compile_policy.is_dp_attention_enabled",
        ):
            stack.enter_context(patch(target, return_value=not tp8))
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


def _embed_cut(trace: _DeferredTrace) -> tuple[list[tuple], list[tuple]]:
    """The last two launches: the id clamp's (with the prep before it) and the
    prep cut's, whose embedding gather reads the clamp's launched ids."""
    assert len(trace.programs) >= 2, trace.programs
    clamp, gather = trace.programs[-2:]
    assert "where" in _op_names(clamp) and "embedding" not in _op_names(clamp)
    assert "where" not in _op_names(gather)
    assert all(x[0] != "op" for op in gather if op[0] == "embedding" for x in op[1])
    return clamp, gather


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


def _launch_between_clamp_and_embed(trace: _DeferredTrace, policy) -> None:
    """The modelled trigger of DP8 c40's in-window split: a launch of the whole
    deferred queue (another thread's launch or a host read) landing between the
    outside-graph embedding's id clamp and its gather: every live deferred op
    issued so far as one program (_DeferredTrace.drain, the D2H model)."""
    embed = policy._embed

    def launched_then_embed(ids):
        trace.drain()
        return embed(ids)

    policy._embed = launched_then_embed


def _serve_verify(pad_b: int, real_b: int, *, launch_between: bool = False, **env):
    """Serving's verify, from the worker's bucket batch to the prep's cut."""
    from sglang_tpu.models.deepseek_v41.fused_ep_op import set_live_verify_rows

    trace = _DeferredTrace()
    with _env(trace, rank=_SERVE_RANK, **env):
        policy = _policy()
        if launch_between:
            _launch_between_clamp_and_embed(trace, policy)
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
    _assert_forward_takes_the_batch_inputs(warmed)
    # Serving's sources are buffers: its only launches are the id clamp's cut and
    # the prep's, the same as warmup's last two.
    assert served.programs == warmed.programs[-2:]
    clamp, gather = _embed_cut(served)
    # The prep (the local count's clamp unless fused EP's live rows built it on
    # the host) with the id clamp, then the embedding over the launched ids, with
    # the DP counts (deferred constants, launched where the cut requests them).
    names = _op_names(clamp)
    assert ("clamp" in names) is not live_rows
    assert "constant_pad_nd" not in names and "full" not in names
    assert _op_names(gather) == ["embedding", "full", "full"]


def _serve_draft(pad_b: int, real_b: int, *, launch_between: bool = False):
    """Serving's DSpark draft-rows forward (forward_draft_rows): a TARGET_VERIFY batch
    of the draft at the bucket, its local count a cached device scalar."""
    trace = _DeferredTrace()
    with _env(trace, draft=True, rank=_SERVE_RANK):
        policy = _policy(draft=True)
        if launch_between:
            _launch_between_clamp_and_embed(trace, policy)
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


def _programs(trace: _DeferredTrace) -> set:
    return {tuple(program) for program in trace.programs}


def _serve_embed_path(path: str, pad_b: int, *, launch_between: bool):
    real_b = max(pad_b - 1, 1)
    if path == "draft":
        return _serve_draft(pad_b, real_b, launch_between=launch_between)
    return _serve_verify(pad_b, real_b, launch_between=launch_between)[0]


def _warm_embed_path(path: str, pad_b: int):
    return _warm(
        ForwardMode.TARGET_VERIFY,
        num_tokens=pad_b * _WIDTH,
        bs=pad_b,
        draft=path == "draft",
    )


@pytest.fixture
def _q5(monkeypatch):
    """The DSV4.1 DSpark recipes' block width 5 (DP8 c40: draft q5, b1 ...)."""
    monkeypatch.setitem(globals(), "_WIDTH", 5)


@pytest.mark.parametrize("path", ["draft", "target"])
@pytest.mark.parametrize("launch_between", [False, True], ids=("steady", "launch"))
@pytest.mark.parametrize("pad_b", _BS_BUCKETS)
def test_embed_programs_are_warmups_with_a_launch_between_clamp_and_embed(
    path, launch_between, pad_b, _q5
):
    """The outside-graph embedding launches its id clamp on its own (with the prep
    pending before it), so the gather (with the DSpark draft's hc_mult repeat) is
    a program over the launched ids at every bucket. A queue launch between the
    clamp and the gather in serving then finds nothing deferred: serving, with
    or without it, launches only programs warmup built."""
    warmed = _warm_embed_path(path, pad_b)
    served = _serve_embed_path(path, pad_b, launch_between=launch_between)
    assert _programs(served) <= _programs(warmed)
    clamp, gather = _embed_cut(served)
    want = ["embedding", "repeat"] if path == "draft" else ["embedding"]
    assert [n for n in _op_names(gather) if n != "full"] == want
    assert _embed_cut(warmed) == (clamp, gather)


@pytest.mark.parametrize("path", ["draft", "target"])
@pytest.mark.parametrize("pad_b", _BS_BUCKETS)
def test_without_the_clamp_cut_a_launch_between_compiles_unwarmed_programs(
    path, pad_b, _q5
):
    """Without the cut, warmup and a steady serving step fuse clamp and gather into
    one prep program; a launch between them in serving cuts it into a clamp
    program and a gather program warmup never built (DP8 c40's in-window
    ``where`` + ``copy__as_strided``)."""
    with patch.object(
        compile_policy.DeepseekV4DecoderTpuCompilePolicy,
        "_cut_id_clamp",
        lambda self, ids: None,
    ):
        warmed = _warm_embed_path(path, pad_b)
        steady = _serve_embed_path(path, pad_b, launch_between=False)
        split = _serve_embed_path(path, pad_b, launch_between=True)
    assert _programs(steady) <= _programs(warmed)
    fused = _op_names(_cut_program(steady))
    assert "where" in fused and "embedding" in fused
    unwarmed = [
        _op_names(p) for p in split.programs if tuple(p) not in _programs(warmed)
    ]
    assert any("where" in n and "embedding" not in n for n in unwarmed), unwarmed
    assert any("embedding" in n and "where" not in n for n in unwarmed), unwarmed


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
    with _env(trace, rank=_SERVE_RANK, **env):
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
            forward_batch.original_global_num_tokens_cpu = _per_rank(real_q, max_q)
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
    assert served.programs[-2:] == warmed.programs[-2:]
    clamp, gather = _embed_cut(served)
    names = _op_names(clamp) + _op_names(gather)
    # No device padding and no device DP counts: uploads of host-padded fields.
    assert "constant_pad_nd" not in names and "full" not in names
    assert _op_names(gather) == ["embedding"]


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
    # Each rule alone: an unserved DP size at attention TP 1, and attention TP 2 at a
    # served DP size (the 8-chip DP8 / TP2 shape).
    "attention_dp": (
        {},
        {"tp_size": 4, "attn_dp_size": 4, "ep_size": 4},
        {},
        "attention is not DP 8 or 16",
    ),
    "attention_tp": (
        {},
        {"tp_size": 16, "attn_dp_size": 8, "ep_size": 16},
        {},
        "attention is not DP 8 or 16 with attention TP 1",
    ),
    "ep": ({}, {"ep_size": 1}, {}, "MoE is not EP"),
    "pp": ({}, {"pp_size": 2}, {}, "pipeline parallelism"),
    "cp": ({}, {"attn_cp_size": 2}, {}, "context parallelism"),
    "mixed_chunk": ({}, {"enable_mixed_chunk": True}, {}, "mixed chunk"),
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


def test_extend_cuts_stay_off_without_their_own_flags():
    """Warm B's base flags alone (every c4 stack's lane a) engage neither extend cut:
    no sample-cut switch, no stage cut; each extend cut engages only with its own
    flag."""
    from sglang_tpu import sampler as tpu_sampler

    for sample, stage in ((False, False), (True, False), (False, True)):
        with (
            _env(_DeferredTrace(), sample_cut=sample, stage_cut=stage),
            # An Engram target (the stage cut needs a hasher to stage with).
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


@pytest.mark.parametrize(
    "history,hbm", [(True, "all"), (False, "all"), (True, "off"), (False, "off")]
)
def test_extend_stage_cut_is_admitted_without_the_device_history(history, hbm):
    """SGLANG_TPU_DSV41_EXTEND_STAGE_CUT cuts only in _forward_device_history: the
    history needs both its flag and HBM Engram layers (ENGRAM_HBM != off). Without
    either (host Engram) it is a no-op, not a refusal: the policy still builds."""
    with (
        _env(_DeferredTrace(), stage_cut=True),
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.override(history),
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM.override(hbm),
        # Admit the prep flags without the history (the TP8 layout, host Engram).
        patch.object(compile_policy, "_tp8_layout_host_engram", return_value=True),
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
        assert policy._extend_stage_cut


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
def test_flags_refuse_outside_the_served_deployment(case):
    """Outside DeepSeek-V4.1 DSpark on the TPU spec worker at DP8 / DP16 (no PP, CP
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
    # The served deployment constructs.
    with _env(_DeferredTrace()):
        _policy()


@pytest.mark.parametrize("host_pad", [False, True])
def test_host_rows_are_not_a_direct_compile_input(host_pad):
    """Host padding keeps an extend's Engram predecessor rows on the host, and the
    device history's stage consumes them before the compiled forward:
    direct_compile must not take them as an input (it rejects host tensors, and
    precompile fails on exactly this). Off, the inputs are unchanged."""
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
    warmup's extend (precompile fails on host Engram rows)."""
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
    No host tensor survives as a graph input (precompile fails on the host Engram
    rows; the stand-in forward hid it from the earlier tests)."""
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


# The c64 recipe: attention DP pins an
# extend's request bucket at the bs cap (_EXTEND_CAP: 64 there, the host rows
# (64, 3) of its log), --prefill-max-requests 4 caps an extend's live requests,
# 2048-token chunks per rank, 1M context. No SGLANG_TPU_DSV41_HOST_PAD_PREP.
_PREFILL_MAX_REQUESTS = 4
_CHUNK = 2048
_CONTEXT = 1 << 20


def _folded_engram_rows(live: int, hits: int, prefix: int) -> torch.Tensor:
    """The V4.1 TPU fold (hooks.fold_tpu_dsv41_encoder_replay around core's
    _fold_batch) of a ``live``-request extend whose first ``hits`` requests resume
    ``prefix`` cached tokens (a radix hit or a requeued chunked prompt: each
    replays min(prefix, 128) rows), the others fresh; the prompt on the device
    (no host padding, as the c64 recipe) and the Engram device history consuming
    the rows. Returns the folded batch's predecessor rows."""
    from sglang.srt.model_executor import encoder_swa_replay
    from sglang_tpu.models.deepseek_v41 import engram_host, hooks

    fresh = 64
    prefixes = [prefix] * hits + [0] * (live - hits)
    extends = [_CHUNK // (2 * live)] * hits + [fresh] * (live - hits)
    slots = list(range(1, live + 1))
    width = max(p + n for p, n in zip(prefixes, extends))
    req_to_token = torch.arange(width, dtype=torch.int32).repeat(live + 1, 1)
    tokens = sum(extends)
    # The real EngramHasher.history_row (clamp included) at the harness's n-gram
    # size (its whole warm/serve model shares it; production's n = 4 -> [64, 3]
    # takes the same path: the row width only follows n - 1).
    from sglang.srt.layers.engram import EngramHasher

    ngram = _NGRAM
    hasher = SimpleNamespace(max_ngram_size=ngram)
    hasher.history_row = types.MethodType(EngramHasher.history_row, hasher)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        reqs=[
            SimpleNamespace(full_untruncated_fill_ids=range(7 * s, 7 * s + p + n))
            for s, p, n in zip(slots, prefixes, extends)
        ],
        req_pool_indices=torch.tensor(slots).to(_TPU),
        req_pool_indices_cpu=torch.tensor(slots),
        prefix_lens=prefixes,
        extend_lens=extends,
        extend_num_tokens=tokens,
        input_ids=torch.empty(tokens, dtype=torch.int64, device=_TPU),
        out_cache_loc=torch.empty(tokens, dtype=torch.int32, device=_TPU),
        prefill_input_ids_cpu=None,
        extend_logprob_start_lens=None,
        # The scheduler's rows (the host-rows hasher), at the live request count.
        engram_history=torch.zeros((live, ngram - 1), dtype=torch.int32),
    )
    pool_cls = type("Pool", (), {})
    runner = SimpleNamespace(
        device=_TPU,
        model=SimpleNamespace(model=SimpleNamespace(engram_hasher=hasher)),
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
        token_to_kv_pool=pool_cls(),
    )
    rows = [
        (i, p - encoder_swa_replay.replay_len(p), p)
        for i, p in enumerate(prefixes)
        if p
    ]
    with (
        tpu_envs.SGLANG_TPU_DSV41_HOST_PAD_PREP.override(False),
        patch(
            "sglang.srt.runtime_context.get_platform",
            return_value=SimpleNamespace(is_tpu=True),
        ),
        patch(
            "sglang_tpu.models.deepseek_v41.memory_pool.DSV41TPUTokenToKVPool",
            pool_cls,
        ),
        patch.object(
            engram_host,
            "device_history",
            lambda h: object() if h is hasher else None,
        ),
    ):
        folded = hooks.fold_tpu_dsv41_encoder_replay(
            encoder_swa_replay._fold_batch, batch=batch, runner=runner, rows=rows
        )
    # Each request's n - 1 tokens before its folded start (the replay's start).
    expected = [
        hasher.history_row(
            list(r.full_untruncated_fill_ids[max(0, s - (ngram - 1)) : s])
        )
        for r, s in zip(batch.reqs, folded.batch.prefix_lens)
    ]
    rows_out = folded.batch.engram_history
    if rows_out.device.type == "cpu":
        assert rows_out.tolist() == expected
    return rows_out


def _reachable_fold_cases():
    """Every folded extend the c64 recipe serves, by what can shape its Engram
    rows: live requests 1..--prefill-max-requests, hit requests among them, and
    the cached prefix (64 replays 64 rows; a chunk boundary, a 64-token SWA prefix
    tail, and the 1M context's last chunk replay 128). The prefix, the replay
    count and the chunk do not reach the rows' shape [live, n - 1]; they are swept
    to show it."""
    for live in range(1, _PREFILL_MAX_REQUESTS + 1):
        for hits in range(1, live + 1):
            for prefix in (64, _CHUNK, 3 * _CHUNK + 64, _CONTEXT - _CHUNK):
                yield live, hits, prefix


def test_folded_engram_rows_compile_nothing_warmup_does_not():
    """Shape census of a folded extend's Engram rows (c64 recipe: 9
    post-warmup programs, tt_jit_new_zeros + tt_jit_cat per live count 1..4 and one
    tt_jit_clamp_max at the bucket, each at the first fold of that count). Every
    reachable fold's rows reach the device history as a host pad and a bucket
    upload, launching no program warmup has not: before the fix the fold uploaded
    them at the live count and the history padded them on the device (new_zeros
    [64 - live, n - 1], cat, clamp_max per count), which warmup (no rows: a
    history gather) never launches."""
    warmed = _warm(
        ForwardMode.EXTEND,
        num_tokens=_CHUNK,
        bs=_EXTEND_CAP,
        engram=True,
        host_pad=False,
        cut=False,
    )
    _, warm_program = _stage_extend_rows(warmed, warmed.forwarded[0][2])
    warmed_set = [None, warm_program]
    unwarmed = {}
    for live, hits, prefix in _reachable_fold_cases():
        rows = _folded_engram_rows(live, hits, prefix)
        trace = _DeferredTrace()
        forward_batch = SimpleNamespace(
            req_pool_indices=torch.arange(_EXTEND_CAP), engram_history=rows
        )
        served_rows, program = _stage_extend_rows(trace, forward_batch)
        assert tuple(served_rows.shape) == (_EXTEND_CAP, _NGRAM - 1)
        if program not in warmed_set:
            unwarmed.setdefault(tuple(_op_names(program)), []).append(
                (live, hits, prefix)
            )
    assert not unwarmed, unwarmed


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
    with _env(trace, rank=_SERVE_RANK):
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
            forward_batch.original_global_num_tokens_cpu = _per_rank(0, max_q)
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


def _serve_extend_sample(
    *, real_b: int, tokens: int, folded: bool, variant: str = "temperature"
):
    """Serving's extend tail on the target: the forward's outputs (buffers), the
    folded-row gather (hooks.drop_tpu_dsv41_folded_rows), then ModelRunner.sample
    through the spec worker's hook, the logits at the batch bucket off the cap."""
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang_tpu.hooks import experimental_spec
    from sglang_tpu.models.deepseek_v41 import hooks

    trace = _DeferredTrace()
    pbs = next(b for b in _BS_BUCKETS if b >= real_b)
    with _env(trace, rank=_SERVE_RANK):
        policy = _policy()
        seq_lens = torch.empty(_EXTEND_CAP, dtype=torch.int64, device=_TPU)
        forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            sampling_info=_host_padded_sampling(pbs, variant),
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


def _warm_extend_sample(
    *, relay_pad: bool = False, materialized=None, positions_live=None
):
    """Startup's builds of the same programs, op-level: the policy's folded-row
    gather warm at every extend bucket, and the spec worker's real extend sampling
    warmup (BaseSpecWorker._warmup_extend_sampling: every batch bucket and
    sampling variant), its D2H copies launching their values (the meta stand-in
    holds no data). ``materialized`` collects the values warmup copies out."""
    from sglang_tpu.experimental.speculative import base_spec_worker

    trace = _DeferredTrace()
    refs = []  # device positions handed to the sampler (positions_live)

    @contextlib.contextmanager
    def no_d2h():
        # A D2H copy materializes its value (and drains what is queued before it).
        def materialize(value):
            if materialized is not None:
                # With whether its storage was still pending (a deferred op).
                materialized.append((value, trace.is_pending(value)))
            if positions_live is not None:
                positions_live.append(any(r() is not None for r in refs))
            trace.launch([value])

        yield materialize

    with (
        _env(trace),
        tpu_envs.SGLANG_TPU_SAMPLE_DRAW_ROW_BUCKETS.override(False),
        patch.object(base_spec_worker, "eager_warmup", no_d2h),
        patch.object(base_spec_worker, "spec_int_dtype", lambda: torch.int32),
    ):
        policy = _policy()
        worker = SimpleNamespace(
            target_worker=SimpleNamespace(model_runner=policy.model_runner),
            device=_TPU,
            _dp_attention=False,
            _relay_pad=relay_pad,
            _compile_policy=lambda: policy,
            _pad_bs=lambda bs: next(b for b in _BS_BUCKETS if b >= bs),
            sync_target_tokens=lambda ids: ids,
            _sync_target_tokens_at_cap=lambda ids: torch.nn.functional.pad(
                ids, (0, _EXTEND_CAP - ids.shape[0])
            ),
            _relay_extend_tokens=lambda ids: torch.nn.functional.pad(
                ids, (0, _EXTEND_CAP - ids.shape[0])
            ).to(torch.int32),
            _spec_int_dtype=torch.int32,
        )
        worker_cls = base_spec_worker.TpuSpecWorker
        for name in ("_warmup_sampling_info", "_warmup_extend_logits"):
            setattr(worker, name, types.MethodType(getattr(worker_cls, name), worker))
        if positions_live is not None:
            runner = policy.model_runner
            real_sampler = runner.sampler

            class _Spy:
                def __getattr__(self, name):
                    return getattr(real_sampler, name)

                def __call__(self, *args, **kwargs):
                    if args[-1].device == _TPU:
                        refs.append(weakref.ref(args[-1]))
                    return real_sampler(*args, **kwargs)

            runner.sampler = _Spy()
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


@pytest.mark.parametrize("variant", ["greedy"])
@pytest.mark.parametrize("real_b,tokens", [(1, 512), (2, 1024), (4, 512)])
def test_uncut_extend_launches_the_folded_gather_on_its_own(real_b, tokens, variant):
    """DP8 c16 real acceptance (greedy): a prefix-hit extend's folded-row
    gather joined greedy's eager argmax and the relay pad's cast as one program
    per (token bucket, batch bucket) that warmup never builds (tt_jit_to_copy,
    T 512 / 1024 x k 1 / 2 / 4). An extend sample the cuts don't admit still
    launches the gather first, as its own warmed program."""
    served = _serve_extend_sample(
        real_b=real_b, tokens=tokens, folded=True, variant=variant
    )
    warmed = _warm_extend_sample()
    gathers = [p for p in warmed.programs if "index" in _op_names(p)]
    served_gathers = [p for p in served.programs if "index" in _op_names(p)]
    assert len(served_gathers) == 1, [_op_names(p) for p in served.programs]
    assert served_gathers[0] in gathers
    # The gather is a program of its own: nothing sampled joins it, and nothing
    # gathered is left for the draw.
    assert not set(_op_names(served_gathers[0])) & {"argmax", "_softmax"}
    assert "index" not in _op_names(served.draw)


@pytest.mark.parametrize("real_b,tokens", [(1, 512), (2, 2048)])
def test_extend_cut_softmax_is_warmed_when_unread_fills_queue(
    real_b, tokens, monkeypatch
):
    """DP8 c4 serving compiles at pbs 1 and 2: TorchTPU launches
    an unread fill with the program issued after it (the meta trace above never
    queues one). Modelled so, warmup's device positions fill joined the cut
    softmax as an extra output; serving's cut passes host positions. Warmup
    now passes the host form to a cut sample, so the programs match."""
    monkeypatch.setattr(
        __import__(__name__, fromlist=["_CONSTANT_OPS"]), "_CONSTANT_OPS", frozenset()
    )
    served = _serve_extend_sample(real_b=real_b, tokens=tokens, folded=True)
    warmed = _warm_extend_sample()
    softmax = [p for p in warmed.programs if "_softmax" in _op_names(p)]
    served_softmax = [p for p in served.programs if "_softmax" in _op_names(p)]
    assert len(served_softmax) == 1 and served_softmax[0] in softmax


def test_relay_pad_warms_the_cap_token_trims_of_a_launched_buffer():
    """Relay pad's extend trims the launched cap tokens (carried int32) to the
    sampled rows, then the live rows, and the scheduler copies them out (DP8 c4:
    the first bs-2 extend compiled tt_jit_to_copy_as_strided):
    warmup copies out those views of a submitted int32 cap buffer for every bs."""
    materialized = []
    _warm_extend_sample(relay_pad=True, materialized=materialized)
    trims = [
        (t.shape[0], pending)
        for t, pending in materialized
        if t.dtype == torch.int32
        and t.dim() == 1
        and t.storage_offset() == 0
        and t.untyped_storage().nbytes() == _EXTEND_CAP * 4
        and t.shape[0] < _EXTEND_CAP
    ]
    assert {bs for bs, _ in trims} == set(range(1, _EXTEND_CAP)), trims
    # Every copy-out is a slice of a launched buffer, not of a pending fill.
    assert not any(pending for _, pending in trims), trims


def test_warmup_drops_device_positions_at_the_sampler_return():
    """A device positions fill the sampler did not read dies at its return, as
    serving's argument does: alive, TorchTPU would launch it with the draw's
    tail (greedy: zeros + argmax, a program serving never runs)."""
    live = []
    _warm_extend_sample(relay_pad=True, positions_live=live)
    assert live and not any(live)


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
    # The forward-tail cut, then the softmax cut; an extend the cuts don't admit
    # still launches the forward's tail (the folded-row gather) on its own.
    extend = mode == ForwardMode.EXTEND
    assert len(on_launches) == (2 if admitted else 1 if extend else 0)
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


# Layout 2 (the TP8 layout) with host Engram: the launch-prep flags are admitted
# there (compile_policy._attn_tp_host_cut_layout, _tp8_layout_host_engram). One
# group of 8 ranks, no DP attention: every rank builds the same host state and
# runs the same prep, so warmup on rank 0 must equal serving on each of the 8.
_TP8_RANKS = range(8)


# A numerically faithful host Engram: the real HostEngramCoordinator (NumPy
# hash / pack, CPU upload slots) over a real core EngramHasher (CPU torch
# fallback) with small tables (test_dsv41_host_overlap's, the token map widened
# to this world's vocab). Its history holds every request slot plus the pad row.
_ENGRAM_SLOTS = 8
_ENGRAM_TABLES = dict(
    token_map=(torch.arange(_VOCAB) * 5 + 3) % 8,
    multipliers=torch.tensor(
        [[100000000000000003, 13, 31], [7, 99999999999999999, 19]]
    ),
    primes=torch.tensor([[[11, 13], [17, 19]], [[23, 29], [31, 37]]]),
    offsets=torch.tensor([[0, 11, 24, 41], [0, 23, 52, 83]]),
)
_ENGRAM_PAD = 3


def _engram_hasher(history: torch.Tensor):
    """A core EngramHasher (as from_config builds it, minus the tokenizer) with
    ``history`` as its host history."""
    from sglang.srt.layers.engram import EngramHasher

    hasher = object.__new__(EngramHasher)
    torch.nn.Module.__init__(hasher)
    hasher.max_ngram_size = _NGRAM
    hasher.pad_id = _ENGRAM_PAD
    for name, value in _ENGRAM_TABLES.items():
        hasher.register_buffer(name, value.clone(), persistent=False)
    hasher.image_token_id = None
    hasher.history = history
    hasher.pad_row = _ENGRAM_SLOTS
    hasher._cpu_hash_params = None
    return hasher


def _engram_coordinator(hasher):
    """The host coordinator over two shared host tables (staging on the CPU)."""
    from sglang_tpu.models.deepseek_v41.engram_host import HostEngramCoordinator

    embeddings = []
    for layer in (0, 1):
        gen = torch.Generator().manual_seed(layer + 3)
        weight = torch.randint(0, 127, (130, 128), dtype=torch.uint8, generator=gen)
        scale = torch.randint(100, 140, (130, 4), dtype=torch.uint8, generator=gen)
        embeddings.append(
            (
                layer,
                SimpleNamespace(
                    weight=weight.view(torch.float8_e4m3fn),
                    scale=scale.view(torch.float8_e8m0fnu),
                    dim=128,
                    mxfp4=False,
                    row_start=0,
                    _shared=True,
                    host_table=SimpleNamespace(layout="shared"),
                    tpu_hash_index=layer,
                    tpu_hbm_op=None,
                ),
            )
        )
    return HostEngramCoordinator(hasher, embeddings, "cpu")


def _history0() -> torch.Tensor:
    """The host history every rank holds before the step (shm-synced scheduler)."""
    gen = torch.Generator().manual_seed(11)
    return torch.randint(0, 8, (_ENGRAM_SLOTS + 1, _NGRAM - 1), generator=gen).to(
        torch.int32
    )


# The previous verify's commit, queued by update_after_verify
# (tpu_dsv41_defer_engram_commit) and still pending at this step: its verify ids
# [bs, W] (anchor + drafts), slots and accepted lengths, outputs of that step's
# programs (device buffers). Slots 5 / 6, every length > 0.
_PREV_COMMIT = dict(
    verify_ids_2d=torch.tensor([[1, 2, 3, 4, 5, 6], [7, 6, 5, 4, 3, 2]]),
    req_pool_indices=torch.tensor([5, 6]),
    commit_lens=torch.tensor([3, 1], dtype=torch.int32),
)


def _queue_prev_commit(trace, hasher):
    from sglang_tpu.models.deepseek_v41 import engram_host

    with trace:
        device = {k: v.to(_TPU) for k, v in _PREV_COMMIT.items()}
    for name, t in device.items():
        trace.register(t, _PREV_COMMIT[name])
    engram_host.defer_engram_commit(hasher, **device)


def _history_after_prev_commit() -> torch.Tensor:
    """_history0 with the previous verify's commit applied by core's own
    EngramHasher.commit_after_verify (the reference for the host flush)."""
    ref = _engram_hasher(_history0())
    ref.commit_after_verify(**_PREV_COMMIT)
    return ref.history


def _stage_engram(trace, forward_batch, hasher, coordinator):
    """compile_policy._stage_host_engram on the prepped batch, as the Engram shim
    runs it after the prep and before the compiled forward, with every D2H read
    modelled (_DeferredTrace.d2h: each drains the live deferred queue and returns
    the registered host values). Returns (the hash ids the coordinator hashed or
    None, the D2H drains)."""
    from sglang_tpu.models.deepseek_v41 import engram_host

    hashed = []
    hash_layers = coordinator._hash_layers
    coordinator._hash_layers = lambda *a: hashed.append(hash_layers(*a)) or hashed[-1]
    trace.d2h = []
    launched = len(trace.programs)
    try:
        with trace:
            compile_policy._stage_host_engram(
                coordinator, hasher, forward_batch.input_ids, forward_batch
            )
    finally:
        engram_host._PENDING_COMMITS.pop(hasher, None)
    drains, trace.d2h = trace.d2h, None
    assert forward_batch.tpu_engram_staged is not None
    # Staging launches no program but the drains of its D2H reads.
    assert len(trace.programs) == launched + sum(p is not None for p in drains)
    if coordinator.hashes is not None and not hashed:
        hashed.append(coordinator.hashes)
    return (hashed[-1] if hashed else None), drains


def _verify_draft_tokens(pad_b: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(pad_b)
    return torch.randint(0, 8, (pad_b * _WIDTH,), generator=gen)


def _verify_live_lens(real_b: int) -> torch.Tensor:
    return torch.arange(real_b, dtype=torch.int64) + 5


def _serve_tp8_verify(rank: int, *, pad_b: int, real_b: int):
    """Serving's TP8-layout verify on global ``rank``: the bucket-built batch
    (block_spec_worker.make_verify_input: draft_token_num, live_seq_lens_cpu =
    seq_lens_cpu), the prep to its cut, then the host Engram staging of the
    real lifecycle: the coordinator not started (the previous forward cleared
    it; a verify skips prepare), the previous verify's commit pending, so
    _stage_host_engram takes stage_verify, whose one flush reads the commit and
    the draft tokens back and applies the commit to the host history."""
    from sglang_tpu.models.deepseek_v41.fused_ep_op import set_live_verify_rows

    trace = _DeferredTrace()
    with _env(trace, rank=rank, tp8=True):
        policy = _policy()
        forward_batch = _verify_batch(pad_b, real_b)
        forward_batch.spec_info.live_seq_lens_cpu = _verify_live_lens(real_b)
        trace.register(forward_batch.input_ids, _verify_draft_tokens(pad_b))
        with trace:
            set_live_verify_rows(forward_batch, real_b * _WIDTH)
            dcp.derive_local_num_token_non_padded(forward_batch)
            policy.model_runner.model.prepare_forward_batch(forward_batch)
        cut = _cut_program(trace)
        # The verify reads the batch's tokens: the prep left them as they were.
        trace.register(forward_batch.input_ids, _verify_draft_tokens(pad_b))
        hasher = _engram_hasher(_history0())
        coordinator = _engram_coordinator(hasher)
        coordinator.clear_step()
        _queue_prev_commit(trace, hasher)
        hashes, drains = _stage_engram(trace, forward_batch, hasher, coordinator)
    return cut, hashes, hasher.history, drains


def _reference_verify_hashes(pad_b: int, real_b: int, history: torch.Tensor):
    """Core EngramHasher.forward (CPU torch fallback, MODE_VERIFY) on the same
    verify: the slots, the host positions (live seq lens + offset; padded rows
    from 0) and the draft tokens, over ``history``."""
    hasher = _engram_hasher(history.clone())
    slots = torch.zeros(pad_b, dtype=torch.int64)
    slots[:real_b] = torch.arange(1, real_b + 1)
    base = torch.zeros(pad_b, dtype=torch.int64)
    base[:real_b] = _verify_live_lens(real_b)
    positions = (base[:, None] + torch.arange(_WIDTH)).reshape(-1)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        spec_info=SimpleNamespace(draft_token_num=_WIDTH),
        ragged_verify_layout=None,
        req_pool_indices=slots,
        positions=positions,
        out_cache_loc=None,
        engram_history=None,
    )
    return hasher(_verify_draft_tokens(pad_b), batch)


def _extend_requests(host: dict, real_b: int):
    """The scheduler's view of the extend (prepare's inputs): one request per slot
    with its prompt, starting at 0."""
    lens = host["seq_lens"].tolist()
    ids = host["input_ids"].tolist()
    reqs, start = [], 0
    for slot, n in zip(host["req_pool_indices"].tolist(), lens):
        reqs.append(
            SimpleNamespace(
                origin_input_ids=ids[start : start + n],
                output_ids=[],
                beam_group=None,
                kv=SimpleNamespace(req_pool_idx=slot),
            )
        )
        start += n
    return SimpleNamespace(
        reqs=reqs,
        forward_mode=ForwardMode.EXTEND,
        spec_algorithm=SpeculativeAlgorithm.DSPARK,
        prefix_lens=[0] * real_b,
        extend_lens=lens,
        req_pool_indices_cpu=host["req_pool_indices"].clone(),
        seq_lens_cpu=host["seq_lens"].clone(),
    )


def _serve_tp8_extend(rank: int, *, real_q: int, real_b: int):
    """Serving's TP8-layout extend on global ``rank``: the prep to its cut, then
    the host Engram staging of the real lifecycle: the coordinator prepared this
    batch from the scheduler's requests (prepare_if_supported's capture: started),
    the previous verify's commit pending; _stage_host_engram flushes it and takes
    stage_all (the prepared hashes, the history tails committed)."""
    trace = _DeferredTrace()
    with _env(trace, rank=rank, tp8=True):
        policy = _policy()
        _RNG.manual_seed(real_q)  # one prompt: every rank serves the same batch
        forward_batch, host = _extend_batch(real_q, real_b)
        with trace:
            dcp.derive_local_num_token_non_padded(forward_batch)
            policy.model_runner.model.prepare_forward_batch(forward_batch)
        cut = _cut_program(trace)
        hasher = _engram_hasher(_history0())
        coordinator = _engram_coordinator(hasher)
        coordinator.prepare(_extend_requests(host, real_b))
        assert coordinator.started
        _queue_prev_commit(trace, hasher)
        hashes, drains = _stage_engram(trace, forward_batch, hasher, coordinator)
    return cut, hashes, hasher.history, drains, host


def _reference_extend(host: dict, real_b: int):
    """The host fallback (engram_host.host_hash_ids: core EngramHasher.forward,
    MODE_EXTEND, with its history commit) on an all-host copy of the same extend,
    over the history after the previous verify's commit."""
    from sglang_tpu.models.deepseek_v41 import engram_host

    hasher = _engram_hasher(_history_after_prev_commit())
    lens = host["seq_lens"]
    start = torch.zeros(real_b, dtype=torch.int32)
    start[1:] = torch.cumsum(lens, 0)[:-1].to(torch.int32)
    real_q = int(lens.sum())
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        spec_info=None,
        positions=torch.cat([torch.arange(n) for n in lens.tolist()]),
        req_pool_indices=host["req_pool_indices"],
        out_cache_loc=torch.arange(1, real_q + 1),
        extend_seq_lens=lens.to(torch.int32),
        extend_start_loc=start,
        engram_history=torch.zeros((real_b, _NGRAM - 1), dtype=torch.int32),
    )
    return engram_host.host_hash_ids(hasher, host["input_ids"], batch), hasher.history


def _warm_tp8(mode: ForwardMode, *, num_tokens: int, bs: int):
    """Graph precompile's _run_one at the TP8 layout (rank 0), then the host Engram
    staging precompile reaches: a fresh coordinator (not started, nothing queued)
    over a zero history (init_history); an extend takes host_hash_ids, a verify
    stage_verify (the dummy verify input carries no live seq lens, so its
    positions are read back too). The dummy's device values are not modelled
    (meta: zeros)."""
    trace = _warm(mode, num_tokens=num_tokens, bs=bs, engram=True, tp8=True)
    cut = _cut_program(trace)
    forward_batch = trace.forwarded[0][2]
    with _env(_DeferredTrace(), tp8=True):
        hasher = _engram_hasher(
            torch.zeros((_ENGRAM_SLOTS + 1, _NGRAM - 1), dtype=torch.int32)
        )
        coordinator = _engram_coordinator(hasher)
        _, drains = _stage_engram(trace, forward_batch, hasher, coordinator)
    return cut, drains


class TestTP8LayoutHostEngram:
    """The TP8 layout (layout 2) with host Engram: LAUNCH_PREP_CUT + HOST_PAD_PREP
    admitted, and warmup's prep programs equal serving's on all 8 ranks."""

    # One world: override the module's DP-size / serving-rank parametrization.
    @pytest.fixture(autouse=True)
    def _attention_dp(self, monkeypatch):
        monkeypatch.setitem(globals(), "_DP", 8)

    @pytest.fixture(autouse=True)
    def _serving_rank(self, _attention_dp):
        pass

    def test_prep_flags_admitted_and_relay_pad_refused(self):
        from sglang_tpu import attn_tp_runtime

        with _env(_DeferredTrace(), tp8=True):
            assert attn_tp_runtime.dsv41_tp8_layout_enabled()
            assert not tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.get()
            assert compile_policy._tp8_layout_host_engram()
            policy = _policy(use_engram=True)
            assert policy._launch_prep_cut and policy._host_pad_prep
            assert not policy._embeds_outside_graph  # embedding stays in-graph
            # With host Engram the relay pad (and what needs it) stays refused: its
            # decode launch is the device history's verify commit.
            with pytest.raises(
                ValueError, match="relay pad only with the Engram device history"
            ):
                compile_policy.check_relay_pad_config(
                    model_runner=policy.model_runner, carries_draft_state=False
                )

    def test_extend_sample_cut_refused(self):
        """Warmup does not precompile the cut softmax + hashed TP-deterministic draw, so the
        TP8 layout refuses SGLANG_TPU_DSV41_EXTEND_SAMPLE_CUT, target and draft policy alike."""
        for draft in (False, True):
            with _env(_DeferredTrace(), tp8=True, sample_cut=True, draft=draft):
                with pytest.raises(
                    ValueError, match=r"precompile the cut softmax \+ hashed draw"
                ):
                    _policy(draft=draft)

    def test_tp8_with_hbm_engram_and_no_history_still_refuses(self):
        with (
            _env(_DeferredTrace(), tp8=True),
            tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM.override("first"),
        ):
            with pytest.raises(ValueError, match="Engram device history is off"):
                _policy()

    @pytest.mark.parametrize(
        "real_q,real_b,bucket", [(300, 2, 512), (37, 1, 64), (1500, 3, 2048)]
    )
    def test_extend_programs_equal_warmup_on_every_rank(self, real_q, real_b, bucket):
        """A host-padded extend at the TP8 layout: the cut program equals warmup's
        at the bucket on each of the 8 ranks. Host Engram staging after the cut
        (serving: the previous verify's commit flushed, then stage_all of the
        prepared hashes; warmup: host_hash_ids) launches no program of its own and
        its D2H reads drain nothing in either (the cut took every prep op). Every
        rank stages the same hash ids and leaves the same host history, and both
        equal the host fallback (core EngramHasher) on the same extend."""
        warm_cut, warm_drains = _warm_tp8(
            ForwardMode.EXTEND, num_tokens=bucket, bs=_EXTEND_CAP
        )
        assert warm_drains and all(p is None for p in warm_drains)
        names = _op_names(warm_cut)
        assert "constant_pad_nd" not in names and "full" not in names
        results = [
            _serve_tp8_extend(rank, real_q=real_q, real_b=real_b) for rank in _TP8_RANKS
        ]
        host = results[0][4]
        ref_hashes, ref_history = _reference_extend(host, real_b)
        for rank, (cut, hashes, history, drains, other) in zip(_TP8_RANKS, results):
            assert cut == warm_cut, rank
            assert torch.equal(other["input_ids"], host["input_ids"])  # one prompt
            # The pending commit's three tensors, each read on its own.
            assert len(drains) == 3 and all(p is None for p in drains), rank
            assert torch.equal(hashes[:real_q], ref_hashes[:real_q]), rank
            assert torch.equal(history, ref_history), rank

    @pytest.mark.parametrize("pad_b,real_b", [(1, 1), (4, 3)])
    def test_verify_programs_equal_warmup_on_every_rank(self, pad_b, real_b):
        """A bucket-built verify at the TP8 layout: the cut program equals warmup's
        on each of the 8 ranks. Host Engram staging takes stage_verify in serving
        (the coordinator not started) as in warmup; serving's one flush reads the
        pending commit's three tensors and the draft tokens back (the commit
        applied), warmup's reads the draft tokens and the positions, and none
        drains a program (the cut took every prep op). Every rank hashes the same
        ids and leaves the same host history, equal to core EngramHasher's verify
        hash over core's own commit_after_verify."""
        warm_cut, warm_drains = _warm_tp8(
            ForwardMode.TARGET_VERIFY, num_tokens=pad_b * _WIDTH, bs=pad_b
        )
        assert len(warm_drains) == 2 and all(p is None for p in warm_drains)
        ref_history = _history_after_prev_commit()
        ref_hashes = _reference_verify_hashes(pad_b, real_b, ref_history)
        for rank in _TP8_RANKS:
            cut, hashes, history, drains = _serve_tp8_verify(
                rank, pad_b=pad_b, real_b=real_b
            )
            assert cut == warm_cut, rank
            assert len(drains) == 4 and all(p is None for p in drains), rank
            assert torch.equal(history, ref_history), rank
            assert torch.equal(hashes, ref_hashes), rank


# Class A of the layout-2 serving compiles: with
# group-deterministic target draws there is no SPEC_TARGET broadcast, so the
# extend's sample tail and the rank-check digest fold stay deferred; serving's
# next flush took them with whatever came next, while warmup
# (_warm_tp_extend_draw) launches [tokens, digest] as their own program.
_PAIR_CAP = 4  # the extend cap of this world: buckets 1 / 2 / 4


def _pair_sampler(logits_output, *_args):
    """A stand-in for the target's eager sample tail (temperature softmax, then the
    draw): deferred device ops over the batch-bucket logits."""
    logits = logits_output.next_token_logits
    return (logits * 0.7).softmax(-1).argmax(-1)


def _pair_worker(trace, *, rank_check: int, sampler=_pair_sampler):
    """A TpuBlockSpecWorker of the TP8 layout (no DP attention) with group-
    deterministic targets, on the meta stand-in, carrying what extend sampling,
    its warmup and the sync read; the target's sampler is ``sampler``."""
    from sglang_tpu.experimental.speculative.block_spec_worker import (
        TpuBlockSpecWorker,
    )

    worker = object.__new__(TpuBlockSpecWorker)
    worker.device = _TPU
    worker._dp_attention = False
    worker._relay_pad = False
    worker._tp_target_draws = True
    worker._rank_check_interval = rank_check
    worker._extend_draws = 0
    worker._fold_next_extend = False
    with trace:
        # The rolling digest: a device buffer (uploaded once at init).
        worker._extend_digest = torch.zeros((), dtype=torch.int64).to(_TPU)
    worker._tp_sync = SimpleNamespace(
        sync=lambda site, values: pytest.fail("pair draws never broadcast"),
        enabled=lambda site: False,
    )
    policy = SimpleNamespace(
        _extend_compile_cap=lambda: _PAIR_CAP,
        _compiles_logits_processor=lambda: True,
        b_bucketer=SimpleNamespace(next_bucket=lambda bs: 1 << (bs - 1).bit_length()),
    )
    worker._target_worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            sampler=sampler,
            model_config=SimpleNamespace(vocab_size=_VOCAB),
            compile_policy=policy,
        )
    )
    return worker, policy


@contextlib.contextmanager
def _pair_env(trace, policy):
    from sglang_tpu.experimental.speculative import base_spec_worker
    from sglang_tpu.experimental.speculative.block_spec_worker import (
        TpuBlockSpecWorker,
    )

    @contextlib.contextmanager
    def d2h():
        # A D2H copy materializes its value (and drains what is queued before it).
        yield lambda value: trace.drain() if trace.is_pending(value) else None

    with (
        _env(trace, tp8=True),
        patch.object(base_spec_worker, "eager_warmup", d2h),
        patch.object(base_spec_worker, "warmup_sample_draw_rows", lambda **kw: None),
        patch.object(TpuBlockSpecWorker, "_compile_policy", lambda self: policy),
    ):
        yield


def _warm_tp_programs(*, rank_check: int) -> list:
    """The programs _warmup_extend_sampling launches (every bucket, variant, rows)."""
    trace = _DeferredTrace()
    worker, policy = _pair_worker(trace, rank_check=rank_check)
    with _pair_env(trace, policy), torch.no_grad(), trace:
        worker._warmup_extend_sampling()
    return trace.programs


def _serve_pair_extend(pbs: int, *, rank_check: int):
    """Serving's extend tail at batch bucket ``pbs`` (block_spec_worker.extend):
    the target samples inside target_draws(), sync_target_tokens folds, then the
    worker queues its next device work (a stand-in for the draft KV write) and the
    result processor reads the tokens (a D2H). Returns (programs, worker)."""
    trace = _DeferredTrace()
    worker, policy = _pair_worker(trace, rank_check=rank_check)
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput

    with _pair_env(trace, policy), torch.no_grad(), trace:
        output = LogitsProcessorOutput(
            next_token_logits=worker._warmup_extend_logits(_PAIR_CAP, pbs, _VOCAB)
        )
        with worker.target_draws():
            tokens = _pair_sampler(output)
        tokens = worker.sync_target_tokens(tokens)
        hidden = torch.zeros((pbs, _HIDDEN)).to(_TPU)
        kv = hidden * 2  # the next eager device op serving queues
        trace.drain()  # the tokens' D2H read
        del kv
    return trace.programs, worker


def _fold_ops(program) -> bool:
    return any(name == "remainder" for name in _op_names(program))


def _sample_ops(program) -> bool:
    return any(name in ("_softmax", "argmax") for name in _op_names(program))


class TestPairExtendDrawFoldBoundary:
    """Serving's extend draw + digest fold ends its program where warmup does."""

    @pytest.fixture(autouse=True)
    def _attention_dp(self, monkeypatch):
        monkeypatch.setitem(globals(), "_DP", 8)

    @pytest.fixture(autouse=True)
    def _serving_rank(self, _attention_dp):
        pass

    @pytest.mark.parametrize("pbs", [1, 2, 4])
    def test_serving_draw_and_fold_program_is_warmups(self, pbs):
        """Rank check on: the program holding serving's sample tail and fold is
        one warmup launched, and no serving program mixes them with the device
        work queued after the sync. The digest value is the fold's."""
        warm = {repr(p) for p in _warm_tp_programs(rank_check=256)}
        programs, worker = _serve_pair_extend(pbs, rank_check=256)
        tail = [p for p in programs if _sample_ops(p) or _fold_ops(p)]
        assert len(tail) == 1, [_op_names(p) for p in programs]
        assert _fold_ops(tail[0]) and _sample_ops(tail[0])
        # The device work queued after the sync is its own program.
        assert [_op_names(p) for p in programs if p is not tail[0]] == [["mul"]]
        assert repr(tail[0]) in warm
        assert not worker._fold_next_extend and worker._extend_draws == 1

    @pytest.mark.parametrize("pbs", [1, 2, 4])
    def test_rank_check_off_cuts_the_draw_tail_as_warmup(self, pbs):
        """Rank check off: nothing folds, and the sync still ends the draw's tail
        where warmup does (_warm_tp_extend_draw submits the tokens alone in this
        mode): the program is one warmup launched, apart from the device work
        queued after the sync."""
        warm = {repr(p) for p in _warm_tp_programs(rank_check=0)}
        programs, worker = _serve_pair_extend(pbs, rank_check=0)
        assert not any(_fold_ops(p) for p in programs)
        tail = [p for p in programs if _sample_ops(p)]
        assert len(tail) == 1, [_op_names(p) for p in programs]
        assert [_op_names(p) for p in programs if p is not tail[0]] == [["mul"]]
        assert repr(tail[0]) in warm
        assert not worker._fold_next_extend and worker._extend_draws == 1


class TestPairDrawHostPositions:
    """The spec worker's sample hook takes ModelRunner.sample's positions from the
    host mirror only for an unseeded TP-deterministic extend draw (the hashed
    race never reads them); any other sample sees the device seq lens as before."""

    @pytest.fixture(autouse=True)
    def _attention_dp(self, monkeypatch):
        monkeypatch.setitem(globals(), "_DP", 8)

    @pytest.fixture(autouse=True)
    def _serving_rank(self, _attention_dp):
        pass

    @pytest.mark.parametrize(
        "pair,variant,mode,from_host",
        [
            (False, "temperature", ForwardMode.EXTEND, False),  # DP8 / non-pair
            (True, "temperature", ForwardMode.EXTEND, True),
            (True, "greedy", ForwardMode.EXTEND, True),
            (True, "seeded", ForwardMode.EXTEND, False),  # seeded reads positions
            (True, "temperature", ForwardMode.TARGET_VERIFY, False),
        ],
    )
    def test_positions_source(self, pair, variant, mode, from_host):
        from sglang_tpu import sampler as tpu_sampler
        from sglang_tpu.hooks import experimental_spec

        seen = []

        def original(runner, logits_output, forward_batch):
            seen.append(forward_batch.seq_lens)
            return "ids"

        device_lens, host_lens = torch.zeros(3, dtype=torch.int64), torch.full((3,), 9)
        forward_batch = SimpleNamespace(
            forward_mode=mode,
            sampling_info=_host_padded_sampling(4, variant),
            seq_lens=device_lens,
            seq_lens_cpu=host_lens,
            ngram_embedding_info=None,
            return_logprob=False,
        )
        runner = SimpleNamespace(
            sampling_observer=None, watermark_state=None, canary_manager=None
        )
        draws = (
            tpu_sampler.tp_deterministic_draws(0, 3)
            if pair
            else contextlib.nullcontext()
        )
        with draws, patch.object(tpu_sampler, "_extend_sample_cut", False):
            ids = experimental_spec.sample_host_padded_grammar(
                original, runner, SimpleNamespace(hidden_states=None), forward_batch
            )
        assert ids == "ids"
        assert len(seen) == 1 and seen[0] is (host_lens if from_host else device_lens)
        assert forward_batch.seq_lens is device_lens  # restored


# The census of the same boundary through the entry serving calls: the real
# ModelRunner.sample (with the spec worker's sample hook) and TpuSampler, the
# hashed draw's compiled race modelled as TorchTPU runs it: before the executable
# runs, TorchTPU materializes its deferred inputs, and the stream snapshot takes
# every live deferred op with them (compiled_mode.cc / events_queue.cc), so
# everything still pending at the draw becomes one program.
_PAIR_CENSUS_LIVE = {1: 1, 2: 2, 4: 3}  # batch bucket -> live requests


def _modeled_hashed_draw(trace):
    """sampler._sample_exponential_race_hashed, its compiled race modelled: the step
    and stream uploads, the input materialization (every live deferred op, one
    program), then the executable's result: a buffer of token ids."""

    def draw(probs, step, stream):
        torch.tensor([step], dtype=torch.int64).to(probs.device)
        torch.tensor([stream], dtype=torch.int64).to(probs.device)
        trace.drain()
        return torch.zeros(probs.shape[:-1], dtype=torch.int32).to(probs.device)

    return draw


@contextlib.contextmanager
def _pair_census_env(trace, policy):
    from sglang_tpu import sampler as tpu_sampler

    with (
        _pair_env(trace, policy),
        patch.object(
            tpu_sampler, "_sample_exponential_race_hashed", _modeled_hashed_draw(trace)
        ),
        tpu_envs.SGLANG_TPU_ENABLE_BSEARCH_SAMPLING.override(True),
    ):
        yield


def _pair_census_worker(trace, *, rank_check: int):
    """_pair_worker with the real TpuSampler as the target's sampler (built in the
    world: it reads the TP group)."""
    from sglang_tpu.sampler import TpuSampler

    worker, policy = _pair_worker(trace, rank_check=rank_check, sampler=None)
    with _env(trace, tp8=True):
        worker.target_worker.model_runner.sampler = TpuSampler()
    return worker, policy


def _warm_tp_census(*, rank_check: int, folded_gather: bool = False) -> set:
    """The programs the real extend sampling warmup launches (every bucket and
    rows) with the real TpuSampler and the modelled compiled draw, over the
    unfiltered variants (greedy, temperature only): the filtered ones run the
    sort-free filter, a TPU custom op the meta stand-in cannot take, and fewer
    warmed programs only make the subset check stricter. ``folded_gather``: also
    the target policy's folded-row gather warm (_warm_folded_row_gather, every
    extend token bucket), as its precompile runs it under pair draws."""
    from sglang_tpu.experimental.speculative import base_spec_worker

    trace = _DeferredTrace()
    if folded_gather:
        with (
            _env(trace, tp8=True),
            tpu_envs.SGLANG_TPU_SPEC_TARGET_TP_DETERMINISTIC.override(True),
        ):
            policy = _policy()
            assert any(
                getattr(c, "_wait", None) == policy._warm_folded_row_gather
                for c in _precompile_extras(policy)
            )
            with torch.no_grad(), trace:
                policy._warm_folded_row_gather()
    worker, policy = _pair_census_worker(trace, rank_check=rank_check)
    variants = [
        v
        for v in base_spec_worker._SAMPLING_WARMUP_VARIANTS
        if not any(v.get(k) for k in ("top_k", "top_p", "min_p"))
    ]
    assert len(variants) == 2
    with (
        _pair_census_env(trace, policy),
        patch.object(base_spec_worker, "_SAMPLING_WARMUP_VARIANTS", variants),
        torch.no_grad(),
        trace,
    ):
        worker._warmup_extend_sampling()
    return {repr(p) for p in trace.programs}


def _serve_pair_census(pbs: int, *, rank_check: int, folded_tokens: int = 0):
    """Serving's TP-deterministic extend sample at batch bucket ``pbs`` through
    ModelRunner.sample and the spec worker's hook (block_spec_worker.extend:
    inside target_draws(); the extend's device seq lens are live rows, an upload,
    with their host mirror), then sync_target_tokens, the next device work (a
    stand-in for the draft KV write) and the tokens' D2H read. Returns (programs
    through the sync, programs after it, worker). ``folded_tokens``: a prefix-hit
    (folded replay) extend at that token bucket: the target's DSpark hidden (a
    forward output buffer) gathered by tp_worker's drop_folded_rows
    (hooks.drop_tpu_dsv41_folded_rows) before the sample, as serving queues it."""
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang_tpu.hooks import experimental_spec

    real_b = _PAIR_CENSUS_LIVE[pbs]
    trace = _DeferredTrace()
    worker, policy = _pair_census_worker(trace, rank_check=rank_check)
    runner = _sample_runner(
        SimpleNamespace(model_runner=worker.target_worker.model_runner)
    )
    with (
        _pair_census_env(trace, policy),
        torch.no_grad(),
        trace,
    ):
        seq_lens = torch.full((_PAIR_CAP,), 9, dtype=torch.int64).to(_TPU)
        forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            sampling_info=worker._warmup_sampling_info(pbs, _VOCAB, greedy=False),
            seq_lens=seq_lens[:real_b],
            seq_lens_cpu=torch.full((real_b,), 9, dtype=torch.int64),
            positions=None,
            ngram_embedding_info=None,
            return_logprob=False,
            top_logprobs_nums=None,
            token_ids_logprobs=None,
        )
        output = LogitsProcessorOutput(
            next_token_logits=worker._warmup_extend_logits(_PAIR_CAP, pbs, _VOCAB)
        )
        if folded_tokens:
            from sglang_tpu.models.deepseek_v41 import hooks

            output.hidden_states = torch.zeros(
                (folded_tokens, _DSPARK_WIDTH), dtype=torch.bfloat16
            ).to(_TPU)
            hooks.drop_tpu_dsv41_folded_rows(
                None,
                logits_output=output,
                folded=SimpleNamespace(
                    keep_rows=torch.arange(folded_tokens - 5, dtype=torch.int64),
                    num_rows=folded_tokens - 5,
                ),
            )
        with worker.target_draws():
            tokens = experimental_spec.sample_host_padded_grammar(
                ModelRunner.sample, runner, output, forward_batch
            )
        tokens = worker.sync_target_tokens(tokens)
        launched = len(trace.programs)
        hidden = torch.zeros((pbs, _HIDDEN)).to(_TPU)
        kv = hidden * 2  # the next eager device op serving queues
        trace.drain()  # the tokens' D2H read
        del kv
    return trace.programs[:launched], trace.programs[launched:], worker


class TestPairExtendWarmupCoverage:
    """Layout 2's last serving compiles (the first extends, bs 2 / 3):
    forms serving passes that the meta trace cannot tell apart (it never queues an
    unread fill, which TorchTPU launches with the program it was issued before)."""

    def _warm(self, worker, policy, *, relay_pad=False):
        from sglang_tpu.experimental.speculative import base_spec_worker

        trace = _DeferredTrace()
        draws, materialized = [], []

        submitted = []

        @contextlib.contextmanager
        def record():
            # Each copy-out records the storages submitted before it.
            yield lambda t: materialized.append((t, {_storage(x) for x in submitted}))

        def warm_draw(self_, materialize, sample, sync):
            draws.append((sample.keywords, sample.args))

        worker._relay_pad = relay_pad
        worker._spec_int_dtype = torch.int32
        with (
            _pair_env(trace, policy),
            patch.object(base_spec_worker, "eager_warmup", record),
            patch.object(type(worker), "_warm_tp_extend_draw", warm_draw),
            patch.object(type(worker), "_relay_extend_tokens", lambda self_, t: t),
            patch.object(
                base_spec_worker,
                "submit_pending",
                lambda ts: submitted.extend(ts),
            ),
            patch.object(
                type(worker),
                "_warmup_sampling_info",
                lambda self_, *a, **k: SimpleNamespace(),
            ),
            patch.object(
                worker.target_worker.model_runner,
                "sampler",
                lambda *a, **k: torch.zeros((a[-1].shape[0],), dtype=torch.int64).to(
                    _TPU
                ),
            ),
            torch.no_grad(),
        ):
            worker._warmup_extend_sampling()
        return draws, materialized, submitted

    def test_tp_draw_warms_host_and_device_positions(self):
        """Serving's sample hook passes host positions to a TP-deterministic draw that reads
        none; a device positions fill would join an eager (greedy) draw's program.
        Warmup draws each bucket with both."""
        trace = _DeferredTrace()
        worker, policy = _pair_worker(trace, rank_check=256)
        draws, _, _ = self._warm(worker, policy)
        forms = collections.defaultdict(set)
        for _, args in draws:
            positions = args[-1]
            assert positions.dtype == torch.int64
            forms[positions.shape[0]].add(positions.device.type)
        assert set(forms) == {1, 2, _PAIR_CAP}, forms
        assert all(v == {"cpu", _TPU.type} for v in forms.values()), forms

    def test_relay_pad_warms_the_cap_token_trims_of_a_launched_buffer(self):
        """Relay pad's extend trims the launched cap tokens (int32) to the sampled,
        then the live rows, and the scheduler copies them out: warmup copies out
        those views of a submitted carried-dtype cap buffer for every bs."""
        trace = _DeferredTrace()
        worker, policy = _pair_worker(trace, rank_check=256)
        _, materialized, submitted = self._warm(worker, policy, relay_pad=True)
        bases = {
            _storage(t)
            for t in submitted
            if t.dtype == torch.int32
            and tuple(t.shape) == (_PAIR_CAP,)
            and t.device == _TPU
        }
        assert len(bases) == 1, bases
        trims = {
            t.shape[0]
            for t, before in materialized
            if t.dtype == torch.int32
            and _storage(t) in bases
            and t.storage_offset() == 0
            and t.dim() == 1
        }
        assert trims == set(range(1, _PAIR_CAP + 1)), trims
        # Submitted before any of its slices is copied out (a slice of a pending
        # fill is the program warmup used to build).
        for t, before in materialized:
            if _storage(t) in bases:
                assert _storage(t) in before

    def test_without_tp_draws_only_the_trims_run(self):
        """DP8 / non-pair relay pad: no host-positions TP-deterministic draw; the cap-token
        trims still warm (the same extend trim as DP8 c4)."""
        trace = _DeferredTrace()
        worker, policy = _pair_worker(trace, rank_check=256)
        worker._tp_target_draws = False
        draws, materialized, submitted = self._warm(worker, policy, relay_pad=True)
        assert draws == []
        bases = {
            _storage(t)
            for t in submitted
            if t.dtype == torch.int32 and tuple(t.shape) == (_PAIR_CAP,)
        }
        assert len(bases) == 1, bases
        trims = {t.shape[0] for t, before in materialized if _storage(t) in bases}
        assert trims == set(range(1, _PAIR_CAP + 1)), trims


class TestPairExtendSampleCensus:
    """Layout 2 (TP8, attention DP 1), TP-deterministic draws: through the real
    sampling entry, every program serving's extend sample launches up to its sync
    is one the extend sampling warmup builds, at buckets 1 / 2 / 4, rank check on
    and off; the device work queued after the sync is its own program."""

    @pytest.fixture(autouse=True)
    def _attention_dp(self, monkeypatch):
        monkeypatch.setitem(globals(), "_DP", 8)

    @pytest.fixture(autouse=True)
    def _serving_rank(self, _attention_dp):
        pass

    @pytest.mark.parametrize("rank_check", [256, 0], ids=("check", "nocheck"))
    @pytest.mark.parametrize("pbs", [1, 2, 4])
    def test_serving_sample_programs_are_warmups(self, pbs, rank_check):
        warm = _warm_tp_census(rank_check=rank_check)
        served, after, worker = _serve_pair_census(pbs, rank_check=rank_check)
        names = [_op_names(p) for p in served]
        for program in served:
            assert repr(program) in warm, _op_names(program)
        assert [_op_names(p) for p in after] == [["mul"]], names
        # The draw's input materialization (the temperature softmax) and the sync's
        # cut (the draw's tail, and the fold with the rank check on).
        assert len(served) == 2, names
        assert "_softmax" in names[0] and "sub" not in names[0], names
        assert _fold_ops(served[1]) is (rank_check > 0), names
        assert not worker._fold_next_extend and worker._extend_draws == 1

    @pytest.mark.parametrize("rank_check", [256, 0], ids=("check", "nocheck"))
    @pytest.mark.parametrize("pbs,tokens", [(1, 512), (2, 1024), (4, 1024)])
    def test_prefix_hit_extend_gather_is_its_own_warmed_program(
        self, pbs, tokens, rank_check
    ):
        """Class D: a prefix-hit (folded replay) extend's hidden gather launches on
        its own, at its token bucket, before the draw (the hook submits it), as
        the policy's _warm_folded_row_gather builds it; the draw + fold programs
        are the plain extend's, warmed; nothing gathered joins them."""
        warm = _warm_tp_census(rank_check=rank_check, folded_gather=True)
        served, after, worker = _serve_pair_census(
            pbs, rank_check=rank_check, folded_tokens=tokens
        )
        names = [_op_names(p) for p in served]
        for program in served:
            assert repr(program) in warm, _op_names(program)
        assert len(served) == 3, names
        assert "index" in names[0] and "_softmax" not in names[0], names
        assert all("index" not in n for n in names[1:]), names
        assert "_softmax" in names[1] and _fold_ops(served[2]) is (rank_check > 0)
        assert [_op_names(p) for p in after] == [["mul"]], names
        assert not worker._fold_next_extend and worker._extend_draws == 1

    def test_without_the_cut_the_gather_joins_the_draw(self):
        """The check's sensitivity: without the hook's submit the gather fuses into
        the draw's input materialization, a program warmup never builds."""
        from sglang_tpu import fused_eager

        warm = _warm_tp_census(rank_check=256, folded_gather=True)
        real = fused_eager.submit_pending
        with patch.object(
            fused_eager,
            "submit_pending",
            lambda tensors: (
                False
                if any(getattr(t, "dim", lambda: 0)() == 2 for t in tensors)
                else real(tensors)
            ),
        ):
            served, _, _ = _serve_pair_census(1, rank_check=256, folded_tokens=512)
        joined = [p for p in served if "index" in _op_names(p)]
        assert joined and "_softmax" in _op_names(joined[0])
        assert repr(joined[0]) not in warm


def _precompile_extras(policy) -> list:
    """The PendingCalls DeepseekV4DecoderTpuCompilePolicy.precompile adds on top of
    its base's (whose own warmups are stubbed out)."""
    base = compile_policy.DeepseekV4DecoderTpuCompilePolicy.__mro__[1]
    with patch.object(base, "precompile", lambda self: []):
        return policy.precompile()


@pytest.mark.parametrize(
    "tp8,tp_draws,sample_cut,warms",
    [
        (
            True,
            True,
            False,
            True,
        ),  # layout 2: TP-deterministic draws, sample cut refused
        (True, False, False, False),
        (False, False, True, True),  # DP8: the sample cut's warm, as before
        (False, False, False, False),  # DP8 without the sample cut: unchanged
        (
            False,
            True,
            False,
            False,
        ),  # DP8: TP-deterministic draws need TP8 / attention TP2
    ],
)
def test_folded_gather_warm_under_tp_draws(tp8, tp_draws, sample_cut, warms):
    """The target policy's precompile adds the folded-row gather warm under the
    extend sample cut (as before) and under TP-deterministic extend draws on the
    TP8 layout (compile_policy._tp_draw_extends); never on the draft."""
    trace = _DeferredTrace()
    with (
        _env(trace, tp8=tp8, sample_cut=sample_cut),
        tpu_envs.SGLANG_TPU_SPEC_TARGET_TP_DETERMINISTIC.override(tp_draws),
    ):
        for draft in (False, True):
            policy = _policy(draft=draft)
            got = [
                c
                for c in _precompile_extras(policy)
                if getattr(c, "_wait", None) == policy._warm_folded_row_gather
            ]
            assert len(got) == int(warms and not draft), (draft, got)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
