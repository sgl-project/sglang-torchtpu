# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_LEAN_VERIFY on CPU: a verify replayed from its record launches
the executable the full host chain would launch, on the same inputs, and leaves
the same state behind, bitwise.

The world is test_dsv41_verify_chain_harness's real verify chain (layout 2 c4:
TP8 attention, attention DP 1, EP4; VERIFY_FB_MEMO, the serving row path with
the rows in the verify's trace, LAUNCH_PREP_CUT, VERIFY_SCALAR_CACHE and the
local MoE live-rows count as serving registers them) driven through the real
TpuSpecWorker._forward_target_verify and TpModelWorker.forward_batch_generation,
with a direct_compile stand-in at the model boundary: the real
CompiledForwardShim calls a compiled function that keys, binds its tensor leaves
by path and routes through the call router as CompiledFunction does; its
"executable" computes the verify's logits and hidden states from every bound
input and writes the target KV at the verify's cache slots.

A script of more than 100 verifies at 6 and 12 rows: one request, a second
joining (prefill, then 12 rows), finishing, a third reusing the freed slot,
prefills in between and the slot tables changing as the lengths grow past their
bound. Per verify the step's tensors are new objects (verify tokens, rows,
lengths, the verify input, spec_info), as serving's.

- flag on vs off: every launch's executable and bound inputs, the outputs, the
  target KV and the state each verify leaves (the ScheduleBatch fields, spec_info,
  the runner's pass id and row resets, the backend's fields and plan LRU, the
  memo's LRU, the HiCache gate) are identical; most verifies go lean;
- check mode runs the full chain on each executable's first lean verifies and
  compares; a mutant binding a recorded source instead of the step's fails it;
- mutants caught by the on/off comparison: a recorded source bound instead of
  the step's, the memo-entry check dropped, spec_info's padding record or the
  ScheduleBatch writes skipped;
- flag off: no record, no router, the chain as before.

The Engram world adds the c4 recipe's Engram: the real EngramDeviceHistory on
CPU with the verify's stage carried into the executable (the history bound at
metadata.engram[1].history), each verify's commit held as relay pad holds it
and landed by the next step-start or by the verify's own history read; lean at
bs 1 only, over 205 6-row verifies with joins, finishes and a slot reuse:
lean vs off bitwise, most verifies lean, check clean, also in a process that
imports with STEP_START_IN_DRAFT and LAUNCH_INPUTS_FAST on; a mutant reading
the hasher's history without landing is caught; records that cannot repeat
stop being rebuilt (the back-off).
"""

from __future__ import annotations

import collections
import contextlib
import functools
import hashlib
import json
import logging
import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from jax import tree_util

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import test_dsv41_verify_chain_harness as VH  # noqa: E402

from sglang.srt.layers.logits_processor import (  # noqa: E402
    LogitsOutputMode,
    LogitsProcessorOutput,
)
from sglang.srt.managers.tp_worker import TpModelWorker  # noqa: E402
from sglang.srt.model_executor.forward_batch_info import ForwardBatch  # noqa: E402
from sglang.srt.model_executor.forward_mode import (  # noqa: E402
    CaptureHiddenMode,
    ForwardMode,
)
from sglang.srt.speculative.dflash_info import DFlashVerifyInput  # noqa: E402
from sglang_tpu.compilation import call_router, slot_metadata  # noqa: E402
from sglang_tpu.compilation.compiled_forward_shim import (  # noqa: E402
    CompiledForwardShim,
)
from sglang_tpu.compilation.hybrid_linear_direct_compile import (  # noqa: E402
    traced_attention_metadata,
)
from sglang_tpu.experimental.speculative.base_spec_worker import (  # noqa: E402
    TpuSpecWorker,
)
from sglang_tpu.experimental.speculative.spec_types import (  # noqa: E402
    SpecState,
    TpuSpecVerifyInput,
    VerifyRows,
)
from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.models.deepseek_v41 import attention_backend as ab  # noqa: E402
from sglang_tpu.models.deepseek_v41 import compile_policy as cp  # noqa: E402
from sglang_tpu.models.deepseek_v41 import engram_device_history as edh  # noqa: E402
from sglang_tpu.models.deepseek_v41 import engram_host  # noqa: E402
from sglang_tpu.models.deepseek_v41 import lean_verify as lv  # noqa: E402
from sglang_tpu.models.deepseek_v41 import verify_fb_memo as vm  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

for _cls in (ForwardBatch, LogitsProcessorOutput, DFlashVerifyInput):
    try:  # direct_compile's registrations (it needs TorchTPU to import)
        tree_util.register_dataclass(_cls)
    except ValueError:
        pass

W = VH.WIDTH
HIDDEN = VH.HIDDEN
VOCAB = VH.VOCAB
# Slots 1..POOL-1; pages of the target KV the stand-in executable writes.
KV_ROWS = VH.POOL * VH.MAX_CONTEXT


# --- the direct_compile stand-in ------------------------------------------------------


def _bits(t: torch.Tensor) -> bytes:
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _digest(t: torch.Tensor) -> str:
    return hashlib.sha1(
        str((t.dtype, tuple(t.shape))).encode() + _bits(t)
    ).hexdigest()[:16]


class _Artifact:
    """An executable of one specialization: its tensor input paths and traced
    shapes (the first call's, minus the ignored arguments), as direct_compile's
    _CompiledArtifact binds them; a launch computes the verify's outputs from
    every bound input and writes the world's target KV."""

    mutated_input_paths = ()
    rng_device = None
    # Unhashable as _CompiledArtifact is (an eq dataclass): a dict or set keyed by
    # an artifact raises here as it does on TPU.
    __hash__ = None

    def __init__(self, world, key, call, ignored):
        self.world = world
        self.key = key
        found, self.treedef = tree_util.tree_flatten_with_path(call)
        paths, shapes = [], []
        for path, leaf in found:
            if any(tuple(path[: len(p)]) == p for p in ignored):
                continue
            if isinstance(leaf, torch.Tensor):
                paths.append(tuple(path))
                shapes.append(tuple(leaf.shape))
        self.tensor_inputs_key_paths = tuple(paths)
        self.tensor_inputs_traced_shapes = tuple(shapes)
        keys = [tree_util.keystr(p) for p in paths]
        self._ids = keys.index("[0][1]")
        self._positions = keys.index("[0][2]")
        self._loc = keys.index("[0][3].out_cache_loc")

    def wait_for_compile(self):
        pass

    def _launch_plan(self):
        planned = tuple(
            (_getter(path), shape)
            for path, shape in zip(
                self.tensor_inputs_key_paths, self.tensor_inputs_traced_shapes
            )
        )
        return self.tensor_inputs_key_paths, self.tensor_inputs_traced_shapes, planned, None

    @staticmethod
    def _planned_tensor_inputs(call, planned):
        values = []
        for get, shape in planned:
            value = get(call)
            if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
                return None
            values.append(value)
        return values

    def _append_tensor_inputs(self, call, inputs):
        values = self._planned_tensor_inputs(call, self._launch_plan()[2])
        assert values is not None, "a bound input changed shape"
        inputs.extend(values)

    def __call__(self, call, leaves=None):
        if leaves is None:
            leaves = []
            self._append_tensor_inputs(call, leaves)
        world = self.world
        world.launches.append((self.key, tuple(_digest(t) for t in leaves)))
        ids = leaves[self._ids].to(torch.int64)
        pos = leaves[self._positions].to(torch.int64)
        loc = leaves[self._loc].to(torch.int64)
        # Every bound input reaches the output: a wrong or missing one changes it.
        mix = torch.zeros((), dtype=torch.float64)
        for i, t in enumerate(leaves):
            mix = mix + (i + 1) * t.detach().to(torch.float64).sum()
        rows = ids.shape[0]
        hidden = torch.stack(
            [ids.double(), pos.double(), loc.double(), mix.expand(rows)]
            + [torch.full((rows,), float(i)) for i in range(HIDDEN - 4)],
            dim=1,
        ).to(torch.float32)
        logits = (
            (ids[:, None] * 3 + pos[:, None]).double()
            + torch.arange(VOCAB, dtype=torch.float64)[None, :]
            + mix
        ).remainder(17.0).to(torch.float32)
        world.target_kv.index_copy_(0, loc % KV_ROWS, ids * 5 + pos)
        return LogitsProcessorOutput(next_token_logits=logits, hidden_states=hidden)


def _getter(path):
    def get(call):
        value = call
        for key in path:
            if isinstance(key, tree_util.SequenceKey):
                value = value[key.idx]
            elif isinstance(key, tree_util.DictKey):
                value = value[key.key]
            else:
                value = getattr(value, key.name)
        return value

    return get


class _Compiled:
    """direct_compile.CompiledFunction's surface: the policy's specialization key,
    one artifact per key, the call router consulted first."""

    def __init__(self, world, key_fn, ignored):
        self.world = world
        self.specialization_key = key_fn
        self.cache: dict = {}
        self._ignored = ignored

    def _get_artifact(self, args, kwargs, *, async_compile=False):
        key = self.specialization_key(*args, **kwargs)
        artifact = self.cache.get(key)
        if artifact is None:
            artifact = self.cache[key] = _Artifact(
                self.world, key, (args, kwargs), self._ignored
            )
        return artifact

    def __call__(self, *args, **kwargs):
        router = call_router.ROUTER[0]
        if router is not None:
            routed = router(self, "call", args, kwargs)
            if routed is not call_router.NOT_ROUTED:
                return routed
        return self._get_artifact(args, kwargs)((args, kwargs))


def _ignored_paths(policy):
    """The policy's ignored argnames as key-path prefixes of the compiled call
    (attention_metadata, input_ids, positions, forward_batch)."""
    out = []
    for selector in policy._ignored_argnames():
        head, _, name = selector.partition(".")
        assert head == "forward_batch", selector
        out.append(
            (
                tree_util.SequenceKey(0),
                tree_util.SequenceKey(3),
                tree_util.GetAttrKey(name),
            )
        )
    return tuple(out)


# --- the world -------------------------------------------------------------------------


class _Counter:
    def __init__(self):
        self.waits = 0

    def wait(self):
        self.waits += 1


class _Worker(TpuSpecWorker):
    """The spec worker's verify path (TpuSpecWorker's own methods) on the chain."""


_Worker.__abstractmethods__ = frozenset()


def _world(stack, *, lean_mode, hasher=None, buckets=frozenset(VH.BS_BUCKETS)):
    chain = VH._chain(stack)
    VH._serving_path(chain, stack)
    runner, policy, backend = chain.runner, chain.policy, chain.backend
    world = SimpleNamespace(
        chain=chain,
        launches=[],
        target_kv=torch.zeros((KV_ROWS,), dtype=torch.int64),
        resets=0,
        owner=None if hasher is None else engram_host.device_history(hasher),
    )
    compiled = _Compiled(
        world, policy._direct_compile_specialization_key, _ignored_paths(policy)
    )
    rank_tensor = torch.tensor([3], dtype=torch.int32)

    def call(input_ids, positions, forward_batch, **kwargs):
        return compiled(
            traced_attention_metadata(backend),
            input_ids,
            positions,
            forward_batch,
            attention_rank_tensors=(rank_tensor,),
            **kwargs,
        )

    if hasher is None:
        shim = CompiledForwardShim(call, policy=policy)
    else:
        # The DSV4.1 policy's shim over its direct program as _direct_compile wraps
        # it (_carrying_engram puts the batch's staged Engram on the metadata).
        shim = cp._EngramCompiledForwardShim(cp._carrying_engram(call), policy=policy)
        # The model's HostEngramCoordinator, built at the first forward.
        chain.model._tpu_host_engram_coordinator = object()
    chain.model.forward = shim
    policy.compiled_forward_shim = shim
    policy.direct_program = compiled
    policy._engram_hasher = hasher
    counter = _Counter()
    runner.token_to_kv_pool = SimpleNamespace(layer_transfer_counter=counter)
    world.hicache = counter

    def reset_rows():
        world.resets += 1

    runner._reset_new_request_rows = reset_rows
    runner.forward_observer = None
    target = object.__new__(TpModelWorker)
    target.__dict__.update(
        _model_runner=runner,
        dllm_algorithm=None,
        pp_group=SimpleNamespace(is_last_rank=True),
    )
    worker = object.__new__(_Worker)
    worker.__dict__.update(
        _target_worker=target,
        num_verify_rows=W,
        _step_host_rows=None,
        _rows_in_trace_step=True,
        _b_bucketer=lambda: SimpleNamespace(buckets=list(VH.BS_BUCKETS)),
    )
    vm.STATS.update(hit=0, miss=0, bypass=0, kept=0, last_miss="")
    worker._verify_fb_memo = vm.new_memo(log_interval=1000)
    if lean_mode:
        worker._lean_verify = lv.LeanVerify(
            program=compiled,
            memo=worker._verify_fb_memo,
            runner=runner,
            buckets=buckets,
            width=W,
            check=lean_mode == "check",
        )
    world.worker = worker
    world.compiled = compiled
    return world


@contextlib.contextmanager
def _serving_hooks():
    """The serving hooks this path takes on the c4 recipe: VERIFY_SCALAR_CACHE's
    cached global count, the local MoE live-rows count (fused_ep_live_rows)."""
    from sglang_tpu.hooks import fused_ep_live_rows, verify_scalar_cache
    from sglang_tpu.models.deepseek_v41 import local_expert_moe

    verify_scalar_cache.reset()
    prepare = TpuSpecWorker._prepare_verify_forward_batch
    init_count = ForwardBatch._init_num_token_non_padded
    local_count = ForwardBatch.set_local_num_token_non_padded
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.object(
                TpuSpecWorker,
                "_prepare_verify_forward_batch",
                lambda w, b, s, *a, **k: verify_scalar_cache.prepare_verify_forward_batch(
                    prepare, w, b, s, *a, **k
                ),
            )
        )
        stack.enter_context(
            patch.object(
                ForwardBatch,
                "_init_num_token_non_padded",
                lambda fb, *a, **k: verify_scalar_cache.init_num_token_non_padded(
                    init_count, fb, *a, **k
                ),
            )
        )
        stack.enter_context(
            patch.object(
                ForwardBatch,
                "set_local_num_token_non_padded",
                lambda fb, *a, **k: fused_ep_live_rows.lower_local_count(
                    local_count, fb, *a, **k
                ),
            )
        )
        stack.enter_context(
            patch.object(local_expert_moe, "live_rows_enabled", lambda: True)
        )
        stack.enter_context(
            patch.dict(
                "os.environ", {"SGLANG_TPU_DSV41_VERIFY_SCALAR_CACHE": "1"}
            )
        )
        yield


@contextlib.contextmanager
def _engram_path():
    """The c4 recipe's Engram: HBM layers with the device-owned history
    (ENGRAM_HBM_DEVICE_HISTORY) and the verify's stage carried into the verify
    executable (ENGRAM_STAGE_COMPILED + ENGRAM_STAGE_IN_VERIFY): the hash tables,
    the history, the slots, tokens, positions and cached runs become bound inputs
    under ``metadata.engram[1]``. The history's ops run on JAX's CPU backend; the
    stage program counts as compiling (the direct tracer), so the in-verify path
    engages. Yields the hasher whose history the device history owns."""
    from test_dsv41_engram_device_history import _hasher

    with contextlib.ExitStack() as stack:
        for flag in (
            tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY,
            tpu_envs.SGLANG_TPU_DSV41_ENGRAM_STAGE_COMPILED,
            tpu_envs.SGLANG_TPU_DSV41_ENGRAM_STAGE_IN_VERIFY,
        ):
            stack.enter_context(flag.override(True))
        stack.enter_context(patch.object(edh, "_direct_compile_active", lambda: True))
        # No runtime context here: the mixed-verify config reads as off.
        stack.enter_context(
            patch.object(edh, "_mixed_verify_configured", lambda: False)
        )
        edh._verify_stage_program.cache_clear()
        stack.callback(edh._verify_stage_program.cache_clear)
        stack.callback(engram_host._DEVICE_HISTORIES.clear)
        hasher = _hasher(num_req_slots=VH.POOL)
        engram_host._attach_device_history(
            hasher, [(0, None), (1, None)], frozenset({0, 1}), "cpu"
        )
        yield hasher


def _hold_commit(owner, tokens, rpi, live):
    """A verify's history commit (3 accepted tokens per live request, padded rows
    0) held as relay pad's RELAY_AT_STEP_START holds it: the next step-start op
    lands it, or any earlier read of the history does (``pending_write``)."""
    pbs = int(rpi.shape[0])
    lens = torch.tensor([3] * len(live) + [0] * (pbs - len(live)), dtype=torch.int64)
    ids = tokens.reshape(pbs, W)

    def land():
        owner.pending_write = None
        owner.commit_verify(verify_ids_2d=ids, req_pool_indices=rpi, commit_lens=lens)

    owner.pending_write = land


def _step_start(owner):
    """The step-start op takes the held commit and rebinds the history."""
    held = owner.__dict__.get("pending_write")
    if held is not None:
        held()


def _engram_prefill(owner, slot, n):
    """An extend's history writes: the new request's row (landing a held commit
    first, as any history read does)."""
    row = torch.tensor([[(n - 2) % VOCAB, (n - 1) % VOCAB]], dtype=torch.int64)
    owner.write_rows([slot], row)


# --- the script ----------------------------------------------------------------------


def _script(n_cycles=120):
    """Per cycle: ("verify", [(slot, committed len), ...]) or ("prefill", slot, len).
    One request; a second joins at cycle 20 (12 rows) and finishes at 55; a third
    reuses the freed slot at 70 and finishes at 95; lengths grow ~3 per cycle, so
    the bounded slot tables change as they pass their bound."""
    plan, live = [], {1: 250}
    for cycle in range(n_cycles):
        if cycle == 20:
            plan.append(("prefill", 2, 900))
            live[2] = 900
        if cycle == 55:
            live.pop(2)
        if cycle == 70:
            plan.append(("prefill", 2, 4000))
            live[2] = 4000
        if cycle == 95:
            live.pop(1)
        plan.append(("verify", sorted(live.items())))
        live = {s: n + 3 for s, n in live.items()}
    return plan


def _engram_script(n_cycles=240):
    """_script's shape for the Engram world, mostly at 6 rows as c4 serving (one
    request most of the time): one request; a second joins at 60 (12 rows) and
    finishes at 80; a third joins at 130 and the first finishes at 145 (the third
    alone); the third finishes at 195 and a fourth takes the first's freed slot."""
    plan, live = [], {1: 250}
    for cycle in range(n_cycles):
        if cycle == 60:
            plan.append(("prefill", 2, 900))
            live[2] = 900
        if cycle == 80:
            live.pop(2)
        if cycle == 130:
            plan.append(("prefill", 3, 2000))
            live[3] = 2000
        if cycle == 145:
            live.pop(1)
        if cycle == 195:
            live.pop(3)
            plan.append(("prefill", 1, 600))
            live[1] = 600
        plan.append(("verify", sorted(live.items())))
        live = {s: n + 3 for s, n in live.items()}
    return plan


_RIDS = {}


def _rid(slot, start):
    return _RIDS.setdefault((slot, start), f"req-{slot}-{start}")


class _Req(SimpleNamespace):
    """A decoding request as init_new reads it: its id, LoRA id, committed KV
    length; every optional per-request feature unset."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return None


def _step_inputs(world, live, starts, carried):
    """One busy step's tensors, new objects as serving's (the draft program's
    verify tokens and step-start rows, the commit's lengths, the scheduler's
    verify input); the bucket's pool rows stay one object while its
    composition holds (``carried``)."""
    bs, pbs = len(live), VH._padded_bs(len(live))
    pad = pbs - bs
    slots = [s for s, _ in live] + [0] * pad
    seq = [n for _, n in live] + [0] * pad
    req_to_token = world.chain.backend.req_to_token
    locs = torch.cat(
        [req_to_token[s, n : n + W] for s, n in live]
        + [torch.zeros(pad * W, dtype=torch.int64)]
    )
    positions2d = torch.arange(W)[None, :] + torch.tensor(seq)[:, None]
    flat_positions = positions2d.reshape(-1).clone()
    tokens = (flat_positions * 7 + 3) % VOCAB
    composition = tuple(slots)
    rpi = carried.get(composition)
    if rpi is None:
        rpi = carried[composition] = torch.tensor(slots, dtype=torch.int64)
    seq_lens = torch.tensor(seq, dtype=torch.int64)
    rows = VerifyRows(
        positions=positions2d,
        cache_locs=locs.reshape(pbs, W).clone(),
        flat_positions=flat_positions,
        flat_cache_locs=locs,
    )
    state = SpecState(
        bonus_tokens=tokens.reshape(pbs, W)[:, 0].clone(),
        seq_lens=seq_lens,
        req_pool_indices=rpi,
        draft_carry=None,
    )
    seq_cpu = torch.tensor([n for _, n in live], dtype=torch.int64)
    verify_input = TpuSpecVerifyInput(
        verify_cache_candidates=None,
        verify_cache_candidates_cpu=None,
        committed_lens=None,
        committed_lens_cpu=None,
        req_pool_indices=rpi,
        req_pool_indices_cpu=torch.tensor(slots, dtype=torch.int64),
        seq_lens_cpu=seq_cpu,
        host_len_slack=0,
        future_indices=None,
    )
    reqs = [
        _Req(
            rid=_rid(s, starts[s]),
            lora_id=None,
            is_prefill_only=False,
            kv=SimpleNamespace(kv_committed_len=n),
        )
        for s, n in live
    ]
    batch = VH.NM._schedule_batch(
        forward_mode=ForwardMode.DECODE,
        req_pool_indices=rpi,
        seq_lens=seq_lens,
        seq_lens_cpu=seq_cpu,
        seq_lens_sum=int(seq_cpu.sum()),
        out_cache_loc=None,
        reqs=reqs,
        global_num_tokens=None,
        global_num_tokens_for_logprob=None,
    )
    batch.req_pool_indices_cpu = verify_input.req_pool_indices_cpu
    batch.sampling_info = object.__new__(VH.HostPaddedSamplingInfo)
    spec_info = DFlashVerifyInput(
        draft_token=tokens,
        positions=rows.flat_positions,
        draft_token_num=W,
        custom_mask=None,
        capture_hidden_mode=CaptureHiddenMode.FULL,
        live_seq_lens_cpu=seq_cpu,
    )
    return batch, state, tokens, rows, verify_input, spec_info


def _state(world, batch, spec_info, out):
    """What one verify leaves behind, by value (and identity relations)."""
    backend, runner = world.chain.backend, world.chain.runner
    memo = world.worker._verify_fb_memo
    plans = backend.__dict__.get("_row_plan_memo") or {}
    return (
        None if batch.out_cache_loc is None else _digest(batch.out_cache_loc),
        batch.input_ids is spec_info.draft_token,
        batch.spec_info is spec_info,
        batch.forward_mode,
        spec_info.keep_outputs_padded,
        repr(getattr(spec_info, "padding_state", None)),
        runner.forward_pass_id,
        world.resets,
        world.hicache.waits,
        backend._slot_tables is None,
        backend.dp_rows_uniform,
        backend.tail_source_kv_layer_id,
        backend.final_hc_state,
        backend.decoder_stop_layer,
        "_row_fields_offer" in backend.__dict__,
        tuple(plans),
        tuple(memo._entries),
        tuple(_digest(t) for t in tree_util.tree_leaves(out) if isinstance(t, torch.Tensor)),
        type(out).__name__,
    )


def _run(lean_mode, *, n_cycles=None, extra=(), engram=False):
    """One arm of the script (``engram``: _engram_script on the Engram world, lean
    at bs 1 only as serving's COMMIT_IN_VERIFY_BUCKETS=2,4 leaves it): per verify
    (launch, state)."""
    lv_logger = logging.getLogger(lv.__name__)
    records = []
    with VH._layout2_env() as stack, _serving_hooks():
        for item in extra:
            stack.enter_context(item)
        if engram:
            world = _world(
                stack,
                lean_mode=lean_mode,
                hasher=stack.enter_context(_engram_path()),
                buckets=frozenset({1}),
            )
            script = _engram_script(*(() if n_cycles is None else (n_cycles,)))
        else:
            world = _world(stack, lean_mode=lean_mode)
            script = _script(*(() if n_cycles is None else (n_cycles,)))
        owner = world.owner
        carried, starts = {}, {}
        for cycle, item in enumerate(script):
            if item[0] == "prefill":
                VH._prefill(world.chain, item[1], item[2])
                if owner is not None:
                    _engram_prefill(owner, item[1], item[2])
                starts[item[1]] = item[2]
                continue
            live = item[1]
            for slot, n in live:
                starts.setdefault(slot, n)
            VH._allocate(world.chain, live)
            if owner is not None and cycle % 4:
                # Every fourth verify finds the previous commit still held and
                # lands it by reading the history.
                _step_start(owner)
            batch, state, tokens, rows, verify_input, spec_info = _step_inputs(
                world, live, starts, carried
            )
            slot_metadata.prepare(
                world.chain.backend,
                verify_input.req_pool_indices_cpu,
                reuse=True,
                kv_len_bound=max(n for _, n in live) + VH.KV_LEN_BOUND_PAD,
            )
            before = len(world.launches)
            out = world.worker._forward_target_verify(
                batch=batch,
                bucket_state=state,
                verify_tokens=tokens,
                rows=rows,
                verify_input=verify_input,
                spec_info=spec_info,
                logits_output_mode=LogitsOutputMode.FULL_VOCAB,
            )
            launches = world.launches[before:]
            state_after = _state(world, batch, spec_info, out)
            if owner is not None:
                # The history the verify left (read without landing anything).
                state_after += (_digest(world.chain.policy._engram_hasher.history),)
                _hold_commit(owner, tokens, state.req_pool_indices, live)
            records.append((launches, state_after))
        world.final_kv = world.target_kv.clone()
        world.memo_misses = vm.STATS["miss"]
        world.router_after = call_router.ROUTER[0]
    del lv_logger
    lean = world.worker._lean_verify
    world.counts = dict(lean.counts) if lean is not None else {}
    return world, records


@functools.cache
def _arms():
    return _run(""), _run("1")


def _verifies():
    return [item for item in _script() if item[0] == "verify"]


# --- tests -----------------------------------------------------------------------------


def test_script_covers_joins_finishes_and_both_row_buckets():
    verifies = _verifies()
    assert len(verifies) >= 100
    rows = collections.Counter(len(live) * W for _, live in verifies)
    assert set(rows) == {W, 2 * W}, rows
    (off_world, off), _ = _arms()
    # Every verify launches the verify executable once, at its bucket.
    assert all(len(launches) == 1 for launches, _ in off)
    assert len({launches[0][0] for launches, _ in off}) == 2
    # Besides the 5 slot-set changes, the slot tables change as lengths grow.
    assert off_world.memo_misses > 5, off_world.memo_misses


def test_lean_matches_the_full_chain_bitwise():
    (off_world, off), (on_world, on) = _arms()
    assert len(off) == len(on)
    for i, ((l_off, s_off), (l_on, s_on)) in enumerate(zip(off, on)):
        assert l_off == l_on, f"verify {i}: launch inputs differ"
        assert s_off == s_on, f"verify {i}: state differs"
    assert torch.equal(off_world.final_kv, on_world.final_kv)
    assert int(on_world.final_kv.abs().sum()) > 0


def test_most_verifies_go_lean():
    _, (on_world, on) = _arms()
    counts = on_world.counts
    assert counts["steps"] == len(on)
    assert counts.get("lean", 0) >= 0.8 * len(on), counts
    assert counts.get("record", 0) >= 3, counts
    assert counts.get("confirm", 0) >= 3, counts
    # The slot-table changes and joins / finishes are full-chain verifies.
    assert any(k.startswith("full:") for k in counts), counts


def test_check_mode_compares_each_executables_first_lean_verifies():
    """check: the first CHECK_LAUNCHES lean verifies of each executable (6 and
    12 rows) run the full chain, which binds the very inputs the record gave;
    outputs and state stay the plain chain's."""
    (off_world, off), (on_world, _) = _arms()
    world, records = _run("check")
    assert [r for r in records] == [r for r in off]
    assert torch.equal(world.final_kv, off_world.final_kv)
    counts = world.counts
    assert counts["checks"] == 2 * lv.CHECK_LAUNCHES, counts
    assert counts["lean"] == on_world.counts["lean"] - counts["checks"], counts


def _stale_bind():
    """A mutant: a record binds the tensors of its first lean verify again
    instead of each step's own sources."""
    bind = lv._Record.bind
    kept = {}

    def stale(self, roots):
        inputs = bind(self, roots)
        if inputs is None:
            return None
        first = kept.setdefault(id(self), list(inputs))
        return [first[i] if t is not first[i] else t for i, t in enumerate(inputs)]

    return patch.object(lv._Record, "bind", stale)


def test_check_mode_fails_loud_on_a_stale_bind():
    with pytest.raises(RuntimeError, match="LEAN_VERIFY check"):
        _run("check", extra=(_stale_bind(),))


def _first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def _no_staleness_checks():
    """A mutant: a confirmed record serves without the memo entry, slot table and
    row-plan checks."""

    def servable(self, record, memo_key, verify_input, spec_info):
        if record is None or record.confirmed < lv.CONFIRMATIONS:
            return "first", None
        return None, ab.row_plan(self.backend, record.fb_entry.row_key) or SimpleNamespace(
            tables=record.plan_tables
        )

    return patch.object(lv.LeanVerify, "_servable", servable)


def _lean_without(part):
    """A mutant of the lean path only (the full chain keeps every step): the
    lean verify without one thing it repeats from the chain."""
    lean = lv.LeanVerify._lean

    def mutant(self, key, record, plan, inputs, batch, bucket_state, rows, spec_info):
        saved = dict(vars(batch))
        padding = vars(spec_info).get("padding_state")
        with contextlib.ExitStack() as stack:
            if part == "backend_fields":
                stack.enter_context(
                    patch.object(ab, "lean_skip_metadata", lambda *a, **k: None)
                )
            if part == "hicache_gate":
                stack.enter_context(
                    patch.object(self.shim, "wait_for_hicache_reload", lambda: None)
                )
            out = lean(
                self, key, record, plan, inputs, batch, bucket_state, rows, spec_info
            )
        if part == "batch_writes":
            for name in ("out_cache_loc", "input_ids", "spec_info", "forward_mode"):
                setattr(batch, name, saved[name])
        if part == "padding_record":
            spec_info.padding_state = padding
        return out

    return patch.object(lv.LeanVerify, "_lean", mutant)


@pytest.mark.parametrize(
    "mutant",
    [
        "stale_bind",
        "no_staleness_checks",
        "padding_record",
        "batch_writes",
        "backend_fields",
        "hicache_gate",
    ],
)
def test_mutants_break_the_on_off_comparison(mutant):
    """Each part of the lean path the comparison guards: without it some lean
    verify's launch inputs or left state differ from the full chain's."""
    (_, off), _ = _arms()
    if mutant == "stale_bind":
        extra = (_stale_bind(),)
    elif mutant == "no_staleness_checks":
        extra = (_no_staleness_checks(),)
    else:
        extra = (_lean_without(mutant),)
    _, records = _run("1", extra=extra)
    first = _first_difference(off, records)
    assert first is not None, mutant
    # Not before the first lean verify (the full chain is unchanged).
    assert first >= 3, (mutant, first)


def test_flag_off_records_nothing_and_leaves_no_router():
    (off_world, _), (on_world, _) = _arms()
    assert off_world.worker._lean_verify is None and off_world.counts == {}
    assert off_world.router_after is None
    # The capture router is restored after every full chain.
    assert on_world.router_after is None


# --- the Engram device history carried into the verify -----------------------------------


@functools.cache
def _engram_arms():
    return _run("", engram=True), _run("1", engram=True)


def _six_row_verifies():
    return sum(
        1 for item in _engram_script() if item[0] == "verify" and len(item[1]) == 1
    )


def test_engram_history_is_a_step_source_and_most_verifies_go_lean():
    """Regression (T-451): the Engram history the verify binds
    (metadata.engram[1].history) is held behind EngramDeviceHistory's history
    property and rebound by every commit; read as a constant, every record was
    replaced there and no verify went lean. Each 6-row verify must bind its step's
    history and launch bitwise as the full chain, and most go lean."""
    (off_world, off), (on_world, on) = _engram_arms()
    assert _six_row_verifies() >= 100
    (artifact,) = [a for k, a in off_world.compiled.cache.items() if k[2] == 1]
    paths = {tree_util.keystr(p) for p in artifact.tensor_inputs_key_paths}
    assert "[0][0].engram[1].history" in paths
    assert len(off) == len(on)
    for i, ((l_off, s_off), (l_on, s_on)) in enumerate(zip(off, on)):
        assert l_off == l_on, f"verify {i}: launch inputs differ"
        assert s_off == s_on, f"verify {i}: state differs"
    assert torch.equal(off_world.final_kv, on_world.final_kv)
    counts = on_world.counts
    assert counts["steps"] == _six_row_verifies(), counts
    assert counts["lean"] >= 0.9 * counts["steps"], counts
    assert not any(k.startswith("replaced:input") for k in counts), counts


def test_engram_check_mode_finds_the_lean_inputs():
    """check over the Engram world: the bs-1 executable's first CHECK_LAUNCHES lean
    verifies run the full chain, which binds the very tensors the record gave
    (the history among them); nothing raises and every launch is the chain's."""
    (_, off), _ = _engram_arms()
    world, records = _run("check", engram=True)
    assert records == off
    assert world.counts["checks"] == lv.CHECK_LAUNCHES, world.counts


def test_engram_lean_lands_a_held_commit_before_binding():
    """A mutant reading the history off the hasher (a plain attribute) instead of
    the device history's property: a lean verify whose step still holds the last
    commit (relay pad's RELAY_AT_STEP_START) binds the history without it."""
    (_, off), _ = _engram_arms()
    hasher_root = patch.object(
        lv.LeanVerify, "_engram_owner", lambda self: self.policy._engram_hasher
    )
    _, records = _run("1", engram=True, extra=(hasher_root,))
    first = _first_difference(off, records)
    assert first is not None and first >= 4, first


def test_recording_stops_after_repeated_misses(caplog):
    """Regression (T-451: a record built and thrown away on every verify, ~365 us
    of host each): when records cannot repeat (here the walk without the Engram
    root), recording stops after KEY_STRIKES misses of a key and PROCESS_STRIKES
    across keys, and the verifies that cannot serve run the chain alone, without
    the source walk or the capture router; the launches stay the chain's."""
    (_, off), _ = _engram_arms()
    source_paths, capturing = lv._source_paths, lv._capturing
    captures = []

    def without_engram(roots):
        engram = lv._ROOT_NAMES.index("engram")
        return source_paths((*roots[:engram], None, *roots[engram + 1 :]))

    def counted(program):
        captures.append(program)
        return capturing(program)

    caplog.set_level("INFO", logger=lv.logger.name)
    world, records = _run(
        "1",
        engram=True,
        extra=(
            patch.object(lv, "_source_paths", without_engram),
            patch.object(lv, "_capturing", counted),
        ),
    )
    assert records == off
    counts = world.counts
    assert counts.get("lean", 0) == 0, counts
    assert len(captures) <= 0.1 * counts["steps"], (len(captures), counts)
    assert counts["stopped"] + len(captures) == counts["steps"], counts
    assert counts["stop:key"] >= 2 and counts["stop:process"] >= 1, counts
    lines = [r.getMessage() for r in caplog.records]
    assert any("record_stopped scope=key" in line for line in lines)
    assert any("record_stopped scope=process" in line for line in lines)
    assert any(
        "record_replaced why=input:[0][0].engram[1].history" in line for line in lines
    )


# The c4 recipe's flags read at import: STEP_START_IN_DRAFT adds the verify's
# rows_in_trace to the metadata inputs; LAUNCH_INPUTS_FAST binds packed bases.
_IMPORT_ENV = {
    "SGLANG_TPU_DSV41_STEP_START_IN_DRAFT": "1",
    "SGLANG_TPU_DSV41_LAUNCH_INPUTS_FAST": "1",
}

_CHILD = textwrap.dedent(
    """
    import json, logging, sys
    logging.disable(logging.CRITICAL)
    import torch
    from jax import tree_util
    import test_dsv41_lean_verify as T
    from sglang_tpu.models.deepseek_v41 import attention_backend as ab

    (off_world, off) = T._run("", engram=True)
    (artifact,) = [a for k, a in off_world.compiled.cache.items() if k[2] == 1]
    result = {
        "fields_on": ab.STEP_START_FIELDS_ON,
        "fast": ab.LAUNCH_INPUTS_FAST,
        "paths": [tree_util.keystr(p) for p in artifact.tensor_inputs_key_paths],
    }
    for mode in ("1", "check"):
        world, records = T._run(mode, engram=True)
        result[mode] = {
            "counts": world.counts,
            "same": records == off,
            "kv": bool(torch.equal(world.final_kv, off_world.final_kv)),
        }
    print("RESULT " + json.dumps(result))
    """
)


def test_engram_world_with_the_recipes_import_time_flags():
    """The Engram world in a process importing with STEP_START_IN_DRAFT and
    LAUNCH_INPUTS_FAST on, as c4 serving: the verify's rows_in_trace inputs are
    bound too, and still most verifies go lean bitwise as the chain, with
    check clean."""
    env = dict(os.environ, **_IMPORT_ENV)
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p and os.path.isdir(p))
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD],
        capture_output=True,
        text=True,
        timeout=900,
        env=env,
        cwd=os.path.dirname(os.path.abspath(__file__)),
        stdin=subprocess.DEVNULL,
    )
    lines = [x for x in proc.stdout.splitlines() if x.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stderr[-4000:]
    result = json.loads(lines[-1][len("RESULT ") :])
    assert result["fields_on"] and result["fast"], result
    assert "[0][0].rows_in_trace.positions" in result["paths"], result["paths"]
    lean, check = result["1"], result["check"]
    assert lean["same"] and lean["kv"] and check["same"] and check["kv"], result
    counts = lean["counts"]
    assert counts["lean"] >= 0.9 * counts["steps"], counts
    assert check["counts"]["checks"] == lv.CHECK_LAUNCHES, check


def test_invalid_flag_value_raises():
    with patch.dict("os.environ", {"SGLANG_TPU_DSV41_LEAN_VERIFY": "on"}):
        with pytest.raises(ValueError, match="SGLANG_TPU_DSV41_LEAN_VERIFY"):
            lv.mode()
    with patch.dict("os.environ", {"SGLANG_TPU_DSV41_LEAN_VERIFY": ""}):
        assert lv.mode() == ""


def _decided(
    *, mode="1", memo=True, civ_buckets=None, buckets=(1, 2, 4), **runner_parts
):
    """TpuBlockSpecWorker._lean_verify_decision on a worker shell: ``buckets``;
    COMMIT_IN_VERIFY fusing ``civ_buckets`` (None: off)."""
    from sglang_tpu.experimental.speculative import block_spec_worker as bsw

    parts = dict(
        canary_manager=None,
        msprobe_debugger=None,
        eplb_manager=None,
        hisparse_coordinator=None,
        uocr_greedy_graph=None,
        lora_manager=None,
    )
    parts.update(runner_parts)
    runner = SimpleNamespace(
        attn_backend=object(),
        compile_policy=SimpleNamespace(compiled_forward_shim=object()),
        model=SimpleNamespace(),
        enable_elastic_ep=False,
        **parts,
    )
    w = object.__new__(bsw.TpuBlockSpecWorker)
    w.__dict__.update(
        _target_worker=SimpleNamespace(model_runner=runner),
        _verify_fb_memo=object() if memo else None,
        _commit_in_verify=civ_buckets is not None,
        _commit_in_verify_buckets=frozenset(civ_buckets or ()),
        _dp_attention=False,
        num_verify_rows=W,
        _compile_policy=lambda: None,
        _bucket_sizes=lambda: buckets,
    )
    with patch.object(bsw, "_direct_program", lambda policy: object()), patch.dict(
        "os.environ", {"SGLANG_TPU_DSV41_LEAN_VERIFY": mode}
    ):
        return w._lean_verify_decision()


def test_decision_serves_all_buckets_including_commit_in_verify(caplog):
    """Lean verify serves all decode buckets, including COMMIT_IN_VERIFY's fused
    buckets; without a needed part it is off, logged."""
    caplog.set_level("INFO", logger=lv.logger.name)
    assert _decided(civ_buckets=(2, 4)).buckets == frozenset({1, 2, 4})
    assert _decided().buckets == frozenset({1, 2, 4})
    assert _decided(mode="check", civ_buckets=(1, 2, 4)).check is True
    assert _decided(buckets=()) is None
    assert _decided(memo=False) is None
    assert _decided(canary_manager=object()) is None
    assert _decided(mode="") is None
    lines = [r.getMessage() for r in caplog.records if "site=lean_verify" in r.getMessage()]
    assert lines == [
        "[dsv41] site=lean_verify mode=1 used=True why=verify_fb_memo buckets=[1, 2, 4] check=False",
        "[dsv41] site=lean_verify mode=1 used=True why=verify_fb_memo buckets=[1, 2, 4] check=False",
        "[dsv41] site=lean_verify mode=check used=True why=verify_fb_memo buckets=[1, 2, 4] check=True",
        "[dsv41] site=lean_verify mode=1 used=False why=no_bucket",
        "[dsv41] site=lean_verify mode=1 used=False why=verify_fb_memo_off",
        "[dsv41] site=lean_verify mode=1 used=False why=canary_manager",
    ]


# --- slot-table refresh and constant write guard ----------------------------------------


def test_slot_table_refresh_recovers_in_one_step_and_passes_exhaustive_check():
    """Slot-table page crossings refresh a confirmed record in 1 full-chain step
    (instead of 3) with zero replacements, and every single lean verify passes
    check mode against the full chain."""
    (_, off), (on_world, _) = _engram_arms()
    counts = on_world.counts
    assert counts.get("refresh", 0) >= 2, counts
    assert not any(k.startswith("replaced:") for k in counts), counts
    assert counts["lean"] >= 0.95 * counts["steps"], counts
    with patch.object(lv, "CHECK_LAUNCHES", 500):
        check_world, check_records = _run("check", engram=True)
    assert check_records == off
    assert check_world.counts["checks"] == on_world.counts["lean"], check_world.counts


def test_constant_in_place_write_invalidates_lean_record():
    """Mutating a recorded constant tensor in-place bumps _version and forces a
    full-chain fallback (full:written) instead of serving a stale constant."""
    (_, off), _ = _arms()
    orig_lean = lv.LeanVerify._lean
    mutated = [False]

    def bump_after_first_lean(self, key, record, plan, inputs, *args, **kwargs):
        out = orig_lean(self, key, record, plan, inputs, *args, **kwargs)
        if not mutated[0] and record.guarded:
            mutated[0] = True
            # Write in place on a recorded constant, then restore value (version moved).
            kept = record.guarded[0][0]
            kept.add_(0)
        return out

    world, records = _run(
        "1", extra=(patch.object(lv.LeanVerify, "_lean", bump_after_first_lean),)
    )
    assert mutated[0]
    assert records == off
    assert world.counts.get("full:written", 0) >= 1, world.counts


# --- COMMIT_IN_VERIFY + LEAN_VERIFY (fused Verify+Commit replay) ------------------------

_CIV_INPUT = object()


class _FusableArtifact:
    """_Artifact-like executable supporting commit_in_verify's fused_function
    (_fused_forward over target + writer) AND LeanVerify's bound-leaves entry."""

    mutated_input_paths = ()
    rng_device = None
    __hash__ = None

    def __init__(self, world, compiled, key, call, ignored):
        from sglang_tpu.models.deepseek_v41 import commit_in_verify as civ

        self.world = world
        self.compiled = compiled
        self.key = key
        found, self.treedef = tree_util.tree_flatten_with_path(call)
        paths, shapes, statics = [], [], []
        for path, leaf in found:
            tpath = tuple(path)
            if isinstance(leaf, torch.Tensor):
                if any(tpath[: len(p)] == p for p in ignored):
                    statics.append(None)
                else:
                    paths.append(tpath)
                    shapes.append(tuple(leaf.shape))
                    statics.append(_CIV_INPUT)
            else:
                statics.append(leaf)
        self.tensor_inputs_key_paths = tuple(paths)
        self.tensor_inputs_traced_shapes = tuple(shapes)
        self.statics = statics
        self.trace = civ._TRACE[0]

    def wait_for_compile(self):
        pass

    def _launch_plan(self):
        planned = tuple(
            (_getter(path), shape)
            for path, shape in zip(
                self.tensor_inputs_key_paths, self.tensor_inputs_traced_shapes
            )
        )
        return (
            self.tensor_inputs_key_paths,
            self.tensor_inputs_traced_shapes,
            planned,
            None,
        )

    @staticmethod
    def _planned_tensor_inputs(call, planned):
        values = []
        for get, shape in planned:
            value = get(call)
            if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
                return None
            values.append(value)
        return values

    def _append_tensor_inputs(self, call, inputs):
        values = self._planned_tensor_inputs(call, self._launch_plan()[2])
        assert values is not None, "a bound input changed shape"
        inputs.extend(values)

    def __call__(self, call, leaves=None):
        from sglang_tpu.models.deepseek_v41 import commit_in_verify as civ

        if leaves is None:
            leaves = []
            self._append_tensor_inputs(call, leaves)
        if not self.world.checking and not self.world.warming:
            self.world.launches.append(
                (self.compiled.name, self.key, tuple(_digest(t) for t in leaves))
            )
        tensors = iter(leaves)
        unflat = [next(tensors) if v is _CIV_INPUT else v for v in self.statics]
        traced = tree_util.tree_unflatten(self.treedef, unflat)
        previous = civ._TRACE[0]
        civ._TRACE[0] = self.trace
        try:
            out = self.compiled.fn(*traced[0], **traced[1])
        finally:
            civ._TRACE[0] = previous
        return out


class _FusableCompiled:
    """direct_compile.CompiledFunction stand-in compatible with both
    commit_in_verify and lean_verify."""

    def __init__(self, world, fn, *, name, key_fn, ignored=()):
        self.world = world
        self.fn = fn
        self.name = name
        self._label_name = name
        self.specialization_key = key_fn
        self.cache: dict = {}
        self._ignored = tuple(ignored)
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
            artifact = self.cache[key] = _FusableArtifact(
                self.world, self, key, (args, kwargs), self._ignored
            )
        return artifact

    def __call__(self, *args, **kwargs):
        router = call_router.ROUTER[0]
        if router is not None:
            routed = router(self, "call", args, kwargs)
            if routed is not call_router.NOT_ROUTED:
                return routed
        return self._get_artifact(args, kwargs)((args, kwargs))

    def warmup_async(self, *args, **kwargs):
        from sglang_tpu.compilation.pending_call import PendingCall

        router = call_router.ROUTER[0]
        if router is not None:
            routed = router(self, "warmup_async", args, kwargs)
            if routed is not call_router.NOT_ROUTED:
                return routed
        artifact = self._get_artifact(args, kwargs, async_compile=True)
        return PendingCall(lambda: artifact((args, kwargs)))


def _civ_verify_body(world, metadata, input_ids, positions, forward_batch, **kwargs):
    """Target verify body consuming every traced tensor leaf and writing target KV."""
    ids = input_ids.to(torch.int64)
    pos = positions.to(torch.int64)
    loc = forward_batch.out_cache_loc.to(torch.int64)
    mix = torch.zeros((), dtype=torch.float64)
    for i, leaf in enumerate(
        t
        for t in tree_util.tree_leaves(
            (metadata, input_ids, positions, forward_batch, kwargs)
        )
        if isinstance(t, torch.Tensor)
    ):
        mix = mix + (i + 1) * leaf.detach().to(torch.float64).sum()
    rows = ids.shape[0]
    hidden = torch.stack(
        [ids.double(), pos.double(), loc.double(), mix.expand(rows)]
        + [torch.full((rows,), float(i)) for i in range(HIDDEN - 4)],
        dim=1,
    ).to(torch.float32)
    if forward_batch.logits_output_mode is LogitsOutputMode.DISTRIBUTED_TOP_K:
        base = (ids * 3 + pos + mix.to(torch.int64)).remainder(VOCAB - 4)
        top_ids = (base[:, None] + torch.arange(4, dtype=torch.int64)[None, :]).to(
            torch.int32
        )
        top_logits = torch.full((rows, 4), 4.0, dtype=torch.float32)
        if not world.checking and not world.warming:
            world.target_kv.index_copy_(0, loc % KV_ROWS, ids * 5 + pos)
        return LogitsProcessorOutput(
            next_token_logits=None,
            hidden_states=hidden,
            next_token_global_top_k_logits=top_logits,
            next_token_global_top_k_token_ids=top_ids,
        )
    logits = (
        (ids[:, None] * 3 + pos[:, None]).double()
        + torch.arange(VOCAB, dtype=torch.float64)[None, :]
        + mix
    ).remainder(17.0).to(torch.float32)
    if not world.checking and not world.warming:
        world.target_kv.index_copy_(0, loc % KV_ROWS, ids * 5 + pos)
    return LogitsProcessorOutput(next_token_logits=logits, hidden_states=hidden)


def _civ_writer_body(
    world,
    *,
    target_hidden,
    cache_loc,
    positions,
    cache_loc_2d,
    accept_variant,
    accept_inputs,
):
    """Commit's fused accept + draft KV writer body."""
    target, draft_tokens, num_verify_drafts, seq_lens, live_mask = accept_inputs
    pbs = int(cache_loc_2d.shape[0])
    if accept_variant.endswith("_top_k"):
        picked = target[:, 0].reshape(pbs, W).to(torch.int64)
    else:
        picked = target.argmax(dim=-1).reshape(pbs, W).to(torch.int64)
    matches = (picked[:, : W - 1] == draft_tokens.to(torch.int64)).to(torch.int64)
    accept_lens = (matches.sum(dim=1) + 1) * live_mask.to(torch.int64)
    accept_lens = torch.minimum(accept_lens, num_verify_drafts.to(torch.int64) + 1)
    # Write accepted rows into draft KV at the step's ring slots.
    if not world.checking and not world.warming:
        vals = (
            target_hidden.sum(dim=1).to(torch.int64)
            + positions.to(torch.int64)
            + seq_lens.repeat_interleave(W).to(torch.int64)
        )
        world.draft_kv.index_copy_(0, cache_loc.to(torch.int64) % KV_ROWS, vals)
    packed = torch.cat(
        [picked.reshape(-1), accept_lens, cache_loc_2d.reshape(-1) % KV_ROWS]
    )
    return (packed, picked, accept_lens)


def _civ_writer_key(
    *,
    target_hidden,
    cache_loc,
    positions,
    cache_loc_2d,
    accept_variant,
    accept_inputs,
):
    return (
        "draft_kv_writer",
        tuple(target_hidden.shape),
        target_hidden.dtype,
        tuple(cache_loc.shape),
        tuple(positions.shape),
        tuple(cache_loc_2d.shape),
        accept_variant,
        tuple((tuple(t.shape), t.dtype) for t in accept_inputs),
    )


def _run_civ_lean(
    *,
    civ_mode: str,
    lean_mode: str,
    civ_buckets: frozenset[int] = frozenset({1, 2}),
    lean_buckets: frozenset[int] = frozenset({1, 2}),
    n_cycles: int = 120,
    rank_check_every: int = 0,
    mode_fn=None,
    forget_at: tuple[int, set[str]] | None = None,
    skip_unselected: bool = False,
    engram: bool = True,
    extra=(),
):
    """End-to-end real verify chain + COMMIT_IN_VERIFY + LEAN_VERIFY on CPU."""
    from sglang_tpu.experimental.speculative.spec_types import PendingAccept
    from sglang_tpu.models.deepseek_v41 import commit_in_verify as civ

    civ.reset()
    records = []
    with VH._layout2_env() as stack, _serving_hooks():
        stack.enter_context(
            tpu_envs.SGLANG_TPU_DSV41_COMMIT_IN_VERIFY.override(civ_mode)
        )
        stack.enter_context(
            tpu_envs.SGLANG_TPU_DSV41_COMMIT_IN_VERIFY_SKIP_UNSELECTED.override(
                skip_unselected
            )
        )
        for item in extra:
            stack.enter_context(item)
        hasher = stack.enter_context(_engram_path()) if engram else None
        chain = VH._chain(stack)
        VH._serving_path(chain, stack)
        runner, policy, backend = chain.runner, chain.policy, chain.backend
        world = SimpleNamespace(
            chain=chain,
            launches=[],
            target_kv=torch.zeros((KV_ROWS,), dtype=torch.int64),
            draft_kv=torch.zeros((KV_ROWS,), dtype=torch.int64),
            resets=0,
            checking=False,
            warming=False,
            owner=None if hasher is None else engram_host.device_history(hasher),
        )
        ignored_target = _ignored_paths(policy)
        # Fused call shifts target args right by 1 (commit_in_verify_writer is [0][0]).
        ignored_fused = tuple(
            (
                tree_util.SequenceKey(0),
                tree_util.SequenceKey(p[1].idx + 1),
                *p[2:],
            )
            for p in ignored_target
        )

        def fake_direct_compile(fn, *, specialization_key, **_):
            return _FusableCompiled(
                world,
                fn,
                name="commit_in_verify",
                key_fn=specialization_key,
                ignored=ignored_fused,
            )

        stack.enter_context(
            patch.object(civ, "_DIRECT_COMPILE", [fake_direct_compile])
        )
        orig_check_launch = civ._check_launch

        def unlogged_check(*args):
            world.checking = True
            try:
                return orig_check_launch(*args)
            finally:
                world.checking = False

        stack.enter_context(patch.object(civ, "_check_launch", unlogged_check))

        target_prog = _FusableCompiled(
            world,
            functools.partial(_civ_verify_body, world),
            name="target_verify",
            key_fn=policy._direct_compile_specialization_key,
            ignored=ignored_target,
        )
        writer_prog = _FusableCompiled(
            world,
            functools.partial(_civ_writer_body, world),
            name="draft_kv_writer",
            key_fn=_civ_writer_key,
        )
        rank_tensor = torch.tensor([3], dtype=torch.int32)

        def call(input_ids, positions, forward_batch, **kwargs):
            return target_prog(
                traced_attention_metadata(backend),
                input_ids,
                positions,
                forward_batch,
                attention_rank_tensors=(rank_tensor,),
                **kwargs,
            )

        if hasher is None:
            shim = CompiledForwardShim(call, policy=policy)
        else:
            shim = cp._EngramCompiledForwardShim(
                cp._carrying_engram(call), policy=policy
            )
            chain.model._tpu_host_engram_coordinator = object()
        chain.model.forward = shim
        policy.compiled_forward_shim = shim
        policy.direct_program = target_prog
        policy._engram_hasher = hasher
        counter = _Counter()
        runner.token_to_kv_pool = SimpleNamespace(layer_transfer_counter=counter)
        world.hicache = counter

        def reset_rows():
            world.resets += 1

        runner._reset_new_request_rows = reset_rows
        runner.forward_observer = None
        target_worker = object.__new__(TpModelWorker)
        target_worker.__dict__.update(
            _model_runner=runner,
            dllm_algorithm=None,
            pp_group=SimpleNamespace(is_last_rank=True),
        )
        worker = object.__new__(_Worker)
        worker.__dict__.update(
            _target_worker=target_worker,
            num_verify_rows=W,
            _step_host_rows=None,
            _rows_in_trace_step=True,
            _b_bucketer=lambda: SimpleNamespace(buckets=list(VH.BS_BUCKETS)),
        )
        vm.STATS.update(hit=0, miss=0, bypass=0, kept=0, last_miss="")
        worker._verify_fb_memo = vm.new_memo(log_interval=1000)

        all_drafts = {
            pbs: torch.full((pbs,), W - 1, dtype=torch.int64) for pbs in VH.BS_BUCKETS
        }

        def make_ring_and_accept(pbs, live_count, cycle, target_tensor, seq_lens, variant):
            base_loc = (cycle * 13 + 7) % (KV_ROWS - pbs * W - 1) + 1
            flat_locs = torch.arange(base_loc, base_loc + pbs * W, dtype=torch.int64)
            flat_pos = torch.arange(pbs * W, dtype=torch.int64) + cycle
            ring = VerifyRows(
                positions=flat_pos.reshape(pbs, W).clone(),
                cache_locs=flat_locs.reshape(pbs, W).clone(),
                flat_positions=flat_pos,
                flat_cache_locs=flat_locs,
            )
            draft_tokens = (
                torch.arange(pbs * (W - 1), dtype=torch.int64).reshape(pbs, W - 1)
                + cycle
            ) % VOCAB
            live_mask = torch.tensor(
                [1] * live_count + [0] * (pbs - live_count), dtype=torch.int64
            )
            accept = PendingAccept(
                variant=variant,
                inputs=(
                    target_tensor,
                    draft_tokens,
                    all_drafts[pbs],
                    seq_lens,
                    live_mask,
                ),
            )
            return ring, accept

        # Warm COMMIT_IN_VERIFY forms through the real civ.recorder().
        if civ_mode:
            civ.register_program(target_prog, role="target")
            civ.register_program(writer_prog, role="writer")
            civ.install_router()
            civ.log_decision(True, "cpu_test")
            saved_rtt = backend.req_to_token.clone()
            saved_alloc = dict(chain.allocated)
            world.warming = True
            try:
                warm_starts = {1: 250, 2: 250}
                for pbs in sorted(civ_buckets):
                    warm_live = [(s + 1, 250) for s in range(pbs)]
                    VH._allocate(chain, warm_live)
                    if world.owner is not None:
                        for s, n in warm_live:
                            _engram_prefill(world.owner, s, n)
                    for logits_mode, variant in (
                        (LogitsOutputMode.FULL_VOCAB, "greedy_logits"),
                        (LogitsOutputMode.DISTRIBUTED_TOP_K, "greedy_top_k"),
                    ):
                        field = civ.target_field(variant)
                        name = f"bs{pbs}/{variant}"

                        def run_warm_verify():
                            b, st, tok, rws, vi, si = _step_inputs(
                                world, warm_live, warm_starts, {}
                            )
                            slot_metadata.prepare(
                                backend,
                                vi.req_pool_indices_cpu,
                                reuse=True,
                                kv_len_bound=250 + VH.KV_LEN_BOUND_PAD,
                            )
                            return worker._forward_target_verify(
                                batch=b,
                                bucket_state=st,
                                verify_tokens=tok,
                                rows=rws,
                                verify_input=vi,
                                spec_info=si,
                                logits_output_mode=logits_mode,
                            )

                        with civ.recorder(name, field) as rec:
                            run_warm_verify()
                            ring, acc = make_ring_and_accept(
                                pbs,
                                pbs,
                                0,
                                getattr(rec.probe.out, field),
                                torch.full((pbs,), 250, dtype=torch.int64),
                                variant,
                            )
                            writer_prog(
                                target_hidden=getattr(rec.probe.out, civ.HIDDEN_FIELD),
                                cache_loc=ring.flat_cache_locs,
                                positions=ring.flat_positions,
                                cache_loc_2d=ring.cache_locs,
                                accept_variant=acc.variant,
                                accept_inputs=acc.inputs,
                            )
                            run_warm_verify()
                            rec.register(variant, pbs)
            finally:
                world.warming = False
                # Reset memos and pools so serving starts clean in all arms.
                backend.req_to_token.copy_(saved_rtt)
                chain.allocated.clear()
                chain.allocated.update(saved_alloc)
                backend.__dict__.pop("_slot_table_cache", None)
                vm.STATS.update(hit=0, miss=0, bypass=0, kept=0, last_miss="")
                worker._verify_fb_memo = vm.new_memo(log_interval=1000)
                backend.__dict__.pop("_row_plan_memo", None)
                world.target_kv.zero_()
                world.draft_kv.zero_()
                if world.owner is not None:
                    world.owner.write_rows(
                        [1, 2], torch.zeros((2, 2), dtype=torch.int64)
                    )
                runner.forward_pass_id = 0
                world.resets = 0
                world.hicache.waits = 0

        if lean_mode:
            worker._lean_verify = lv.LeanVerify(
                program=target_prog,
                memo=worker._verify_fb_memo,
                runner=runner,
                buckets=lean_buckets,
                width=W,
                check=lean_mode == "check",
            )
        world.worker = worker

        script = _script(n_cycles)
        owner = world.owner
        carried, starts = {}, {}
        verify_idx = 0
        for cycle, item in enumerate(script):
            if item[0] == "prefill":
                VH._prefill(chain, item[1], item[2])
                if owner is not None:
                    _engram_prefill(owner, item[1], item[2])
                starts[item[1]] = item[2]
                continue
            if forget_at is not None and verify_idx == forget_at[0]:
                civ.forget(forget_at[1])
            live = item[1]
            for slot, n in live:
                starts.setdefault(slot, n)
            VH._allocate(chain, live)
            if owner is not None and cycle % 4:
                _step_start(owner)
            batch, state, tokens, rows, verify_input, spec_info = _step_inputs(
                world, live, starts, carried
            )
            pbs = int(state.seq_lens.shape[0])
            logits_mode = (
                LogitsOutputMode.FULL_VOCAB
                if mode_fn is None
                else mode_fn(verify_idx, pbs)
            )
            variant = (
                "greedy_top_k"
                if logits_mode is LogitsOutputMode.DISTRIBUTED_TOP_K
                else "greedy_logits"
            )
            slot_metadata.prepare(
                backend,
                verify_input.req_pool_indices_cpu,
                reuse=True,
                kv_len_bound=max(n for _, n in live) + VH.KV_LEN_BOUND_PAD,
            )
            is_rank_check = (
                rank_check_every > 0 and verify_idx > 0 and verify_idx % rank_check_every == 0
            )
            if civ_mode:
                selected = pbs in civ_buckets
                if not selected:
                    stand_ins, why = None, None
                elif is_rank_check:
                    stand_ins, why = None, "rank_check"
                else:
                    stand_ins = civ.stand_ins(variant, pbs)
                    why = "form_unwarmed" if stand_ins is None else None
                win_cm = (
                    contextlib.nullcontext(None)
                    if (skip_unselected and not selected)
                    else civ.window(
                        f"bs{pbs}", stand_ins=stand_ins, why=why, selected=selected
                    )
                )
            else:
                stand_ins = None
                win_cm = contextlib.nullcontext(None)

            before = len(world.launches)
            with win_cm as win:
                ring, plan_accept = make_ring_and_accept(
                    pbs,
                    len(live),
                    cycle,
                    None if stand_ins is None else stand_ins[1],
                    state.seq_lens,
                    variant,
                )
                if win is not None:
                    win.begin_plan(rows=ring, accept=plan_accept)
                    try:
                        writer_prog(
                            target_hidden=stand_ins[0],
                            cache_loc=ring.flat_cache_locs,
                            positions=ring.flat_positions,
                            cache_loc_2d=ring.cache_locs,
                            accept_variant=plan_accept.variant,
                            accept_inputs=plan_accept.inputs,
                        )
                    except civ.Planned:
                        pass
                verify_out = worker._forward_target_verify(
                    batch=batch,
                    bucket_state=state,
                    verify_tokens=tokens,
                    rows=rows,
                    verify_input=verify_input,
                    spec_info=spec_info,
                    logits_output_mode=logits_mode,
                )
                target_field_val = getattr(verify_out, civ.target_field(variant))
                commit_accept = PendingAccept(
                    variant=variant,
                    inputs=(target_field_val, *plan_accept.inputs[1:]),
                )
                writer_out = (
                    civ.take(
                        target_hidden=verify_out.hidden_states,
                        rows=ring,
                        accept=commit_accept,
                    )
                    if civ_mode
                    else None
                )
                if writer_out is None:
                    writer_out = writer_prog(
                        target_hidden=verify_out.hidden_states,
                        cache_loc=ring.flat_cache_locs,
                        positions=ring.flat_positions,
                        cache_loc_2d=ring.cache_locs,
                        accept_variant=commit_accept.variant,
                        accept_inputs=commit_accept.inputs,
                    )
            launches = world.launches[before:]
            state_after = _state(world, batch, spec_info, verify_out) + (
                tuple(_digest(t) for t in writer_out),
            )
            if owner is not None:
                state_after += (_digest(policy._engram_hasher.history),)
                _hold_commit(owner, tokens, state.req_pool_indices, live)
            records.append((launches, state_after))
            verify_idx += 1

        world.final_target_kv = world.target_kv.clone()
        world.final_draft_kv = world.draft_kv.clone()
        world.civ_counts = civ.counts()
        world.router_after = call_router.ROUTER[0]
        lean = world.worker._lean_verify
        world.lean_counts = dict(lean.counts) if lean is not None else {}
        world.lean_sources = (
            {
                k: [f"{r.path(pos)}<-{lv._source_str(g.source)}" for pos, g in r.per_step]
                for k, r in lean.records.items()
            }
            if lean is not None
            else {}
        )
    civ.reset()
    return world, records


def test_civ_bs1_lean_verify_bitwise_and_take_state():
    """COMMIT_IN_VERIFY_BUCKETS='1,2' with LEAN_VERIFY='1' replays fused
    Verify+Commit executables at bs=1 and bs=2 bitwise identically to full-chain
    COMMIT_IN_VERIFY and to separate programs, with exact take() state handoff."""
    sep_world, sep = _run_civ_lean(civ_mode="", lean_mode="")
    civ_world, civ_only = _run_civ_lean(civ_mode="1", lean_mode="")
    both_world, both = _run_civ_lean(civ_mode="1", lean_mode="1")

    assert len(both) == len(civ_only) == len(sep) == 120
    # Outputs, writer outputs, host state and both KV pools are bitwise equal across all three.
    for i, ((_, s_sep), (l_civ, s_civ), (l_both, s_both)) in enumerate(
        zip(sep, civ_only, both)
    ):
        assert s_both == s_civ == s_sep, f"verify {i}: state or outputs differ"
        assert l_both == l_civ, f"verify {i}: fused executable bound inputs differ"
        assert len(l_both) == 1 and l_both[0][0] == "commit_in_verify", l_both
    assert torch.equal(both_world.final_target_kv, sep_world.final_target_kv)
    assert torch.equal(both_world.final_draft_kv, sep_world.final_draft_kv)
    assert int(both_world.final_draft_kv.abs().sum()) > 0
    # Every step fused; most steps went lean with slot-table refreshes and zero replacements.
    assert both_world.civ_counts["fused"] == civ_world.civ_counts["fused"] == 120
    lc = both_world.lean_counts
    assert lc["steps"] == 120 and lc["lean"] >= 0.85 * 120, lc
    assert lc.get("refresh", 0) >= 2, lc
    assert not any(k.startswith("replaced:") for k in lc), lc
    # Writer's dynamic inputs are bound via commit_unwired[...].
    all_srcs = [s for srcs in both_world.lean_sources.values() for s in srcs]
    assert any("<-commit_unwired[" in s for s in all_srcs), all_srcs


def test_civ_bs1_lean_verify_check_mode_and_both_check_modes():
    """LEAN_VERIFY=check validates fused Verify+Commit bound inputs (including
    commit_unwired), and composes cleanly with COMMIT_IN_VERIFY=check."""
    civ_world, civ_only = _run_civ_lean(civ_mode="1", lean_mode="")
    lean_chk_world, lean_chk = _run_civ_lean(civ_mode="1", lean_mode="check")
    assert lean_chk == civ_only
    assert torch.equal(lean_chk_world.final_draft_kv, civ_world.final_draft_kv)
    assert lean_chk_world.lean_counts["checks"] == 2 * lv.CHECK_LAUNCHES
    assert lean_chk_world.lean_counts["lean"] > 70

    # Both check modes active together: civ check runs first (full:civ_check),
    # then lean check, then lean replay.
    both_chk_world, both_chk = _run_civ_lean(civ_mode="check", lean_mode="check")
    assert both_chk == civ_only
    assert both_chk_world.civ_counts["checks"] == 2 * lv.CHECK_LAUNCHES
    assert both_chk_world.lean_counts["checks"] == 2 * lv.CHECK_LAUNCHES
    assert both_chk_world.lean_counts.get("full:civ_check", 0) > 0
    assert both_chk_world.lean_counts["lean"] > 50

    # Negative control: a stale commit_unwired bind fails LEAN_VERIFY=check loud.
    with pytest.raises(RuntimeError, match="LEAN_VERIFY check"):
        _run_civ_lean(civ_mode="1", lean_mode="check", extra=(_stale_bind(),))


def test_civ_lean_verify_safe_fallback_on_rank_check_mode_and_forget():
    """Safe fallback/invalidation across rank-check steps, logits-mode switches,
    and dropped fused forms (forget): bitwise equal to COMMIT_IN_VERIFY alone."""
    mode_fn = (
        lambda idx, pbs: LogitsOutputMode.DISTRIBUTED_TOP_K
        if (idx // 15) % 2 == 1
        else LogitsOutputMode.FULL_VOCAB
    )
    civ_world, civ_only = _run_civ_lean(
        civ_mode="1",
        lean_mode="",
        rank_check_every=11,
        mode_fn=mode_fn,
        forget_at=(75, {"bs1/greedy_logits"}),
    )
    both_world, both = _run_civ_lean(
        civ_mode="1",
        lean_mode="1",
        rank_check_every=11,
        mode_fn=mode_fn,
        forget_at=(75, {"bs1/greedy_logits"}),
    )
    assert both == civ_only
    assert torch.equal(both_world.final_target_kv, civ_world.final_target_kv)
    assert torch.equal(both_world.final_draft_kv, civ_world.final_draft_kv)
    assert both_world.civ_counts == civ_world.civ_counts
    assert both_world.civ_counts.get("fallback:rank_check", 0) >= 8
    assert both_world.civ_counts.get("fallback:form_unwarmed", 0) >= 1
    assert both_world.lean_counts["lean"] >= 0.75 * 120, both_world.lean_counts


def test_civ_lean_verify_take_guard_and_unconsumed_window_still_raise():
    """After a lean fused launch, commit_in_verify.take() still rejects wrong
    arguments and window.close() still raises if take() is never called."""
    from sglang_tpu.models.deepseek_v41 import commit_in_verify as civ

    orig_take = civ.take
    calls = [0]

    def wrong_hidden(*, target_hidden, rows, accept):
        calls[0] += 1
        if calls[0] == 5:  # lean launch step
            target_hidden = target_hidden.clone()
        return orig_take(target_hidden=target_hidden, rows=rows, accept=accept)

    with pytest.raises(RuntimeError, match="not the planned one"):
        _run_civ_lean(
            civ_mode="1",
            lean_mode="1",
            n_cycles=10,
            extra=(patch.object(civ, "take", wrong_hidden),),
        )

    calls[0] = 0

    def skip_take(*, target_hidden, rows, accept):
        calls[0] += 1
        if calls[0] == 5:  # lean launch step: simulate commit skipping take()
            return None
        return orig_take(target_hidden=target_hidden, rows=rows, accept=accept)

    with pytest.raises(RuntimeError, match="after the fused launch|never took"):
        _run_civ_lean(
            civ_mode="1",
            lean_mode="1",
            n_cycles=10,
            extra=(patch.object(civ, "take", skip_take),),
        )


def test_civ_buckets_2_4_and_lean_verify_off_zero_regression():
    """Zero regression when COMMIT_IN_VERIFY_BUCKETS excludes bs=1 (e.g. '2') or
    when LEAN_VERIFY is off, with or without SKIP_UNSELECTED."""
    ref_world, ref = _run_civ_lean(
        civ_mode="1", lean_mode="", civ_buckets=frozenset({2})
    )
    on_world, on = _run_civ_lean(
        civ_mode="1",
        lean_mode="1",
        civ_buckets=frozenset({2}),
        skip_unselected=True,
    )
    assert on == ref
    assert torch.equal(on_world.final_target_kv, ref_world.final_target_kv)
    assert torch.equal(on_world.final_draft_kv, ref_world.final_draft_kv)
    assert on_world.lean_counts["lean"] >= 0.85 * 120, on_world.lean_counts
    assert on_world.router_after is None
    # bs=1 ran standalone target_verify + draft_kv_writer; bs=2 ran commit_in_verify.
    assert any(l[0][0] == "target_verify" for l, _ in on)
    assert any(l[0][0] == "commit_in_verify" for l, _ in on)
    # LEAN_VERIFY off: nothing recorded, no lean state created.
    assert ref_world.worker._lean_verify is None and ref_world.lean_counts == {}


def test_review_hardening_guards_for_refresh_capture_and_lean_launch():
    """Unit coverage for review hardening invariants:
    1. Same-table row-plan layout switch updates the record on the non-double-hit
       step without leaving a stale record or burning a backoff strike.
    2. _Window.launch_for_capture raises on a duplicate target call after launch.
    3. is_memo_refresh requires the old constant at a changed position to be owned
       by the old memo/plan too; complete_lean_launch checks plan.key and needs_check.
    """
    from sglang_tpu.models.deepseek_v41 import commit_in_verify as civ

    # 1. Same-table row-plan layout switch on a non-double-hit step.
    tbl = torch.zeros(4)
    buf1, buf2 = (torch.ones(2),), (torch.ones(2),)
    fb1 = SimpleNamespace(batch={}, loaded={})
    plan1 = SimpleNamespace(tables=tbl, buffers=buf1, layout_str="ring")
    plan2 = SimpleNamespace(tables=tbl, buffers=buf2, layout_str="window")
    artifact = SimpleNamespace(
        mutated_input_paths=(), rng_device=None, tensor_inputs_key_paths=((),)
    )
    const = torch.tensor([1.0])
    launch1 = lv._Launch(artifact, [const], object())
    launch2 = lv._Launch(artifact, [const], object())
    runner = SimpleNamespace(
        attn_backend=SimpleNamespace(dp_rows_uniform=True),
        compile_policy=SimpleNamespace(compiled_forward_shim=object()),
    )
    lean = lv.LeanVerify(
        program=object(),
        memo=object(),
        runner=runner,
        buckets=frozenset({1}),
        width=W,
        check=False,
    )
    key = ("k",)
    lean._learn(
        key,
        fb_entry=fb1,
        plan=plan1,
        sources={},
        launch=launch1,
        unwired_len=0,
        double_hit=True,
    )
    lean._learn(
        key,
        fb_entry=fb1,
        plan=plan1,
        sources={},
        launch=launch1,
        unwired_len=0,
        double_hit=True,
    )
    assert lean.records[key].confirmed == 1 and lean.records[key].layout == "ring"
    # Non-double-hit step where fb_entry is identical but row-plan layout switched.
    lean._learn(
        key,
        fb_entry=fb1,
        plan=plan2,
        sources={},
        launch=launch2,
        unwired_len=0,
        double_hit=False,
    )
    assert lean.records[key].layout == "window"
    assert lean.records[key].plan_buffers is buf2
    assert not any(k.startswith("replaced:") for k in lean.counts)
    assert key not in lean._key_misses or lean._key_misses[key].streak == 0
    # Next double-hit confirms immediately (no extra full-chain step).
    lean._learn(
        key,
        fb_entry=fb1,
        plan=plan2,
        sources={},
        launch=launch2,
        unwired_len=0,
        double_hit=True,
    )
    assert lean.records[key].confirmed == 1

    # 2. _Window.launch_for_capture raises on duplicate target call after launch.
    stand_in_h = torch.zeros(2)
    stand_in_t = torch.zeros(2)
    win = civ._Window("bs1", (stand_in_h, stand_in_t, civ.LOGITS_FIELD), check=False)
    win.state = "launched"
    with pytest.raises(RuntimeError, match="after the fused launch"):
        win.launch_for_capture(object(), (), {})

    # 3a. is_memo_refresh rejects when old constant `kept` was NOT memo-owned.
    non_memo_const = torch.tensor([42.0])
    new_tbl = torch.zeros(4)
    fb2 = SimpleNamespace(batch={"x": new_tbl}, loaded={})
    plan_new = SimpleNamespace(tables=new_tbl, buffers=buf2, layout_str="ring")
    rec_old = lv._Record(
        lv._Launch(artifact, [non_memo_const], object()),
        sources={},
        fb_entry=fb1,
        plan=plan1,
        dp_rows_uniform=True,
    )
    rec_old.confirmed = 1
    rec_new = lv._Record(
        lv._Launch(artifact, [new_tbl], object()),
        sources={},
        fb_entry=fb2,
        plan=plan_new,
        dp_rows_uniform=True,
    )
    assert rec_old.is_memo_refresh(rec_new, fb_entry=fb2, plan=plan_new) is False
    # Contrast: when old `kept` IS owned by old plan.tables, refresh succeeds.
    rec_old_owned = lv._Record(
        lv._Launch(artifact, [tbl], object()),
        sources={},
        fb_entry=fb1,
        plan=plan1,
        dp_rows_uniform=True,
    )
    rec_old_owned.confirmed = 1
    assert rec_old_owned.is_memo_refresh(rec_new, fb_entry=fb2, plan=plan_new) is True

    # 3b. complete_lean_launch checks plan.key == fused.key[1] and not needs_check.
    wires = ((0, civ.HIDDEN_FIELD),)
    win2 = civ._Window("bs1", (stand_in_h, stand_in_t, civ.LOGITS_FIELD), check=True)
    win2.plan = civ._Plan(object(), "writer_k1", artifact, (), wires)
    win2.state = "armed"
    wrong_key_fused = civ._Fused(("v", "writer_k2"), artifact, wires, "bs1/g")
    wrong_key_fused.launches = civ.CHECK_LAUNCHES
    with pytest.raises(RuntimeError, match="incompatible window"):
        win2.complete_lean_launch(wrong_key_fused, (object(), object()))
    unchecked_fused = civ._Fused(("v", "writer_k1"), artifact, wires, "bs1/g")
    unchecked_fused.launches = 0  # needs_check() is True because check=True
    with pytest.raises(RuntimeError, match="incompatible window"):
        win2.complete_lean_launch(unchecked_fused, (object(), object()))


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
