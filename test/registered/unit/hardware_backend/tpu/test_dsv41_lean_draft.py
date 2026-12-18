# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for standalone SGLANG_TPU_DSV41_LEAN_DRAFT=1|check replay
and its coexistence with SGLANG_TPU_DSV41_COMMIT_IN_VERIFY and
SGLANG_TPU_DSV41_LEAN_VERIFY across page crossings.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import hashlib
import logging
import sys
import types
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from jax import tree_util

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import test_dsv41_lean_verify as LVT  # noqa: E402
import test_dsv41_verify_chain_harness as VH  # noqa: E402

from sglang.srt.layers.logits_processor import (  # noqa: E402
    LogitsOutputMode,
    LogitsProcessorOutput,
)
from sglang.srt.model_executor.forward_mode import (  # noqa: E402
    CaptureHiddenMode,
    ForwardMode,
)
from sglang.srt.speculative.dflash_info import DFlashVerifyInput  # noqa: E402
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402
from sglang_tpu.compilation import call_router, slot_metadata  # noqa: E402
from sglang_tpu.compilation.hybrid_linear_direct_compile import (  # noqa: E402
    traced_attention_metadata,
)
from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.experimental.speculative import block_spec_worker as bsw  # noqa: E402
from sglang_tpu.experimental.speculative.spec_types import VerifyRows  # noqa: E402
from sglang_tpu.models.deepseek_v41 import attention_backend as ab  # noqa: E402
from sglang_tpu.models.deepseek_v41 import draft_fb_memo as dm  # noqa: E402
from sglang_tpu.models.deepseek_v41 import lean_draft as ld  # noqa: E402
from sglang_tpu.models.deepseek_v41 import lean_verify as lv  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

W = VH.WIDTH
HIDDEN = VH.HIDDEN
VOCAB = VH.VOCAB
KV_ROWS = LVT.KV_ROWS

def _bits(t: torch.Tensor) -> bytes:
    return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _digest(t: torch.Tensor) -> str:
    return hashlib.sha1(
        str((t.dtype, tuple(t.shape))).encode() + _bits(t)
    ).hexdigest()[:16]


def _get_path(value, path):
    for key in path:
        if isinstance(key, tree_util.SequenceKey):
            value = value[key.idx]
        elif isinstance(key, tree_util.DictKey):
            value = value[key.key]
        else:
            value = getattr(value, key.name)
    return value


def _with_leaves(tree, replacements):
    if not replacements:
        return tree
    return tree_util.tree_map_with_path(
        lambda path, leaf: replacements.get(tuple(path), leaf), tree
    )


class _EagerArtifact:
    """Direct-compile artifact stand-in that records tensor_inputs_key_paths
    and executes ``fn`` eagerly over bound leaves (via ``call`` or ``leaves``).
    Supports unhashable semantics (``__hash__ = None``) matching _CompiledArtifact."""

    mutated_input_paths = ()
    rng_device = None
    __hash__ = None

    def __init__(self, fn, key, call, ignored, *, trace_record=None, log_list=None, tag=""):
        self.fn = fn
        self.key = key
        self.template = call
        self.trace_record = trace_record
        self.log_list = log_list
        self.tag = tag
        found, _ = tree_util.tree_flatten_with_path(call)
        paths, shapes = [], []
        for path, leaf in found:
            if any(tuple(path[: len(p)]) == p for p in ignored):
                continue
            if isinstance(leaf, torch.Tensor):
                paths.append(tuple(path))
                shapes.append(tuple(leaf.shape))
        self.tensor_inputs_key_paths = tuple(paths)
        self.tensor_inputs_traced_shapes = tuple(shapes)

    def wait_for_compile(self):
        pass

    def _launch_plan(self):
        planned = tuple(
            (lambda c, p=path: _get_path(c, p), shape)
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
        assert values is not None
        inputs.extend(values)

    def __call__(self, call, leaves=None):
        if leaves is None:
            leaves = []
            self._append_tensor_inputs(call, leaves)
        if self.log_list is not None:
            self.log_list.append((self.tag, self.key, tuple(_digest(t) for t in leaves)))
        rebuilt = _with_leaves(
            self.template,
            dict(zip(self.tensor_inputs_key_paths, leaves, strict=True)),
        )
        return self.fn(*rebuilt[0], **rebuilt[1])


class _EagerCompiled:
    """Direct-compile CompiledFunction stand-in supporting call_router,
    warmup_async, cache, _get_artifact, and lean_draft._check_pair fields."""

    def __init__(
        self,
        fn,
        *,
        specialization_key,
        ignored=(),
        model=None,
        kv_pool=None,
        log_list=None,
        tag="",
    ):
        self.fn = fn
        self.specialization_key = specialization_key
        self._ignored = tuple(ignored)
        self._ignored_argnames = ()
        self._model = model if model is not None else torch.nn.Module()
        self._model_extra_tensor_attrs = ()
        self._kv_pool = kv_pool
        self._lift_rank = 0
        self._uses_rng = False
        self._spmd_safe = False
        self._prune_unused_inputs = False
        self._bake_constants = None
        self.cache: dict = {}
        self._log_list = log_list
        self._tag = tag

    def _get_artifact(self, args, kwargs, *, async_compile=False):
        del async_compile
        key = self.specialization_key(*args, **kwargs)
        artifact = self.cache.get(key)
        if artifact is None:
            artifact = self.cache[key] = _EagerArtifact(
                self.fn,
                key,
                (args, kwargs),
                self._ignored,
                trace_record=None,
                log_list=self._log_list,
                tag=self._tag,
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
        router = call_router.ROUTER[0]
        if router is not None:
            routed = router(self, "warmup_async", args, kwargs)
            if routed is not call_router.NOT_ROUTED:
                return routed
        artifact = self._get_artifact(args, kwargs, async_compile=True)
        return artifact((args, kwargs))


class _DummyKVPool:
    supports_kv_swap = False

    def __init__(self, buf: torch.Tensor):
        self._buf = buf

    def get_state(self):
        return [self._buf]

    def set_state(self, state):
        self._buf = state[0]


def _make_fake_direct_compile(verify_ignored, log_list):
    """Replacement for lean_draft._DIRECT_COMPILE[0] on CPU."""

    def fake_direct_compile(fn, *, specialization_key, **kwargs):
        # Fused call shifts target positional args by +1 (lean_draft_draft is arg 0).
        shifted_ignored = tuple(
            ld._shifted_verify_path(p) for p in verify_ignored
        )
        return _EagerCompiled(
            fn,
            specialization_key=specialization_key,
            ignored=shifted_ignored,
            model=kwargs.get("model"),
            kv_pool=kwargs.get("kv_pool"),
            log_list=log_list,
            tag="fused",
        )

    return fake_direct_compile


@contextlib.contextmanager
def _noop_trace_ctx(call, trace_call):
    del call, trace_call
    yield


def _build_coupled_world(
    stack,
    *,
        lean_verify_mode: str = "",
    lean_draft_mode: str = "",
    poison_placeholders: bool = False,
):
    """Build a coupled draft + target-verify world sharing real DraftFbMemo,
    VerifyFbMemo, DSV41 attention_backend (SlotTables + _RowPlan + LIFT_PACKED_VIEWS),
    LeanVerify, and lean_draft."""
    ld.reset()
    stack.callback(ld.reset)

    # Target verify world (reusing test_dsv41_lean_verify's real verify chain).
    target_chain = VH._chain(stack)
    VH._serving_path(target_chain, stack)
    target_runner = target_chain.runner
    target_policy = target_chain.policy
    target_backend = target_chain.backend

    # Draft backend (separate SlotTables & _RowPlan memo, same req_to_token geometry).
    draft_chain = VH._chain(stack)
    VH._serving_path(draft_chain, stack)
    draft_backend = draft_chain.backend
    draft_backend.req_to_token = target_backend.req_to_token

    launches: list = []
    draft_kv = torch.zeros((KV_ROWS,), dtype=torch.int64)
    target_kv = torch.zeros((KV_ROWS,), dtype=torch.int64)
    resets = [0]
    hicache = LVT._Counter()

    # Draft executable: takes (meta, rpi, seed_tokens, seed_pos, seed_loc) and
    # produces LogitsProcessorOutput(next_token_logits=verify_tokens,
    # hidden_states=flat_positions, next_draft_tokens=flat_cache_locs).
    def draft_fn(meta, rpi, seed_tokens, seed_pos, seed_loc):
        leaves = [
            leaf
            for leaf in tree_util.tree_leaves((meta, rpi, seed_tokens, seed_pos, seed_loc))
            if isinstance(leaf, torch.Tensor)
        ]
        mix = torch.zeros((), dtype=torch.int64)
        for i, t in enumerate(leaves):
            mix = mix + (i + 1) * t.detach().to(torch.int64).sum()
        verify_tokens = (seed_tokens + mix.remainder(13) + 1) % VOCAB
        flat_positions = seed_pos.clone()
        flat_cache_locs = seed_loc.clone()
        draft_kv.index_copy_(0, flat_cache_locs % KV_ROWS, verify_tokens * 3 + flat_positions)
        return LogitsProcessorOutput(
            next_token_logits=verify_tokens,
            hidden_states=flat_positions,
            next_draft_tokens=flat_cache_locs,
        )

    draft_compiled = _EagerCompiled(
        draft_fn,
        specialization_key=lambda meta, rpi, seed_tokens, seed_pos, seed_loc: (
            "draft",
            int(rpi.shape[0]),
            int(seed_tokens.shape[0]),
        ),
        kv_pool=_DummyKVPool(torch.zeros((2,), dtype=torch.int64)),
        log_list=launches,
        tag="draft",
    )

    # Target verify executable: uses every bound leaf to compute logits & hidden.
    verify_ignored = LVT._ignored_paths(target_policy)

    def target_fn(meta, input_ids, positions, forward_batch, **kwargs):
        leaves = [
            leaf
            for path, leaf in tree_util.tree_flatten_with_path(
                ((meta, input_ids, positions, forward_batch), kwargs)
            )[0]
            if isinstance(leaf, torch.Tensor)
            and not any(tuple(path[: len(p)]) == p for p in verify_ignored)
        ]
        ids = input_ids.to(torch.int64)
        pos = positions.to(torch.int64)
        loc = forward_batch.out_cache_loc.to(torch.int64)
        mix = torch.zeros((), dtype=torch.float64)
        for i, t in enumerate(leaves):
            mix = mix + (i + 1) * t.detach().to(torch.float64).sum()
        rows_n = ids.shape[0]
        hidden = torch.stack(
            [ids.double(), pos.double(), loc.double(), mix.expand(rows_n)]
            + [torch.full((rows_n,), float(i)) for i in range(HIDDEN - 4)],
            dim=1,
        ).to(torch.float32)
        logits = (
            (ids[:, None] * 3 + pos[:, None]).double()
            + torch.arange(VOCAB, dtype=torch.float64)[None, :]
            + mix
        ).remainder(17.0).to(torch.float32)
        target_kv.index_copy_(0, loc % KV_ROWS, ids * 5 + pos)
        return LogitsProcessorOutput(next_token_logits=logits, hidden_states=hidden)

    target_compiled = _EagerCompiled(
        target_fn,
        specialization_key=target_policy._direct_compile_specialization_key,
        ignored=verify_ignored,
        kv_pool=_DummyKVPool(torch.zeros((2,), dtype=torch.int64)),
        log_list=launches,
        tag="verify",
    )

    rank_tensor = torch.tensor([3], dtype=torch.int32)

    def target_call(input_ids, positions, forward_batch, **kwargs):
        return target_compiled(
            traced_attention_metadata(target_backend),
            input_ids,
            positions,
            forward_batch,
            attention_rank_tensors=(rank_tensor,),
            **kwargs,
        )

    from sglang_tpu.compilation.compiled_forward_shim import CompiledForwardShim

    shim = CompiledForwardShim(target_call, policy=target_policy)
    target_chain.model.forward = shim
    target_policy.compiled_forward_shim = shim
    target_policy.direct_program = target_compiled
    target_policy._engram_hasher = None
    target_runner.token_to_kv_pool = SimpleNamespace(layer_transfer_counter=hicache)
    target_runner._reset_new_request_rows = lambda: resets.__setitem__(0, resets[0] + 1)
    target_runner.forward_observer = None

    from sglang.srt.managers.tp_worker import TpModelWorker

    target_worker = object.__new__(TpModelWorker)
    target_worker.__dict__.update(
        _model_runner=target_runner,
        dllm_algorithm=None,
        pp_group=SimpleNamespace(is_last_rank=True),
    )

    worker = object.__new__(LVT._Worker)
    worker.__dict__.update(
        _target_worker=target_worker,
        num_verify_rows=W,
        _step_host_rows=None,
        _rows_in_trace_step=True,
        _b_bucketer=lambda: SimpleNamespace(buckets=list(VH.BS_BUCKETS)),
    )
    LVT.vm.STATS.update(hit=0, miss=0, bypass=0, kept=0, last_miss="")
    worker._verify_fb_memo = LVT.vm.new_memo(log_interval=1000)
    if lean_verify_mode:
        worker._lean_verify = lv.LeanVerify(
            program=target_compiled,
            memo=worker._verify_fb_memo,
            runner=target_runner,
            buckets=frozenset(VH.BS_BUCKETS),
            width=W,
            check=lean_verify_mode == "check",
        )

    dm.STATS.update(hit=0, miss=0, bypass=0, kept=0, logged_hit=False, last_miss="")
    draft_memo = dm.DraftFbMemo()
    draft_spec_info = SimpleNamespace(
        draft_token_num=W,
        padding_state=None,
        record_padding=lambda **kw: setattr(draft_spec_info, "padding_state", kw),
    )
    draft_inputs_placeholder = SimpleNamespace(name="draft_placeholder")
    draft_policy = SimpleNamespace(_launch_prep_cut=False)

    # Set env modes & register programs when enabled.
    stack.enter_context(tpu_envs.SGLANG_TPU_DSV41_LEAN_DRAFT.override(lean_draft_mode))
    if lean_draft_mode:
        ld.register_program(draft_compiled)
        
    if lean_draft_mode:
        ld.log_standalone_lean_decision(True, "draft_fb_memo")

    return SimpleNamespace(
        target_chain=target_chain,
        draft_chain=draft_chain,
        worker=worker,
        draft_compiled=draft_compiled,
        target_compiled=target_compiled,
        draft_memo=draft_memo,
        draft_spec_info=draft_spec_info,
        draft_inputs_placeholder=draft_inputs_placeholder,
        draft_policy=draft_policy,
        launches=launches,
        draft_kv=draft_kv,
        target_kv=target_kv,
        resets=resets,
        hicache=hicache,
                lean_draft_mode=lean_draft_mode,
        draft_full_runs=[0],
    )


def _run_draft_chain(world, rpi, rpi_cpu, seq_cpu, seed_tokens, seed_pos, seed_loc):
    """Real DraftFbMemo + attention_backend _RowPlan metadata + draft_compiled
    full chain for one carried draft step."""
    world.draft_full_runs[0] += 1
    backend = world.draft_chain.backend
    fb_key = (
        int(rpi.shape[0]),
        int(seq_cpu.shape[0]),
        W,
        0,
        SpeculativeAlgorithm.DSPARK,
        CaptureHiddenMode.NULL,
        False,
    )
    per_step = {
        "seq_lens_cpu": seq_cpu,
        "seq_lens_sum": int(seq_cpu.sum()),
        "extend_prefix_lens_cpu": None,
        "req_pool_indices": rpi,
        "req_pool_indices_cpu": rpi_cpu,
        "num_token_non_padded": torch.tensor(int(seq_cpu.shape[0]) * W, dtype=torch.int64),
    }
    carry = (None, None, "", (seed_tokens, seed_pos, seed_loc))
    fb = world.draft_memo.reuse(
        backend=backend,
        key=fb_key,
        inputs=world.draft_inputs_placeholder,
        spec_info=world.draft_spec_info,
        per_step=per_step,
        step_start_carry=carry,
    )
    row_key = ("draft_rk", int(rpi.shape[0]), tuple(rpi_cpu.tolist()))
    slots = tuple(rpi_cpu.tolist())
    if fb is None:
        # Miss: record a fresh ForwardBatch & _RowPlan on the current slot tables.
        tables = backend._slot_tables
        buf = torch.zeros((4,), dtype=torch.int64)
        plans = backend.__dict__.setdefault("_row_plan_memo", collections.OrderedDict())
        plan = plans.get(row_key)
        if plan is not None and plan.tables is not tables:
            # Keep the same layout buffer across page crossings (matching _ROW_LAYOUTS cache).
            buf = plan.buffers[0]
        plan = ab._RowPlan(
            tables=tables,
            table_versions=ab._slot_table_versions(tables),
            layout=None,
            buffers=(buf,),
            buffer_versions=(buf._version,),
            layout_str="draft_L",
            rows_key=("draft_k", int(rpi.shape[0])),
            ratios=tuple(tables.index_pages),
            ring_gate_tokens=None,
            swa=backend.token_to_kv_pool.swa_valid_from,
            swa_version=0
            if backend.token_to_kv_pool.swa_valid_from is None
            else backend.token_to_kv_pool.swa_valid_from._version,
            swa_values=ab._swa_slot_values(
                backend.token_to_kv_pool.swa_valid_from, slots
            ),
        )
        plans[row_key] = plan
        ab._ROW_PLAN_MEMO_STATS["miss"] += 1
        rec_key = (*fb_key, slots)
        padding = dict(
            logical_batch_size=int(seq_cpu.shape[0]),
            physical_batch_size=int(rpi.shape[0]),
            logical_num_tokens=int(seq_cpu.shape[0]) * W,
            physical_num_tokens=int(rpi.shape[0]) * W,
        )
        world.draft_spec_info.record_padding(**padding)
        rec = dm._Recording(
            memo=world.draft_memo,
            key=rec_key,
            inputs=world.draft_inputs_placeholder,
            spec_info=world.draft_spec_info,
            tables=tables,
            batch={},
            loaded={},
            padding=padding,
        )
        dm.planned(rec, plans=plans, key=row_key, slots=slots, slot_tables=tables)
    else:
        entry = fb.__dict__[dm.MARK]
        plans = backend._row_plan_memo
        plan = plans[entry.row_key]
        why, plan = ab._row_plan_stale(
            plan,
            ab._LeanRowFields(seq_cpu, None),
            backend._slot_tables,
            backend.token_to_kv_pool.swa_valid_from,
            entry.row_slots,
        )
        assert why is None, f"unexpected stale draft plan: {why}"
        plans[entry.row_key] = plan
        ab._ROW_PLAN_MEMO_STATS["hit"] += 1
        world.draft_spec_info.record_padding(**entry.padding)
        world.draft_memo.refresh_prep(world.draft_policy, fb)

    # Keep constant per-row-key layout buffers (matching real _RowPlan / _ROW_LAYOUTS).
    cached_meta_bufs = backend.__dict__.setdefault("_test_draft_meta_bufs", {})
    meta_bufs = cached_meta_bufs.get(row_key)
    if meta_bufs is None:
        n_tok = int(seed_pos.shape[0])
        meta_bufs = cached_meta_bufs[row_key] = SimpleNamespace(
            query_start_loc=torch.zeros((2,), dtype=torch.int64),
            token_rows=torch.zeros((n_tok,), dtype=torch.int64),
            token_req_pool=torch.zeros((n_tok,), dtype=torch.int64),
            valid=torch.ones((n_tok,), dtype=torch.bool),
            compress_valid=torch.ones((n_tok,), dtype=torch.bool),
            low_out_loc={r: torch.zeros((1,), dtype=torch.int64) for r in (1, 2)},
            low_lengths={r: torch.zeros((1,), dtype=torch.int64) for r in (1, 2)},
        )

    # Draft metadata binds the current SlotTables (respecting LIFT_PACKED_VIEWS!).
    tables = backend._slot_tables
    meta = ab.DSV41TPUForwardMetadata(
        positions=seed_pos,
        query_start_loc=meta_bufs.query_start_loc,
        token_rows=meta_bufs.token_rows,
        token_req_pool=meta_bufs.token_req_pool,
        valid=meta_bufs.valid,
        compress_valid=meta_bufs.compress_valid,
        out_cache_loc=seed_loc,
        full_pages=tables.full_pages_device,
        swa_pages=tables.swa_pages,
        swa_minimum=None,
        low_ratio={
            r: ab.LowRatioMetadata(
                out_loc=meta_bufs.low_out_loc[r],
                lengths=meta_bufs.low_lengths[r],
                index_pages=tables.index_pages[r],
            )
            for r in sorted(tables.index_pages)
        },
        swa_window_plan=None,
    )
    backend.dp_rows_uniform = True
    backend._slot_tables = None
    return world.draft_compiled(meta, rpi, seed_tokens, seed_pos, seed_loc)


def _run_coupled_script(
    *,
        lean_verify_mode: str = "",
    lean_draft_mode: str = "",
    poison_placeholders: bool = False,
    start_len: int = 238,
    n_cycles: int = 50,
    extra=(),
):
    """Run ``n_cycles`` coupled draft+verify steps growing across multiple page
    boundaries, returning (world, per_step_records)."""
    records = []
    with VH._layout2_env() as stack, LVT._serving_hooks():
        for item in extra:
            stack.enter_context(item)
        world = _build_coupled_world(
            stack,
                        lean_verify_mode=lean_verify_mode,
            lean_draft_mode=lean_draft_mode,
            poison_placeholders=poison_placeholders,
        )
        carried = {}
        starts = {1: start_len}
        length = start_len
        for _ in range(n_cycles):
            live = [(1, length)]
            VH._allocate(world.target_chain, live)
            batch, state, seed_tokens, seed_rows, verify_input, _ = LVT._step_inputs(
                SimpleNamespace(chain=world.target_chain), live, starts, carried
            )
            kv_bound = max(n for _, n in live) + VH.KV_LEN_BOUND_PAD
            for backend in (world.draft_chain.backend, world.target_chain.backend):
                slot_metadata.prepare(
                    backend,
                    verify_input.req_pool_indices_cpu,
                    reuse=True,
                    kv_len_bound=kv_bound,
                )
            win_cm = contextlib.nullcontext()
            with win_cm:
                use_lean_draft = ld.standalone_lean_on()
                lean_step = None
                if use_lean_draft:
                    fb_key = (
                        int(state.req_pool_indices.shape[0]),
                        int(verify_input.seq_lens_cpu.shape[0]),
                        W,
                        0,
                        SpeculativeAlgorithm.DSPARK,
                        CaptureHiddenMode.NULL,
                        False,
                        tuple(verify_input.req_pool_indices_cpu.tolist()),
                    )
                    sources = [
                        state.req_pool_indices,
                        seed_tokens,
                        seed_rows.flat_positions,
                        seed_rows.flat_cache_locs,
                    ]
                    lean_step = ld.lean_draft(
                        key=(fb_key, "plain"),
                        sources=sources,
                        backend=world.draft_chain.backend,
                        fb_memo=world.draft_memo,
                        fb_key=fb_key,
                        inputs=world.draft_inputs_placeholder,
                        spec_info=world.draft_spec_info,
                        kv_lens_cpu=lambda: verify_input.padded_kv_lens_after_rows(W)[0],
                        policy=world.draft_policy,
                        label="bs1",
                    )
                if lean_step is not None and lean_step.out is not None:
                    draft_out = lean_step.out
                else:
                    with (
                        lean_step.capture_scope()
                        if lean_step is not None
                        else contextlib.nullcontext()
                    ):
                        draft_out = _run_draft_chain(
                            world,
                            state.req_pool_indices,
                            verify_input.req_pool_indices_cpu,
                            verify_input.padded_kv_lens_after_rows(W)[0],
                            seed_tokens,
                            seed_rows.flat_positions,
                            seed_rows.flat_cache_locs,
                        )
                    if lean_step is not None:
                        lean_step.record(draft_out)

                rows = VerifyRows(
                    positions=draft_out.hidden_states.reshape(1, W),
                    cache_locs=draft_out.next_draft_tokens.reshape(1, W),
                    flat_positions=draft_out.hidden_states,
                    flat_cache_locs=draft_out.next_draft_tokens,
                )
                spec_info = DFlashVerifyInput(
                    draft_token=draft_out.next_token_logits,
                    positions=rows.flat_positions,
                    draft_token_num=W,
                    custom_mask=None,
                    capture_hidden_mode=CaptureHiddenMode.FULL,
                    live_seq_lens_cpu=verify_input.seq_lens_cpu,
                )
                verify_out = world.worker._forward_target_verify(
                    batch=batch,
                    bucket_state=state,
                    verify_tokens=draft_out.next_token_logits,
                    rows=rows,
                    verify_input=verify_input,
                    spec_info=spec_info,
                    logits_output_mode=LogitsOutputMode.FULL_VOCAB,
                )
            # After window exits, draft_out placeholders have been landed!
            records.append(
                (
                    _digest(draft_out.next_token_logits),
                    _digest(draft_out.hidden_states),
                    _digest(draft_out.next_draft_tokens),
                    _digest(verify_out.next_token_logits),
                    _digest(verify_out.hidden_states),
                    world.target_chain.runner.forward_pass_id,
                    world.resets[0],
                    world.hicache.waits,
                )
            )
            length += 3
        world.ol_counts = ld.counts()
        world.lv_counts = (
            dict(world.worker._lean_verify.counts)
            if world.worker._lean_verify is not None
            else {}
        )
        world.router_after = call_router.ROUTER[0]
        
        world.final_draft_kv = world.draft_kv.clone()
        world.final_target_kv = world.target_kv.clone()
    return world, records


# --- Tests ---------------------------------------------------------------------------


def test_standalone_lean_draft_mode_and_check_standalone(caplog):
    """SGLANG_TPU_DSV41_LEAN_DRAFT=1|check skips the draft host chain and
    launches the draft executable directly via bound leaves standalone
    (e.g. when bs=1 COMMIT_IN_VERIFY owns verify+commit), survives page
    crossings, and matches flag-off bitwise."""
    off_world, off = _run_coupled_script(n_cycles=50)

    # Standalone LEAN_DRAFT=1 with LEAN_VERIFY="".
    ld_world, ld_recs = _run_coupled_script(lean_draft_mode="1", n_cycles=50)
    assert ld_recs == off
    assert torch.equal(ld_world.final_draft_kv, off_world.final_draft_kv)
    assert torch.equal(ld_world.final_target_kv, off_world.final_target_kv)
    
    assert ld_world.ol_counts["lean_standalone"] == 48, ld_world.ol_counts
    assert ld_world.ol_counts["lean"] == 48, ld_world.ol_counts
    assert ld_world.draft_full_runs[0] == 2, ld_world.draft_full_runs
    assert ld_world.router_after is None
    

    # Standalone LEAN_DRAFT=check passes across page crossings.
    caplog.set_level("INFO", logger=ld.logger.name)
    chk_world, chk = _run_coupled_script(lean_draft_mode="check", n_cycles=30)
    assert chk == off[:30]
    assert chk_world.ol_counts["lean_checks"] == ld.CHECK_LAUNCHES, chk_world.ol_counts
    assert chk_world.ol_counts["lean_standalone"] == 30 - 2 - ld.CHECK_LAUNCHES, (
        chk_world.ol_counts
    )
    assert chk_world.router_after is None



def test_flag_off_invariance_and_lean_draft_decision():
    """Default flag is off (0 behavior change, no router); invalid values
    raise; standalone LEAN_DRAFT=1 stays enabled even when COMMIT_IN_VERIFY
    claims all buckets."""
    ld.reset()
    assert ld.standalone_lean_mode() == ""
    assert call_router.ROUTER[0] is None

    with tpu_envs.SGLANG_TPU_DSV41_LEAN_DRAFT.override("bogus"):
        with pytest.raises(ValueError, match="SGLANG_TPU_DSV41_LEAN_DRAFT"):
            ld.standalone_lean_mode()

    w = object.__new__(bsw.TpuBlockSpecWorker)
    w.__dict__.update(
        _step_start_in_draft=True,
        _sampled_drafts=False,
        _tp_sync=SimpleNamespace(enabled=lambda site: False),
        _dp_attention=False,
        _target_has_linear_attn=False,
        _emits_verify_tokens=lambda: True,
        _draft_fb_memo=object(),
        _commit_in_verify=True,
        _commit_in_verify_buckets=frozenset({1, 2, 4}),
        _bucket_sizes=lambda: (1, 2, 4),
    )
    assert w._lean_draft_decision() is False

    draft_prog = _EagerCompiled(lambda: None, specialization_key=lambda: 0)
    ld.register_program(draft_prog)
    try:
        with tpu_envs.SGLANG_TPU_DSV41_LEAN_DRAFT.override("1"):
            assert w._lean_draft_decision() is True
            assert ld.standalone_lean_on() is True
    finally:
        ld.reset()


def _run_lean_draft_with_civ_script(
    *,
    lean_draft_mode: str = "",
    civ_mode: str = "",
    lean_verify_mode: str = "",
    civ_buckets: str = "1,2,4",
    start_len: int = 238,
    n_cycles: int = 60,
):
    """Coupled draft + verify + commit-writer script combining standalone
    SGLANG_TPU_DSV41_LEAN_DRAFT with W1 bs=1 COMMIT_IN_VERIFY + LEAN_VERIFY
    across multiple page boundaries."""
    import functools

    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang_tpu.compilation.compiled_forward_shim import CompiledForwardShim
    from sglang_tpu.experimental.speculative.spec_types import PendingAccept
    from sglang_tpu.models.deepseek_v41 import commit_in_verify as civ

    ld.reset()
    civ.reset()
    records = []
    with VH._layout2_env() as stack, LVT._serving_hooks():
        stack.callback(ld.reset)
        stack.callback(civ.reset)
        stack.enter_context(
            tpu_envs.SGLANG_TPU_DSV41_LEAN_DRAFT.override(lean_draft_mode)
        )
        stack.enter_context(
            tpu_envs.SGLANG_TPU_DSV41_COMMIT_IN_VERIFY.override(civ_mode)
        )
        stack.enter_context(
            tpu_envs.SGLANG_TPU_DSV41_COMMIT_IN_VERIFY_BUCKETS.override(civ_buckets)
        )
        stack.enter_context(
            tpu_envs.SGLANG_TPU_DSV41_COMMIT_IN_VERIFY_SKIP_UNSELECTED.override(True)
        )

        target_chain = VH._chain(stack)
        VH._serving_path(target_chain, stack)
        target_runner = target_chain.runner
        target_policy = target_chain.policy
        target_backend = target_chain.backend

        draft_chain = VH._chain(stack)
        VH._serving_path(draft_chain, stack)
        draft_backend = draft_chain.backend
        draft_backend.req_to_token = target_backend.req_to_token

        world = SimpleNamespace(
            target_chain=target_chain,
            draft_chain=draft_chain,
            chain=target_chain,
            launches=[],
            draft_kv=torch.zeros((KV_ROWS,), dtype=torch.int64),
            target_kv=torch.zeros((KV_ROWS,), dtype=torch.int64),
            resets=0,
            checking=False,
            warming=False,
            draft_full_runs=[0],
        )

        def draft_fn(meta, rpi, seed_tokens, seed_pos, seed_loc):
            leaves = [
                leaf
                for leaf in tree_util.tree_leaves(
                    (meta, rpi, seed_tokens, seed_pos, seed_loc)
                )
                if isinstance(leaf, torch.Tensor)
            ]
            mix = torch.zeros((), dtype=torch.int64)
            for i, t in enumerate(leaves):
                mix = mix + (i + 1) * t.detach().to(torch.int64).sum()
            verify_tokens = (seed_tokens + mix.remainder(13) + 1) % VOCAB
            flat_positions = seed_pos.clone()
            flat_cache_locs = seed_loc.clone()
            return LogitsProcessorOutput(
                next_token_logits=verify_tokens,
                hidden_states=flat_positions,
                next_draft_tokens=flat_cache_locs,
            )

        draft_compiled = _EagerCompiled(
            draft_fn,
            specialization_key=lambda meta, rpi, seed_tokens, seed_pos, seed_loc: (
                "draft",
                int(rpi.shape[0]),
                int(seed_tokens.shape[0]),
            ),
            kv_pool=_DummyKVPool(torch.zeros((2,), dtype=torch.int64)),
            log_list=world.launches,
            tag="draft",
        )

        ignored_target = LVT._ignored_paths(target_policy)
        ignored_fused = tuple(
            (
                tree_util.SequenceKey(0),
                tree_util.SequenceKey(p[1].idx + 1),
                *p[2:],
            )
            for p in ignored_target
        )

        def fake_civ_compile(fn, *, specialization_key, **_):
            return LVT._FusableCompiled(
                world,
                fn,
                name="commit_in_verify",
                key_fn=specialization_key,
                ignored=ignored_fused,
            )

        stack.enter_context(
            patch.object(civ, "_DIRECT_COMPILE", [fake_civ_compile])
        )
        orig_check_launch = civ._check_launch

        def unlogged_check(*args):
            world.checking = True
            try:
                return orig_check_launch(*args)
            finally:
                world.checking = False

        stack.enter_context(patch.object(civ, "_check_launch", unlogged_check))

        target_prog = LVT._FusableCompiled(
            world,
            functools.partial(LVT._civ_verify_body, world),
            name="target_verify",
            key_fn=target_policy._direct_compile_specialization_key,
            ignored=ignored_target,
        )
        writer_prog = LVT._FusableCompiled(
            world,
            functools.partial(LVT._civ_writer_body, world),
            name="draft_kv_writer",
            key_fn=LVT._civ_writer_key,
        )
        rank_tensor = torch.tensor([3], dtype=torch.int32)

        def target_call(input_ids, positions, forward_batch, **kwargs):
            return target_prog(
                traced_attention_metadata(target_backend),
                input_ids,
                positions,
                forward_batch,
                attention_rank_tensors=(rank_tensor,),
                **kwargs,
            )

        shim = CompiledForwardShim(target_call, policy=target_policy)
        target_chain.model.forward = shim
        target_policy.compiled_forward_shim = shim
        target_policy.direct_program = target_prog
        target_policy._engram_hasher = None
        hicache = LVT._Counter()
        target_runner.token_to_kv_pool = SimpleNamespace(
            layer_transfer_counter=hicache
        )
        target_runner._reset_new_request_rows = lambda: setattr(
            world, "resets", world.resets + 1
        )
        target_runner.forward_observer = None

        target_worker = object.__new__(TpModelWorker)
        target_worker.__dict__.update(
            _model_runner=target_runner,
            dllm_algorithm=None,
            pp_group=SimpleNamespace(is_last_rank=True),
        )
        worker = object.__new__(LVT._Worker)
        worker.__dict__.update(
            _target_worker=target_worker,
            num_verify_rows=W,
            _step_host_rows=None,
            _rows_in_trace_step=True,
            _b_bucketer=lambda: SimpleNamespace(buckets=list(VH.BS_BUCKETS)),
        )
        LVT.vm.STATS.update(hit=0, miss=0, bypass=0, kept=0, last_miss="")
        worker._verify_fb_memo = LVT.vm.new_memo(log_interval=1000)

        dm.STATS.update(
            hit=0, miss=0, bypass=0, kept=0, logged_hit=False, last_miss=""
        )
        world.draft_compiled = draft_compiled
        world.draft_memo = dm.DraftFbMemo()
        world.draft_spec_info = SimpleNamespace(
            draft_token_num=W,
            padding_state=None,
            record_padding=lambda **kw: setattr(
                world.draft_spec_info, "padding_state", kw
            ),
        )
        world.draft_inputs_placeholder = SimpleNamespace(name="draft_placeholder")
        world.draft_policy = SimpleNamespace(_launch_prep_cut=False)

        if lean_draft_mode:
            ld.register_program(draft_compiled)
            ld.log_standalone_lean_decision(True, "draft_fb_memo")

        all_drafts_bs1 = torch.full((1,), W - 1, dtype=torch.int64)

        def make_ring_and_accept(cycle, target_tensor, seq_lens):
            base_loc = (cycle * 13 + 7) % (KV_ROWS - W - 1) + 1
            flat_locs = torch.arange(base_loc, base_loc + W, dtype=torch.int64)
            flat_pos = torch.arange(W, dtype=torch.int64) + cycle
            ring = VerifyRows(
                positions=flat_pos.reshape(1, W).clone(),
                cache_locs=flat_locs.reshape(1, W).clone(),
                flat_positions=flat_pos,
                flat_cache_locs=flat_locs,
            )
            draft_tokens = (
                torch.arange(W - 1, dtype=torch.int64).reshape(1, W - 1) + cycle
            ) % VOCAB
            live_mask = torch.tensor([1], dtype=torch.int64)
            accept = PendingAccept(
                variant="greedy_logits",
                inputs=(
                    target_tensor,
                    draft_tokens,
                    all_drafts_bs1,
                    seq_lens,
                    live_mask,
                ),
            )
            return ring, accept

        if civ_mode:
            civ.register_program(target_prog, role="target")
            civ.register_program(writer_prog, role="writer")
            civ.install_router()
            civ.log_decision(True, "cpu_test")
            saved_rtt = target_backend.req_to_token.clone()
            saved_alloc = dict(target_chain.allocated)
            world.warming = True
            try:
                warm_live = [(1, 250)]
                VH._allocate(target_chain, warm_live)
                field = civ.target_field("greedy_logits")

                def run_warm_verify():
                    b, st, tok, rws, vi, si = LVT._step_inputs(
                        world, warm_live, {1: 250}, {}
                    )
                    slot_metadata.prepare(
                        target_backend,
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
                        logits_output_mode=LogitsOutputMode.FULL_VOCAB,
                    )

                with civ.recorder("bs1/greedy_logits", field) as rec:
                    run_warm_verify()
                    ring, acc = make_ring_and_accept(
                        0,
                        getattr(rec.probe.out, field),
                        torch.full((1,), 250, dtype=torch.int64),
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
                    rec.register("greedy_logits", 1)
            finally:
                world.warming = False
                target_backend.req_to_token.copy_(saved_rtt)
                target_chain.allocated.clear()
                target_chain.allocated.update(saved_alloc)
                target_backend.__dict__.pop("_slot_table_cache", None)
                LVT.vm.STATS.update(hit=0, miss=0, bypass=0, kept=0, last_miss="")
                worker._verify_fb_memo = LVT.vm.new_memo(log_interval=1000)
                target_backend.__dict__.pop("_row_plan_memo", None)
                world.target_kv.zero_()
                world.draft_kv.zero_()
                target_runner.forward_pass_id = 0
                world.resets = 0
                hicache.waits = 0

        if lean_verify_mode:
            worker._lean_verify = lv.LeanVerify(
                program=target_prog,
                memo=worker._verify_fb_memo,
                runner=target_runner,
                buckets=frozenset({1, 2}),
                width=W,
                check=lean_verify_mode == "check",
            )
        world.worker = worker

        starts = {1: start_len}
        carried = {}
        length = start_len
        for cycle in range(n_cycles):
            live = [(1, length)]
            VH._allocate(target_chain, live)
            batch, state, seed_tokens, seed_rows, verify_input, _ = (
                LVT._step_inputs(world, live, starts, carried)
            )
            kv_bound = length + VH.KV_LEN_BOUND_PAD
            for backend in (draft_backend, target_backend):
                slot_metadata.prepare(
                    backend,
                    verify_input.req_pool_indices_cpu,
                    reuse=True,
                    kv_len_bound=kv_bound,
                )

            lean_step = None
            if ld.standalone_lean_on():
                fb_key = (
                    int(state.req_pool_indices.shape[0]),
                    int(verify_input.seq_lens_cpu.shape[0]),
                    W,
                    0,
                    SpeculativeAlgorithm.DSPARK,
                    CaptureHiddenMode.NULL,
                    False,
                    tuple(verify_input.req_pool_indices_cpu.tolist()),
                )
                sources = [
                    state.req_pool_indices,
                    seed_tokens,
                    seed_rows.flat_positions,
                    seed_rows.flat_cache_locs,
                ]
                lean_step = ld.lean_draft(
                    key=(fb_key, "plain"),
                    sources=sources,
                    backend=draft_backend,
                    fb_memo=world.draft_memo,
                    fb_key=fb_key,
                    inputs=world.draft_inputs_placeholder,
                    spec_info=world.draft_spec_info,
                    kv_lens_cpu=lambda: verify_input.padded_kv_lens_after_rows(W)[0],
                    policy=world.draft_policy,
                    label="bs1",
                )
            if lean_step is not None and lean_step.out is not None:
                draft_out = lean_step.out
            else:
                with (
                    lean_step.capture_scope()
                    if lean_step is not None
                    else contextlib.nullcontext()
                ):
                    draft_out = _run_draft_chain(
                        world,
                        state.req_pool_indices,
                        verify_input.req_pool_indices_cpu,
                        verify_input.padded_kv_lens_after_rows(W)[0],
                        seed_tokens,
                        seed_rows.flat_positions,
                        seed_rows.flat_cache_locs,
                    )
                if lean_step is not None:
                    lean_step.record(draft_out)

            rows = VerifyRows(
                positions=draft_out.hidden_states.reshape(1, W),
                cache_locs=draft_out.next_draft_tokens.reshape(1, W),
                flat_positions=draft_out.hidden_states,
                flat_cache_locs=draft_out.next_draft_tokens,
            )
            spec_info = DFlashVerifyInput(
                draft_token=draft_out.next_token_logits,
                positions=rows.flat_positions,
                draft_token_num=W,
                custom_mask=None,
                capture_hidden_mode=CaptureHiddenMode.FULL,
                live_seq_lens_cpu=verify_input.seq_lens_cpu,
            )
            if civ_mode:
                stand_ins = civ.stand_ins("greedy_logits", 1)
                win_cm = civ.window(
                    "bs1",
                    stand_ins=stand_ins,
                    why=None if stand_ins is not None else "form_unwarmed",
                    selected=True,
                )
            else:
                stand_ins = None
                win_cm = contextlib.nullcontext(None)

            with win_cm as win:
                ring, plan_accept = make_ring_and_accept(
                    cycle,
                    None if stand_ins is None else stand_ins[1],
                    state.seq_lens,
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
                    verify_tokens=draft_out.next_token_logits,
                    rows=rows,
                    verify_input=verify_input,
                    spec_info=spec_info,
                    logits_output_mode=LogitsOutputMode.FULL_VOCAB,
                )
                commit_accept = PendingAccept(
                    variant="greedy_logits",
                    inputs=(verify_out.next_token_logits, *plan_accept.inputs[1:]),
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

            records.append(
                (
                    _digest(draft_out.next_token_logits),
                    _digest(draft_out.hidden_states),
                    _digest(draft_out.next_draft_tokens),
                    _digest(verify_out.next_token_logits),
                    _digest(verify_out.hidden_states),
                    tuple(_digest(t) for t in writer_out),
                    target_runner.forward_pass_id,
                    world.resets,
                    hicache.waits,
                )
            )
            length += 3

        world.ol_counts = ld.counts()
        world.civ_counts = civ.counts()
        world.lv_counts = (
            dict(worker._lean_verify.counts)
            if worker._lean_verify is not None
            else {}
        )
        world.router_after = call_router.ROUTER[0]
        
        world.final_draft_kv = world.draft_kv.clone()
        world.final_target_kv = world.target_kv.clone()
    return world, records


def test_lean_draft_with_w1_bs1_commit_in_verify_and_lean_verify_check_across_page_crossings(
    caplog,
):
    """Integration check: standalone LEAN_DRAFT=1|check + W1 bs=1
    COMMIT_IN_VERIFY (BUCKETS='1,2,4') + LEAN_VERIFY=check|1 compose cleanly
    across multiple page-crossing steps and match flag-off 100% bitwise."""
    off_world, off = _run_lean_draft_with_civ_script(n_cycles=60)

    # Check mode: LEAN_DRAFT=check + W1 bs=1 COMMIT_IN_VERIFY + LEAN_VERIFY=check.
    caplog.set_level("INFO", logger=ld.logger.name)
    caplog.set_level("INFO", logger=lv.logger.name)
    chk_world, chk = _run_lean_draft_with_civ_script(
        lean_draft_mode="check",
        civ_mode="1",
        lean_verify_mode="check",
        civ_buckets="1,2,4",
        n_cycles=60,
    )
    assert chk == off
    assert torch.equal(chk_world.final_draft_kv, off_world.final_draft_kv)
    assert torch.equal(chk_world.final_target_kv, off_world.final_target_kv)
    assert int(chk_world.final_draft_kv.abs().sum()) > 0
    assert chk_world.civ_counts["fused"] == 60, chk_world.civ_counts
    
    assert chk_world.ol_counts["lean_checks"] == ld.CHECK_LAUNCHES, chk_world.ol_counts
    assert chk_world.ol_counts["lean_standalone"] == 60 - 2 - ld.CHECK_LAUNCHES, (
        chk_world.ol_counts
    )
    assert chk_world.lv_counts["checks"] == lv.CHECK_LAUNCHES, chk_world.lv_counts
    assert chk_world.lv_counts["lean"] >= 45, chk_world.lv_counts
    assert chk_world.lv_counts.get("refresh", 0) >= 1, chk_world.lv_counts
    assert not any(k.startswith("replaced:") for k in chk_world.lv_counts), (
        chk_world.lv_counts
    )
    assert chk_world.router_after is None
    

    # Serving mode: LEAN_DRAFT=1 + W1 bs=1 COMMIT_IN_VERIFY + LEAN_VERIFY=1.
    srv_world, srv = _run_lean_draft_with_civ_script(
        lean_draft_mode="1",
        civ_mode="1",
        lean_verify_mode="1",
        civ_buckets="1,2,4",
        n_cycles=60,
    )
    assert srv == off
    assert torch.equal(srv_world.final_draft_kv, off_world.final_draft_kv)
    assert torch.equal(srv_world.final_target_kv, off_world.final_target_kv)
    assert srv_world.civ_counts["fused"] == 60, srv_world.civ_counts
    assert srv_world.ol_counts["lean_standalone"] == 58, srv_world.ol_counts
    assert srv_world.lv_counts["lean"] >= 54, srv_world.lv_counts
    assert srv_world.lv_counts.get("refresh", 0) >= 1, srv_world.lv_counts
    assert not any(k.startswith("replaced:") for k in srv_world.lv_counts), (
        srv_world.lv_counts
    )
    assert srv_world.router_after is None
    


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
