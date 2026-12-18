# SPDX-License-Identifier: Apache-2.0
"""Host-side shortcuts of the low-concurrency stack that run at every point give the
same results as the code they replaced (CPU). Each oracle below is the earlier
implementation, copied into this file:

- kv_handback: the installed-tensor holder check (reached through installed pool
  tensors, with outside references, outside views and view updates) and the
  lean loop's counters, on both handback loops;
- packed_result.residual_fields: the early empty return vs the plain scan;
- extend_host_rows with SGLANG_TPU_DSV41_EXTEND_HOST_FAST off: low_ratio_rows and
  extend_window_pages (plan and page-move forms) against the earlier formulas:
  values, dtypes, shapes and strides;
- direct_compile: _CompiledArtifact.__call__ (mocked execution) against the earlier
  always-no_grad __call__, with KV swap and copy and a mutated input, grad on/off;
- base_spec_worker._forward_decode: the attention-DP sampled vote seen by step(),
  its restoration after success and after an exception, and the verify mode it
  selects (VERIFY_TOP1_PRODUCTION on: the authorized change; off: the earlier rule).
"""

import itertools
import json
import os
import subprocess
import sys
import textwrap
import time
import weakref
from types import SimpleNamespace
from typing import Optional, Tuple

import numpy as np
import pytest
import torch

from sglang.srt.model_executor.forward_batch_info import LogitsOutputMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.envs import envs as tpu_envs

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_kv_handback as handback_base  # noqa: E402  (sibling module)

from sglang_tpu.compilation import kv_handback as kv  # noqa: E402
from sglang_tpu.models.deepseek_v41 import extend_host_rows as ehr  # noqa: E402

# ---------------------------------------------------------------------------
# kv_handback
# ---------------------------------------------------------------------------


def _unheld_installed_earlier(tensor, update):
    """The earlier ``_unheld_installed`` (same call shape)."""
    return (
        sys.getrefcount(tensor) == kv._OWN_REFS
        and update._base is None
        and kv._storage_unshared(tensor)
    )


class _EarlierLean(kv.KVHandback):
    """KVHandback with the earlier lean loop (per-iteration counters)."""

    def _handback_lean(self, state, updates, dropped=None):
        swap = False
        installed = self._installed
        form_ok = self._form_ok
        ref = weakref.ref
        start = time.perf_counter_ns()
        for index, update in enumerate(updates):
            tensor = state[index]
            known = installed.get(index)
            if index in form_ok and known is not None and known() is tensor:
                self.fast_checks += 1
                ok = _unheld_installed_earlier(tensor, update)
            else:
                ok = kv._unheld(tensor, update)
                if ok:
                    form_ok.add(index)
            if ok:
                if dropped is not None:
                    dropped.append(tensor)
                state[index] = update
                installed[index] = ref(update)
                swap = True
                self.swapped += 1
            else:
                installed.pop(index, None)
                tensor.copy_(update)
                self.copied += 1
            del tensor, known
        middle = time.perf_counter_ns()
        self.guard_ns += middle - start
        if swap:
            self.pool.set_state(state)
            self.set_state_ns += time.perf_counter_ns() - middle
            if not self._after_swap_done:
                self._after_swap_done = True
                kv._after_first_swap(self.pool)
        self._keep_dropped(dropped)
        self._finish_call()


def _run(cls, steps, earlier_check=False):
    """Scripted handback steps on a 3-tensor pool. A step is a list of events:
    ("ref", i) an outside reference to pool tensor i, ("view", i) an outside view
    of it, ("upd_view", i) update i arriving as a view of a larger tensor. Returns
    the counters, pool contents and which pool tensors are the step's updates."""
    pool = handback_base._Pool([torch.zeros(4) for _ in range(3)])
    handback = cls(pool)
    held, saved = [], kv._unheld_installed
    if earlier_check:
        kv._unheld_installed = _unheld_installed_earlier
    try:
        swapped_in = []
        for step, events in enumerate(steps):
            updates = [torch.full((4,), float(step * 3 + i)) for i in range(3)]
            for kind, i in events:
                if kind == "ref":
                    held.append(pool.buffers[i])
                elif kind == "view":
                    held.append(pool.buffers[i].view(2, 2))
                elif kind == "alias":
                    # Shares the storage without referencing the tensor (no
                    # _base): only the storage guard sees it.
                    held.append(pool.buffers[i].detach())
                elif kind == "upd_view":
                    big = torch.full((8,), float(step * 3 + i))
                    updates[i] = big[:4]
            ids = [id(u) for u in updates]
            handback(pool.get_state(), updates)
            swapped_in.append([id(b) in ids for b in pool.buffers])
            del updates
    finally:
        kv._unheld_installed = saved
    contents = [b.tolist() for b in pool.buffers]
    counters = (handback.fast_checks, handback.swapped, handback.copied)
    return counters, contents, swapped_in


_STEPS = [
    [[]] * 5,
    [[], [("ref", 1)], [], [("view", 0)], [], [("upd_view", 2)], [], []],
    [[], [], [("view", 0), ("view", 1)], [("upd_view", 0)], [("ref", 2)], []],
    [[], [], [("alias", 1)], [], [("alias", 2)], [], []],
]


@pytest.mark.parametrize("lean", [False, True])
@pytest.mark.parametrize("steps", _STEPS)
def test_handback_matches_the_earlier_holder_check_and_loop(steps, lean):
    with tpu_envs.SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_LEAN.override(lean):
        now = _run(kv.KVHandback, steps)
        earlier = _run(
            _EarlierLean if lean else kv.KVHandback, steps, earlier_check=True
        )
    assert now == earlier


def test_the_installed_check_reaches_its_view_guards():
    """With the real reference shape (an installed pool tensor), the installed
    check runs; an outside view (a _base reference), a view update and a storage
    alias (detach(): the storage guard alone) each make it copy."""
    with tpu_envs.SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_LEAN.override(True):
        (fast, swapped, copied), _, swapped_in = _run(kv.KVHandback, _STEPS[1])
    assert fast > 0 and copied >= 2
    assert swapped_in[3][0] is False  # outside view of tensor 0: copied
    assert swapped_in[5][2] is False  # update 2 is a view: copied
    assert swapped_in[2][0] and swapped_in[2][2]  # installed, unheld: swapped
    assert not swapped_in[1][1]  # an outside reference: copied
    assert swapped_in[6][2]  # back to the installed fast check: swapped
    (fast, _, copied), _, swapped_in = _run(kv.KVHandback, _STEPS[3])
    # A storage alias of an installed tensor (same refcount, shared storage):
    # the installed check's storage guard copies.
    assert not swapped_in[2][1] and not swapped_in[4][2] and swapped_in[3][0]


def _residual_fields_earlier(result, return_logprob, return_hidden_states):
    from sglang_tpu.experimental.speculative import packed_result as pr

    names = ["logprobs"] if return_logprob else []
    for name in pr.RESULT_FIELDS:
        if getattr(result, name, None) is not None:
            names.append(name)
    logits = getattr(result, "logits_output", None)
    if logits is not None:
        for name in pr.LOGITS_FIELDS:
            if name in pr._LOGPROB_FIELDS and not return_logprob:
                continue
            if name == "hidden_states" and not return_hidden_states:
                continue
            if getattr(logits, name, None) is not None:
                names.append(name)
    return names


def test_residual_fields_match_the_plain_scan():
    from sglang_tpu.experimental.speculative import packed_result as pr

    def result(fields, logits_fields, logits=True):
        r = SimpleNamespace(**{n: None for n in pr.RESULT_FIELDS})
        for n in fields:
            setattr(r, n, object())
        if logits:
            lo = SimpleNamespace(**{n: None for n in pr.LOGITS_FIELDS})
            for n in logits_fields:
                setattr(lo, n, object())
            r.logits_output = lo
        else:
            r.logits_output = None
        return r

    cases = [((), (), True), ((), (), False)]
    cases += [((n,), (), True) for n in pr.RESULT_FIELDS]
    cases += [((), (n,), True) for n in pr.LOGITS_FIELDS]
    for (fields, logits_fields, logits), logprob, hidden in itertools.product(
        cases, (False, True), (False, True)
    ):
        r = result(fields, logits_fields, logits)
        assert pr.residual_fields(r, logprob, hidden) == _residual_fields_earlier(
            r, logprob, hidden
        ), (fields, logits_fields, logits, logprob, hidden)


#

# ---------------------------------------------------------------------------
# extend_host_rows (EXTEND_HOST_FAST off) vs the earlier formulas
# ---------------------------------------------------------------------------


def _t_earlier(a: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(a))
    if t.numel() == 0:
        # NumPy gives empty arrays zero strides; torch builds them contiguous.
        return t.new_empty(t.shape)
    return t


def _np_earlier(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()


def _low_ratio_rows_earlier(
    *,
    ratio: int,
    positions: torch.Tensor,
    out_cache_loc: torch.Tensor,
    valid: torch.Tensor,
    compress_valid: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """attention_backend._low_ratio_rows (core _low_ratio_compression_metadata)."""
    # positions + 1 keeps the positions' dtype (torch and NumPy alike), as do
    # the lengths; out_loc is int64 (the core casts the slots first).
    seq = _np_earlier(positions) + 1
    loc = _np_earlier(out_cache_loc).astype(np.int64)
    n = loc.shape[0]
    completes = seq[:n] % ratio == 0
    out_loc = np.where(completes, loc // ratio, np.int64(-1))
    out_loc = np.where(_np_earlier(compress_valid), out_loc, np.int64(-1))
    lengths = np.where(_np_earlier(valid), seq // ratio, np.zeros((), dtype=seq.dtype))
    return _t_earlier(out_loc), _t_earlier(lengths)


def _extend_window_pages_earlier(
    *,
    slots: torch.Tensor,
    first: np.ndarray,
    counts: np.ndarray,
    minimum: torch.Tensor,
    columns: int,
    base_page: int,
    capacity_pages: int,
    requests: Optional[int],
    page_moves: bool,
):
    """request_window.extend_window_pages (WindowPageMoves under page moves)."""
    from sglang_tpu.models.deepseek_v41 import request_window as rw

    s = _np_earlier(slots).astype(np.int64)
    mn = _np_earlier(minimum).astype(np.int64)
    first = np.asarray(first).astype(np.int64)
    counts = np.asarray(counts).astype(np.int64)
    pages = ehr._assign_workspace_pages(
        first, counts, columns, base_page, capacity_pages
    )
    bs = s.shape[0]
    first_of_slot = np.ones(bs, dtype=bool)
    if bs > 1:
        order = np.argsort(s, kind="stable")
        sorted_slots = s[order]
        repeat = np.zeros(bs, dtype=bool)
        repeat[1:] = sorted_slots[1:] == sorted_slots[:-1]
        first_of_slot[order] = ~repeat
    live = (counts > 0) & (s != 0) & first_of_slot
    # The plan trim keeps its own engagement line and int32 partition: call it.
    keep_t = rw.live_plan_rows(torch.from_numpy(live), requests)
    keep = None if keep_t is None else keep_t.numpy().astype(np.int64)
    if page_moves:
        moves = _window_page_moves_earlier(pages, s, first, counts, live, keep)
        return _t_earlier(pages), rw.WindowPageMoves(*(_t_earlier(m) for m in moves))
    lane = np.arange(ehr.WINDOW_TOKENS, dtype=np.int64)[None, :]
    live2 = live[:, None]
    slot = s[:, None]
    history = first[:, None] - ehr.WINDOW_TOKENS + lane
    history_ok = live2 & (history >= 0) & (history >= mn[:, None])
    safe = np.maximum(history, 0)
    page = np.take_along_axis(
        pages, np.minimum(safe // ehr.SWA_PAGE_TOKENS, columns - 1), axis=1
    ).astype(np.int64)
    history_dst = np.where(
        history_ok, page * ehr.SWA_PAGE_TOKENS + safe % ehr.SWA_PAGE_TOKENS, -1
    )
    history_src = np.where(history_ok, ehr._ring_rows(slot, safe), 0)
    kept = (first + counts)[:, None] - ehr.WINDOW_TOKENS + lane
    kept_ok = live2 & (kept >= first[:, None])
    row_start = (np.cumsum(counts) - counts)[:, None]
    commit_token = np.where(kept_ok, row_start + kept - first[:, None], 0)
    commit_dst = np.where(kept_ok, ehr._ring_rows(slot, np.maximum(kept, 0)), -1)
    if keep is not None:
        history_src, history_dst, commit_token, commit_dst = (
            t[keep] for t in (history_src, history_dst, commit_token, commit_dst)
        )
    # The int64 rows are views of their [R, 128] build, as the torch plan's
    # reshape(-1) gives (the same tensor form when uploaded as is).
    plan = rw.WindowPlan(
        history_src=_t_earlier(history_src).reshape(-1),
        history_dst=_t_earlier(history_dst.reshape(-1).astype(np.int32)),
        commit_token=_t_earlier(commit_token).reshape(-1),
        commit_dst=_t_earlier(commit_dst.reshape(-1).astype(np.int32)),
    )
    return _t_earlier(pages), plan


def _window_page_moves_earlier(pages, slots, first, counts, live, keep):
    """request_window.window_page_moves."""
    columns = pages.shape[1]
    lane = np.arange(ehr.PAGE_MOVES, dtype=np.int64)[None, :]
    live2 = live[:, None]

    def ring_page(column):
        return (
            ehr.RESERVED_PAGES
            + slots[:, None] * ehr.RING_PAGES
            + column % ehr.RING_PAGES
        )

    def workspace_page(column):
        return np.take_along_axis(
            pages, np.clip(column, 0, columns - 1), axis=1
        ).astype(np.int64)

    low = np.maximum(first - ehr.WINDOW_TOKENS, 0)
    column = (low // ehr.SWA_PAGE_TOKENS)[:, None] + lane
    history_ok = (
        live2
        & (low < first)[:, None]
        & (column <= ((first - 1) // ehr.SWA_PAGE_TOKENS)[:, None])
    )
    history_src = np.where(history_ok, ring_page(column), -1)
    history_dst = np.where(history_ok, workspace_page(column), -1)
    end = first + counts
    low = np.maximum(first, end - ehr.WINDOW_TOKENS)
    column = (low // ehr.SWA_PAGE_TOKENS)[:, None] + lane
    commit_ok = (
        live2
        & (counts > 0)[:, None]
        & (column <= ((end - 1) // ehr.SWA_PAGE_TOKENS)[:, None])
    )
    commit_src = np.where(commit_ok, workspace_page(column), -1)
    commit_dst = np.where(commit_ok, ring_page(column), -1)
    moves = (history_src, history_dst, commit_src, commit_dst)
    if keep is not None:
        moves = tuple(m[keep] for m in moves)
    return tuple(m.astype(np.int32).reshape(-1) for m in moves)


def _same(a, b):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor)
        assert a.dtype == b.dtype and a.shape == b.shape and a.stride() == b.stride()
        assert torch.equal(a, b)
        return
    if hasattr(a, "_fields"):
        assert type(a) is type(b)
        for x, y in zip(a, b, strict=True):
            _same(x, y)
        return
    assert isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b)
    for x, y in zip(a, b):
        _same(x, y)


def test_conversions_match_the_earlier_ones():
    with tpu_envs.SGLANG_TPU_DSV41_EXTEND_HOST_FAST.override(False):
        for t in (
            torch.arange(6, dtype=torch.int64),
            torch.arange(6, dtype=torch.int32),
        ):
            got, want = ehr._np(t), _np_earlier(t)
            assert np.array_equal(got, want) and got.dtype == want.dtype
        for a in (
            np.arange(12, dtype=np.int64).reshape(3, 4),
            np.arange(12, dtype=np.int64).reshape(3, 4)[:, ::2],
            np.zeros((0, 4), dtype=np.int64),
        ):
            _same(ehr._t(a), _t_earlier(a))


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("ratio", [1, 2, 4])
def test_low_ratio_rows_match_the_earlier_formulas(ratio, dtype):
    kwargs = dict(
        ratio=ratio,
        positions=torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=dtype),
        out_cache_loc=torch.arange(10, 18, dtype=dtype),
        valid=torch.tensor([1, 1, 1, 1, 1, 1, 0, 0], dtype=torch.bool),
        compress_valid=torch.tensor([1, 1, 0, 1, 1, 1, 1, 0], dtype=torch.bool),
    )
    with tpu_envs.SGLANG_TPU_DSV41_EXTEND_HOST_FAST.override(False):
        _same(ehr.low_ratio_rows(**kwargs), _low_ratio_rows_earlier(**kwargs))


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("requests", [None, 2])
@pytest.mark.parametrize("page_moves", [False, True])
def test_extend_window_pages_match_the_earlier_formulas(page_moves, requests, dtype):
    kwargs = dict(
        slots=torch.tensor([3, 5, 3, 0], dtype=dtype),
        minimum=torch.tensor([0, 64, 0, 0], dtype=dtype),
        first=np.array([130, 300, 130, 0]),
        counts=np.array([200, 60, 200, 0]),
        columns=8,
        base_page=10,
        capacity_pages=64,
        requests=requests,
        page_moves=page_moves,
    )
    with tpu_envs.SGLANG_TPU_DSV41_EXTEND_HOST_FAST.override(False):
        _same(ehr.extend_window_pages(**kwargs), _extend_window_pages_earlier(**kwargs))


# ---------------------------------------------------------------------------
# direct_compile: _CompiledArtifact.__call__ vs the earlier always-no_grad call
# ---------------------------------------------------------------------------

_EARLIER_CALL = textwrap.dedent(
    r"""
    def __call__(self, call: tuple[tuple[Any, ...], dict[str, Any]]) -> Any:
        self.wait_for_compile()
        kv_pool_inputs = self.kv_pool.get_state() if self.kv_pool is not None else []
        # One snapshot of the model inputs per launch, as the list path takes.
        model_inputs = self.model_inputs
        why = self._prefix_skip_reason(model_inputs) if self.use_prefix_cache else None
        if self.use_prefix_cache and why is None:
            # The model-input tuple is the static prefix as is; only the KV state
            # (re-read above) and the per-call leaves are new each launch.
            _, _, planned, shared = self._launch_plan()
            leaves = (
                self._planned_tensor_inputs(call, planned)
                if shared is None
                else self._shared_tensor_inputs(call, shared)
            )
            if leaves is None:
                leaves = []
                self._append_tensor_inputs(call, leaves)
            inputs = model_inputs + tuple(kv_pool_inputs) + tuple(leaves)
            del leaves
            self._log_prefix(None, len(model_inputs), len(inputs))
        else:
            inputs = [*model_inputs, *kv_pool_inputs]
            self._append_tensor_inputs(call, inputs)
            if self.use_prefix_cache:
                self._log_prefix(why, len(model_inputs), len(inputs))

        log_census = not self.logged_launch
        if log_census:
            self._log_launch_inputs(len(inputs), len(kv_pool_inputs))
            if self.baked_inputs:
                self._log_baked(len(inputs))
            self._log_empty_tensors(
                "inputs", inputs, lambda: self._input_names(inputs, kv_pool_inputs)
            )
            self._log_view_inputs(inputs, kv_pool_inputs)

        if self.rng_device is None:
            runner = self._fast_runner() if self.use_fast_runner else None
            if runner is not None:
                # The argument form torch_tpu's own wrapper passes (a tuple).
                outputs = runner(inputs if type(inputs) is tuple else tuple(inputs))
            else:
                outputs = tpu_torch_compile.execute(
                    self.executable, inputs if type(inputs) is list else list(inputs)
                )
        else:
            generator = torch.tpu.default_generators[self.rng_device.index or 0]
            with tpu_torch_compile.MultiGeneratorLocker([generator]):
                inputs.append(tpu_torch_compile.get_device_state_tensor(generator))
                outputs = tpu_torch_compile.execute(self.executable, inputs)
                tpu_torch_compile.set_device_state_tensor(generator, outputs[-1])
                outputs = outputs[:-1]

        if log_census:
            self._log_empty_tensors("outputs", outputs)
        # A short output list would otherwise skip KV copy-backs silently; the
        # executable may come from a store rather than this trace.
        expected = (
            self.output_count
            + len(kv_pool_inputs)
            + len(self.mutated_input_paths)
            + len(self.callbacks)
        )
        if len(outputs) != expected:
            raise RuntimeError(
                "direct_compile executable output count changed: "
                f"expected={expected} (outputs={self.output_count}, "
                f"kv={len(kv_pool_inputs)}, "
                f"mutated={len(self.mutated_input_paths)}, "
                f"callbacks={len(self.callbacks)}) actual={len(outputs)}"
            )

        # Hand the updated KV state back to the live pool tensors.
        with torch.no_grad():
            kv_outputs = outputs[self.output_count :]
            if self.kv_handback is not None:
                # The handback reads reference counts: drop this call's own
                # second list of the pool tensors first.
                del inputs
                self.kv_handback(kv_pool_inputs, kv_outputs[: len(kv_pool_inputs)])
            else:
                for tensor, replacement in zip(kv_pool_inputs, kv_outputs):
                    tensor.copy_(replacement)
            mutated_start = self.output_count + len(kv_pool_inputs)
            for path, replacement in zip(
                self.mutated_input_paths,
                outputs[mutated_start : mutated_start + len(self.mutated_input_paths)],
                strict=True,
            ):
                _get_path(call, path).copy_(replacement)

        callback_outputs = outputs[
            self.output_count + len(kv_pool_inputs) + len(self.mutated_input_paths) :
        ]
        for callback, tensor in zip(self.callbacks, callback_outputs):
            callback(tensor)

        return tree_util.tree_unflatten(
            self.output_treespec, outputs[: self.output_count]
        )
    """
)

_DC_CHILD = textwrap.dedent(
    r"""
    import importlib.abc, importlib.machinery, json, sys
    from unittest import mock

    class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path, target=None):
            if fullname == "torch_tpu" or fullname.startswith("torch_tpu."):
                return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
            return None
        def create_module(self, spec):
            module = mock.MagicMock(name=spec.name)
            module.__path__ = []
            module.__spec__ = spec
            return module
        def exec_module(self, module):
            pass

    try:
        import torch_tpu  # noqa: F401
    except ImportError:
        sys.meta_path.insert(0, _StubFinder())
    try:
        import zstandard  # noqa: F401
    except ImportError:
        sys.modules["zstandard"] = mock.MagicMock(name="zstandard")

    import torch
    from jax import tree_util
    from sglang_tpu.compilation import direct_compile as dc
    from sglang_tpu.envs import envs as tpu_envs

    dc._is_tpu_tensor = lambda v: isinstance(v, torch.Tensor)
    namespace = dict(vars(dc))
    exec(sys.argv[1], namespace)

    class _Earlier(dc._CompiledArtifact):
        __call__ = namespace["__call__"]

    class _Pool:
        supports_kv_swap = True
        def __init__(self, n):
            self.buffers = [torch.full((4,), float(i)) for i in range(n)]
            self.sets = 0
        def get_state(self):
            return list(self.buffers)
        def set_state(self, state):
            self.sets += 1
            self.buffers = list(state)

    S = tree_util.SequenceKey
    def artifact(cls, pool, swap):
        with tpu_envs.SGLANG_TPU_DIRECT_COMPILE_KV_SWAP.override(swap):
            a = cls(
                executable=object(),
                model_inputs=(torch.zeros(1),),
                kv_pool=pool,
                tensor_inputs_key_paths=((S(0), S(0)), (S(0), S(1))),
                tensor_inputs_traced_shapes=((3,), (2,)),
                output_treespec=tree_util.tree_structure(0),
                output_count=1,
            )
        a.mutated_input_paths = ((S(0), S(1)),)
        return a

    def step(a, pool, mutated, k):
        def execute(executable, inputs):
            n = len(pool.buffers)
            kv = inputs[1:1 + n]
            leaves = inputs[1 + n:]
            return ([torch.ones(1) * k] + [t.clone() * 2 + k for t in kv]
                    + [leaves[1].clone() + 10 + k])
        with mock.patch.object(dc.tpu_torch_compile, "execute", new=execute):
            return a(((torch.zeros(3), mutated), {}))

    result = {}
    for cls_name, cls in (("now", dc._CompiledArtifact), ("earlier", _Earlier)):
        for swap in (False, True):
            for grad in (False, True):
                pool = _Pool(3)
                holder = pool.buffers[2]
                mutated = torch.zeros(2)
                a = artifact(cls, pool, swap)
                outs = []
                for k in range(4):
                    with torch.set_grad_enabled(grad):
                        outs.append(float(step(a, pool, mutated, k)))
                result[f"{cls_name}/{swap}/{grad}"] = {
                    "values": [t.tolist() for t in pool.buffers],
                    "holder": holder.tolist(),
                    "holder_is_pool": holder is pool.buffers[2],
                    "mutated": mutated.tolist(),
                    "outs": outs,
                    "sets": pool.sets,
                    "handback": None if a.kv_handback is None else
                        [a.kv_handback.swapped, a.kv_handback.copied],
                }
    print("RESULT " + json.dumps(result))
    """
)


def test_compiled_artifact_call_matches_the_earlier_call():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p and os.path.isdir(p))
    proc = subprocess.run(
        [sys.executable, "-c", _DC_CHILD, _EARLIER_CALL],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
        stdin=subprocess.DEVNULL,
    )
    lines = [x for x in proc.stdout.splitlines() if x.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stderr[-4000:]
    result = json.loads(lines[-1][len("RESULT ") :])
    for swap, grad in itertools.product(("False", "True"), ("False", "True")):
        now, earlier = result[f"now/{swap}/{grad}"], result[f"earlier/{swap}/{grad}"]
        assert now == earlier, (swap, grad, now, earlier)
        # The KV state (t -> 2 t + k) and the mutated input (m -> m + 10 + k) are
        # handed back every step, k = 0 .. 3.
        assert now["values"] == [[16.0 * i + 11.0] * 4 for i in range(3)]
        assert now["mutated"] == [46.0, 46.0]
        assert now["holder"] == [43.0] * 4  # the outside holder sees every update


# ---------------------------------------------------------------------------
# base_spec_worker._forward_decode: the attention-DP sampled vote
# ---------------------------------------------------------------------------


def _decode_worker(production, dp_attention, seen, raise_in_step=False):
    from sglang_tpu.experimental.speculative import base_spec_worker as bsw

    class _Worker:
        _forward_decode = bsw.TpuSpecWorker._forward_decode
        _verify_logits_output_mode = bsw.TpuSpecWorker._verify_logits_output_mode
        _verify_reads_top_k = bsw.TpuSpecWorker._verify_reads_top_k
        _relay_pad = False
        _verify_input_pack = False
        _spec_int_dtype = torch.int32
        num_verify_rows = 6
        _packed_result_d2h = False
        _verify_top_k_width = 1

        def _decode_bucket(self, batch, bs):
            return bs

        def _bucket_state(self, batch, padded_bs, verify_input):
            return SimpleNamespace(
                temperatures=None,
                top_ks=None,
                greedy_top1_eligible=True,
                _replace=lambda **kw: SimpleNamespace(**kw),
            )

        def step(self, batch, bucket, verify_input, grammar_barrier=None):
            draft = SimpleNamespace(draft_candidates=None)
            seen.append(
                (
                    self._dp_step_sampled,
                    self._verify_logits_output_mode(bucket, draft, batch),
                )
            )
            if raise_in_step:
                raise RuntimeError("step failed")
            committed = SimpleNamespace(state="next", kv_fence_tail=None)
            return committed, SimpleNamespace(hidden_states=None), None

        def _pack_decode_result(self, **kw):
            return SimpleNamespace(
                next_draft_input=bsw.HostPaddedDraftInput.__new__(
                    bsw.HostPaddedDraftInput
                )
            )

    w = _Worker()
    w._top1_production = production
    w._dp_attention = dp_attention
    w._dp_step_sampled = "outer"
    return w


def _batch(vote):
    b = SimpleNamespace(
        seq_lens=torch.zeros(2),
        req_pool_indices=torch.zeros(2),
        sampling_info=None,
        return_logprob=False,
        has_grammar=False,
    )
    if vote is not None:
        b.is_tpu_sampled_in_batch = vote
    return b


@pytest.mark.parametrize("raise_in_step", [False, True])
@pytest.mark.parametrize("vote", [False, True, None])
@pytest.mark.parametrize("dp_attention", [False, True])
@pytest.mark.parametrize("production", [False, True])
def test_forward_decode_vote_and_verify_mode(
    production, dp_attention, vote, raise_in_step, monkeypatch
):
    from sglang_tpu.experimental.speculative import base_spec_worker as bsw

    monkeypatch.setattr(
        bsw.TpuSpecVerifyInput, "from_batch", staticmethod(lambda *a, **k: None)
    )
    seen = []
    w = _decode_worker(production, dp_attention, seen, raise_in_step)
    if raise_in_step:
        with pytest.raises(RuntimeError, match="step failed"):
            w._forward_decode(_batch(vote))
    else:
        w._forward_decode(_batch(vote))
    assert w._dp_step_sampled == "outer"  # restored, also after an exception
    ((active, mode),) = seen
    sampled = True if vote is None else vote  # a missing vote reads "samples"
    assert active == (sampled if dp_attention else False)
    if not production:
        # The earlier rule (8025): a width-1 head reads the top-1 for any batch.
        assert mode is LogitsOutputMode.DISTRIBUTED_TOP_K
    else:
        # VERIFY_TOP1_PRODUCTION (the authorized change): under attention DP the
        # top-1 needs every rank greedy; without DP an eligible greedy batch.
        want_top1 = not (dp_attention and sampled)
        assert mode is (
            LogitsOutputMode.DISTRIBUTED_TOP_K
            if want_top1
            else LogitsOutputMode.FULL_VOCAB
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
