# SPDX-License-Identifier: Apache-2.0
"""Host-side shortcuts of the low-concurrency stack that run at every point give the
same results as the code they replaced (CPU). Each reference below is the earlier
implementation, kept here as the oracle:

- kv_handback: the installed-tensor holder check and the lean loop's counters;
- packed_result.residual_fields: the early empty return vs the plain scan;
- extend_host_rows: direct CPU views, skipped contiguity / dtype copies and the
  cached lane arrays, with SGLANG_TPU_DSV41_EXTEND_HOST_FAST off;
- direct_compile's KV handback without a no_grad scope when grad is already off;
- the per-step attention-DP sampled vote save / restore around step().
"""

import itertools
import os
import sys
import time
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.envs import envs as tpu_envs

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_kv_handback as handback_base  # noqa: E402  (sibling module)

from sglang_tpu.compilation import kv_handback as kv  # noqa: E402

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


def test_holder_check_matches_the_earlier_one():
    for make in (lambda t: None, lambda t: [t], lambda t: t.view(-1)):
        tensor, update = torch.zeros(4), torch.ones(4)
        holder = make(tensor)  # noqa: F841  (an extra reference or a view)
        assert kv._unheld_installed(tensor, update) == _unheld_installed_earlier(
            tensor, update
        )
        del holder
    tensor, base = torch.zeros(4), torch.zeros(8)
    view_update = base[:4]
    assert kv._unheld_installed(tensor, view_update) == _unheld_installed_earlier(
        tensor, view_update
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


def _run(cls, steps):
    pool = handback_base._Pool([torch.zeros(4) for _ in range(3)])
    handback = cls(pool)
    held = []
    for step, hold in enumerate(steps):
        updates = [torch.full((4,), float(step * 3 + i)) for i in range(3)]
        if hold is not None:  # someone outside holds a pool tensor this step
            held.append(pool.buffers[hold])
        handback(pool.get_state(), updates)
    contents = [b.tolist() for b in pool.buffers]
    return (handback.fast_checks, handback.swapped, handback.copied), contents


@pytest.mark.parametrize("steps", [[None] * 5, [None, 1, None, 0, None, 2]])
def test_lean_loop_counters_match_the_earlier_loop(steps):
    with tpu_envs.SGLANG_TPU_DIRECT_COMPILE_KV_HANDBACK_LEAN.override(True):
        now = _run(kv.KVHandback, steps)
        earlier = _run(_EarlierLean, steps)
    assert now == earlier


# ---------------------------------------------------------------------------
# packed_result.residual_fields
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# extend_host_rows (EXTEND_HOST_FAST off)
# ---------------------------------------------------------------------------


def test_extend_host_rows_conversions_match_the_earlier_ones():
    from sglang_tpu.models.deepseek_v41 import extend_host_rows as ehr

    with tpu_envs.SGLANG_TPU_DSV41_EXTEND_HOST_FAST.override(False):
        for t in (
            torch.arange(6, dtype=torch.int64),
            torch.arange(6, dtype=torch.int32),
        ):
            got, want = ehr._np(t), t.detach().cpu().numpy()
            assert np.array_equal(got, want) and got.dtype == want.dtype
        for a in (
            np.arange(12, dtype=np.int64).reshape(3, 4),
            np.arange(12, dtype=np.int64).reshape(3, 4)[:, ::2],
            np.zeros((0, 4), dtype=np.int64),
        ):
            got = ehr._t(a)
            want = torch.from_numpy(np.ascontiguousarray(a))
            if want.numel() == 0:
                want = want.new_empty(want.shape)
            assert torch.equal(got, want) and got.dtype == want.dtype
            assert got.shape == want.shape and got.stride() == want.stride()


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_low_ratio_rows_and_window_pages_do_not_depend_on_the_input_dtype(dtype):
    """The skipped astype(int64) copies: int32 and int64 inputs give the same
    int64 results (the earlier code always converted)."""
    from sglang_tpu.models.deepseek_v41 import extend_host_rows as ehr

    with tpu_envs.SGLANG_TPU_DSV41_EXTEND_HOST_FAST.override(False):
        for ratio in (1, 2, 4):
            kwargs = dict(
                ratio=ratio,
                positions=torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=dtype),
                out_cache_loc=torch.arange(10, 18, dtype=dtype),
                valid=torch.tensor([1, 1, 1, 1, 1, 1, 0, 0], dtype=torch.bool),
                compress_valid=torch.tensor([1, 1, 0, 1, 1, 1, 1, 0], dtype=torch.bool),
            )
            ref = {
                k: (v.to(torch.int64) if v.dtype != torch.bool else v)
                for k, v in kwargs.items()
                if k != "ratio"
            }
            got = ehr.low_ratio_rows(**kwargs)
            want = ehr.low_ratio_rows(ratio=ratio, **ref)
            for x, y in zip(got, want, strict=True):
                assert torch.equal(x.to(torch.int64), y.to(torch.int64))
                assert x.dtype == y.dtype or dtype == torch.int32


# ---------------------------------------------------------------------------
# direct_compile: the KV handback without a no_grad scope when grad is off
# ---------------------------------------------------------------------------


def test_copy_without_no_grad_scope_matches_inside_it_when_grad_is_off():
    """The shortcut skips torch.no_grad() only when grad is already disabled: the
    same copies, the same values, and no autograd history either way."""
    with torch.no_grad():
        src = torch.arange(8, dtype=torch.float32)
    for scoped in (False, True):
        dst = torch.zeros(8)
        with torch.inference_mode(False), torch.set_grad_enabled(False):
            if scoped:
                with torch.no_grad():
                    dst.copy_(src)
            else:
                dst.copy_(src)
        assert torch.equal(dst, src) and dst.grad_fn is None and not dst.requires_grad


# ---------------------------------------------------------------------------
# base_spec_worker: the per-step attention-DP sampled vote
# ---------------------------------------------------------------------------


def test_dp_step_sampled_is_restored_after_the_step():
    """_forward_decode sets _dp_step_sampled around step() and restores it, also
    when step() raises; only _verify_logits_output_mode (production top-1) reads it."""
    import inspect

    from sglang_tpu.experimental.speculative.base_spec_worker import TpuSpecWorker

    src = inspect.getsource(TpuSpecWorker._forward_decode)
    assert 'prev_dp_sampled = getattr(self, "_dp_step_sampled", False)' in src
    assert "finally:\n            self._dp_step_sampled = prev_dp_sampled" in src
    readers = inspect.getsource(TpuSpecWorker)
    assert readers.count("_dp_step_sampled") == src.count("_dp_step_sampled") + 2


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
