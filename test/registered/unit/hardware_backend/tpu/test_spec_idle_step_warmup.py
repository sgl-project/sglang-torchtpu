"""An idle DP rank's step inputs (TpuSpecWorker._build_idle_step_inputs) and a
busy step's bucket state without the relay pad (TpuSpecWorker._bucket_state) at every
batch bucket its peers can make it run: the startup warmup
(_warmup_logical_bs_ops) runs every eager device program the builder runs while
serving, with the same producers.

The builder's live mask is an eager ``!=`` over the uploaded pool rows. Under
EAGER_MODE=DEFER_AND_FUSE an eager op compiles together with its pending
producers, so the device-filled mask the loop warms (fill, then ``!=``) is a
different program: c4 DP8 smokes compiled the idle rank's at serving
(attributed to the next check, ``draft ... TARGET_VERIFY real=q5,b1``), and
DP4 x TP2 at q10,b2 and q20,b4 too.

CPU model of a program key: each eager op over device tensors is keyed by its
op and its inputs' producers, recursively, down to uploads and compiled-op
outputs (program inputs); the root key is taken where a compiled op or a D2H
consumes it. Off TPU a compiled op runs its function eagerly; here its body is
not recorded and its outputs are fresh program inputs, as on TPU. A
submit_pending is a program end: its tensors' keys are roots.

The busy bucket state's live mask (``req_pool_indices != 0``) is the same eager
``!=`` over the uploaded pool rows (the scheduler's, or padded_h2d's): layout 2
(TP8, without the relay pad) compiled it at the first decode of each
bucket."""

import contextlib
import types
import unittest
from unittest import mock

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten, tree_map

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.compilation.bucketer import Bucketer
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.speculative import base_spec_worker as base
from sglang_tpu.experimental.speculative import block_spec_worker as bsw
from sglang_tpu.experimental.speculative.spec_utils import spec_int_dtype

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# The DSV4.1 DSpark c4 recipes' tpu_compile_bs, DSpark block width 5.
BUCKETS = [1, 2, 4, 8, 16, 32, 64]
WIDTH = 5
# (name, attention-TP request alignment): DP8 runs attention TP 1; a generic
# attention TP 2 aligns requests to 2.
WORLDS = (("dp8", 1), ("attn_tp2_aligned", 2))
_FACTORIES = ("zeros", "ones", "full", "empty")
_COMPILED_OPS = (
    (bsw, "select_step_rows_packed"),
    (base, "select_verify_rows_packed"),
    (base, "select_verify_rows"),
    (base, "pad_state_rows"),
)


class _Census(TorchDispatchMode):
    """Program keys of eager device ops (see the module docstring)."""

    def __init__(self):
        super().__init__()
        self._tags = {}
        self._keep = []
        self._paused = 0
        self.roots = set()

    def tag(self, t):
        return self._tags.get(id(t))

    def _set(self, t, key):
        self._keep.append(t)
        self._tags[id(t)] = key

    def _leaf(self, x):
        if isinstance(x, torch.Tensor):
            key = self.tag(x)
            return key if key is not None else ("host", tuple(x.shape), x.dtype)
        return repr(x)

    def root(self, t):
        key = self.tag(t) if isinstance(t, torch.Tensor) else None
        if key is not None and key[0] != "input":
            self.roots.add(key)

    def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        if self._paused:
            return out
        leaves, _ = tree_flatten((args, kwargs))
        if not any(isinstance(x, torch.Tensor) and self.tag(x) for x in leaves):
            return out  # a host op
        key = (str(func), tuple(self._leaf(x) for x in leaves))
        for t in tree_flatten(out)[0]:
            if isinstance(t, torch.Tensor):
                self._set(t, key)
        return out

    @contextlib.contextmanager
    def patches(self):
        stack = contextlib.ExitStack()
        census = self
        real_to = torch.Tensor.to

        def to(t, *args, **kwargs):
            out = real_to(t, *args, **kwargs)
            if census.tag(t) is None and kwargs.get("non_blocking"):
                # A host -> device copy: a program input.
                if out is t:
                    with census.paused():
                        out = t.clone()
                census._set(out, ("input", tuple(out.shape), out.dtype))
            return out

        stack.enter_context(mock.patch.object(torch.Tensor, "to", to))
        for name in _FACTORIES:
            real = getattr(torch, name)

            def factory(*args, _real=real, _name=name, **kwargs):
                out = _real(*args, **kwargs)
                if kwargs.get("device") is not None:
                    census._set(out, ("fill", _name, tuple(out.shape), out.dtype))
                return out

            stack.enter_context(mock.patch.object(torch, name, factory))
        for module, name in _COMPILED_OPS:
            stack.enter_context(
                mock.patch.object(module, name, self._compiled(getattr(module, name)))
            )
        with stack:
            yield

    @contextlib.contextmanager
    def paused(self):
        self._paused += 1
        try:
            yield
        finally:
            self._paused -= 1

    def _compiled(self, op):
        census = self

        def call(*args, **kwargs):
            for t in tree_flatten((args, kwargs))[0]:
                census.root(t)
            with census.paused():
                out = op(*args, **kwargs)

                def fresh(t):
                    if not isinstance(t, torch.Tensor):
                        return t
                    t = t.clone()
                    census._set(t, ("input", tuple(t.shape), t.dtype))
                    return t

                return tree_map(fresh, out)

        return call


def _worker(*, align, pack, step_start):
    """A TpuBlockSpecWorker shell carrying what the warmup and the idle builder read."""
    sub = type("_Worker", (bsw.TpuBlockSpecWorker,), {"verify_window_rows": WIDTH})
    sub.__abstractmethods__ = frozenset()
    w = object.__new__(sub)
    w.device = torch.device("cpu")
    w.num_verify_rows = WIDTH
    w._spec_int_dtype = spec_int_dtype()
    w._verify_input_pack = pack
    w._step_start_rows = step_start
    w._step_start_ring = False
    w._relay_at_step_start = False
    w._relay_pad = True
    w._mask_token_id = 7
    w._draft_block_width = WIDTH
    w._dp_attention = True
    w._attn_tp_size = align
    w._target_worker = types.SimpleNamespace(
        model_runner=types.SimpleNamespace(max_running_requests=128)
    )
    bucketer = Bucketer("b", BUCKETS)
    w._b_bucketer = lambda: bucketer
    return w


def _idle_buckets(worker):
    """Every bucket an idle rank runs (_forward_idle_decode): its peers' largest
    live count can be anything up to the largest bucket."""
    return sorted(
        {
            worker._decode_bucket(types.SimpleNamespace(global_num_tokens=[n, 0]), 0)
            for n in range(1, BUCKETS[-1] + 1)
        }
    )


def _serving_roots(worker, pbs):
    census = _Census()
    with census.patches(), census, torch.no_grad():
        inputs = worker._idle_step_inputs(pbs)
        # Consumed later by the draft / verify / commit programs.
        for t in tree_flatten(tuple(inputs))[0]:
            census.root(t)
    return census.roots


def _warm_roots(worker):
    census = _Census()

    @contextlib.contextmanager
    def eager_warmup():
        yield census.root

    def accept(pbs, width):
        del width
        out = torch.zeros((pbs,), dtype=spec_int_dtype())
        census._set(out, ("input", tuple(out.shape), out.dtype))
        return types.SimpleNamespace(next_seq_lens=out)

    with (
        census.patches(),
        mock.patch.object(base, "eager_warmup", eager_warmup),
        mock.patch.object(base, "warmup_compiled_op", lambda *a, **k: None),
        mock.patch.object(bsw, "warmup_compiled_op", lambda *a, **k: None),
        mock.patch.object(worker, "_warmup_accept", accept, create=True),
        census,
    ):
        worker._warmup_logical_bs_ops()
    return census.roots


def _busy_serving_roots(worker, pbs, *, exact_bucket: bool, submits=None):
    """The busy, non-relay bucket state at ``pbs`` (_bucket_state on a bucket miss):
    the scheduler's uploaded pool rows (an exact bucket) or padded_h2d's upload;
    the live state padded by pad_state_rows; the live mask; its roots where it is
    submitted and where the step's programs consume the state. ``submits``: a
    list the submitted tensor tuples are appended to, with the bucket state."""
    from sglang_tpu.experimental.speculative.spec_types import SpecState

    census = _Census()
    live = pbs if exact_bucket else max(1, pbs - 1)
    submitted = [] if submits is None else submits

    def submit(tensors):
        tensors = tuple(tensors)
        submitted.append(tensors)
        for t in tensors:
            census.root(t)

    with (
        census.patches(),
        mock.patch.object(base, "submit_pending", submit),
        mock.patch.object(base, "is_host_padded", lambda info: True),
        census,
        torch.no_grad(),
    ):
        rows = torch.arange(1, live + 1, dtype=torch.int64)
        batch_rows = rows.to(worker.device, non_blocking=True)
        req_pool_indices = (
            batch_rows
            if exact_bucket
            else base.pad_rows(rows, pbs).to(worker.device, non_blocking=True)
        )
        state = SpecState(
            bonus_tokens=torch.zeros((live,), dtype=torch.int64).to(
                worker.device, non_blocking=True
            ),
            seq_lens=torch.zeros((live,), dtype=torch.int64).to(
                worker.device, non_blocking=True
            ),
            req_pool_indices=batch_rows,
            draft_carry=None,
        )
        worker.get_spec_state = lambda batch: state
        worker._bucket = None
        batch = types.SimpleNamespace(
            req_pool_indices=batch_rows,
            sampling_info=types.SimpleNamespace(is_all_greedy=True),
        )
        verify_input = types.SimpleNamespace(
            req_pool_indices=req_pool_indices, future_indices=None
        )
        bucket = worker._bucket_state(batch, pbs, verify_input)
        submitted.append(bucket)
        census.root(bucket.live_mask)
    return census.roots


def _configs():
    # The c4 recipes' form (packed window + step-start op), and the plain one.
    for pack, step_start in ((True, True), (False, False)):
        for int32 in (True, False):
            for cache in (True, False):
                yield pack, step_start, int32, cache


class TestSpecIdleStepWarmup(CustomTestCase):
    def test_idle_builder_programs_warmed_at_every_reachable_bucket(self):
        for name, align in WORLDS:
            for pack, step_start, int32, cache in _configs():
                case = (name, pack, step_start, int32, cache)
                with (
                    tpu_envs.SGLANG_TPU_DSV41_EAGER_INT32_INPUTS.override(int32),
                    tpu_envs.SGLANG_TPU_SPEC_IDLE_INPUT_CACHE.override(cache),
                ):
                    worker = _worker(align=align, pack=pack, step_start=step_start)
                    worker._idle_inputs = {}
                    warm = _warm_roots(worker)
                    buckets = _idle_buckets(worker)
                    if align == 1:
                        self.assertEqual(buckets, BUCKETS, case)
                    for pbs in buckets:
                        serving = _serving_roots(worker, pbs)
                        # The live mask at least: the builder is not program-free.
                        self.assertTrue(serving, (case, pbs))
                        self.assertLessEqual(serving, warm, (case, pbs, serving - warm))

    def test_device_filled_mask_is_not_the_idle_mask_program(self):
        """The root cause: the loop's mask over a device fill and the builder's
        mask over the uploaded pool rows are different programs."""
        worker = _worker(align=1, pack=True, step_start=True)
        worker._idle_inputs = {}
        census = _Census()
        with census.patches(), census, torch.no_grad():
            census.root(torch.zeros((4,), dtype=torch.int64, device="cpu") != 0)
        filled = set(census.roots)
        self.assertTrue(filled)
        self.assertFalse(filled & _serving_roots(worker, 4))

    def test_busy_bucket_mask_warmed_and_submitted_at_every_bucket(self):
        """Without the relay pad (the TP8 layout without it, any non-relay worker):
        the busy bucket state's live mask over the uploaded pool rows is a program
        _warmup_logical_bs_ops builds at every bucket, and _bucket_state submits
        it on its own, at both upload forms (exact bucket, padded)."""
        for attention_dp in (False, True):
            for pack, step_start, int32, _ in _configs():
                case = (attention_dp, pack, step_start, int32)
                with tpu_envs.SGLANG_TPU_DSV41_EAGER_INT32_INPUTS.override(int32):
                    worker = _worker(align=1, pack=pack, step_start=step_start)
                    worker._relay_pad = False
                    worker._dp_attention = attention_dp
                    worker._idle_inputs = {}
                    worker.make_dummy_carry = lambda bs: None
                    warm = _warm_roots(worker)
                    for pbs in BUCKETS:
                        for exact in (True, False):
                            serving = _busy_serving_roots(
                                worker, pbs, exact_bucket=exact
                            )
                            masks = {k for k in serving if "ne" in k[0]}
                            self.assertEqual(len(masks), 1, (case, pbs, serving))
                            self.assertLessEqual(masks, warm, (case, pbs, masks - warm))

    def test_busy_bucket_mask_needs_the_upload_form_warm(self):
        """The check's sensitivity: with only the device-filled mask warm (the
        loop before this change), the busy mask is not warmed."""
        worker = _worker(align=1, pack=True, step_start=True)
        worker._relay_pad = False
        worker._dp_attention = False
        worker.make_dummy_carry = lambda bs: None
        census = _Census()
        with census.patches(), census, torch.no_grad():
            census.root(torch.zeros((4,), dtype=torch.int64, device="cpu") != 0)
        mask = {
            k for k in _busy_serving_roots(worker, 4, exact_bucket=True) if "ne" in k[0]
        }
        self.assertTrue(mask)
        self.assertFalse(mask & census.roots)

    def test_busy_bucket_mask_submitted_on_its_own(self):
        """_bucket_state submits the live mask right after computing it: one
        submit, of that tensor alone."""
        worker = _worker(align=1, pack=True, step_start=True)
        worker._relay_pad = False
        worker._dp_attention = False
        worker.make_dummy_carry = lambda bs: None
        for exact in (True, False):
            submits = []
            _busy_serving_roots(worker, 2, exact_bucket=exact, submits=submits)
            *calls, bucket = submits
            self.assertEqual(len(calls), 1, calls)
            self.assertEqual(len(calls[0]), 1)
            self.assertIs(calls[0][0], bucket.live_mask)

    def test_warmup_idle_inputs_only_under_dp_attention(self):
        worker = _worker(align=1, pack=True, step_start=True)
        worker._dp_attention = False
        with mock.patch.object(
            base.TpuSpecWorker, "_build_idle_step_inputs", side_effect=AssertionError
        ):
            _warm_roots(worker)


if __name__ == "__main__":
    unittest.main()
