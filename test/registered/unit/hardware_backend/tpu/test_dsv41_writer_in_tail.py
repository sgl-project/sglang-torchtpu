"""SGLANG_TPU_DSV41_WRITER_IN_TAIL: a busy DSpark decode step's draft KV writer
(fused accept, KV write, packed result) runs at the end of the target verify
program instead of as its own program.

Through the public entries on CPU, reusing test_dsv41_accept_in_writer's harness
(the real step / verify / commit, the real _write_draft_kv_eager; the target
forward and the KV write stubbed). With the flag, the stubbed target forward does
what the target policy's call does: it takes the pending carry
(tail_writer.take_pending), runs the writer body on its own output
(tail_writer.run_writer) and returns the verify output with the writer's outputs
(with_writer); commit then takes them (writer_of) instead of launching the writer.

Checks:
- TailWriterCarry round-trips through both pytree registries; its key splits the forms.
- _WriterKVPool orders / splits the state and refuses shared tensors.
- The metadata field is a graph input only with the flag.
- The decision gates.
- Over N decode steps with requests finishing and admitted mid-run, under simulated
  acceptance (AL 3.51, a persistent host RNG): the simulated sampler's draw sequence
  and every step's accepted tokens, lengths, committed state and packed tail are
  bitwise the separate-writer run's (the carry moves the draw before the verify
  launch, in the same order, once per step).
- Rank-check steps and cold forms keep the separate writer.
"""

import importlib.util
import os
import subprocess
import sys
import textwrap
import types
import unittest

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import tail_writer

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "_aiw_harness", os.path.join(_HERE, "test_dsv41_accept_in_writer.py")
)
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)

WRITER_IN_TAIL = tpu_envs.SGLANG_TPU_DSV41_WRITER_IN_TAIL
SIM_AL = 3.51


class _AllForms:
    """A warm set holding every form (the steps here run warmed forms)."""

    def __contains__(self, key):
        return True


_ALL_FORMS = _AllForms()
_DP_PATCH = None


def setUpModule():
    # The decision reads the attention DP size (the parallel config, unpublished
    # in these CPU tests): one DP rank unless a test patches it itself.
    from unittest import mock

    # The metadata field is fixed at import (flag off in this process): the
    # in-process tests patch the decision's check of it; MetadataFieldTest runs
    # the import with the flag in a subprocess.
    global _DP_PATCH
    _DP_PATCH = (
        mock.patch.object(H.bsw, "_attn_dp_size", return_value=1),
        mock.patch.object(H.bsw, "_backend_carries_tail_writer", return_value=True),
    )
    for patch in _DP_PATCH:
        patch.start()


def tearDownModule():
    for patch in _DP_PATCH:
        patch.stop()


def _carry(variant="sim_logits", *, cache_loc_2d=True, base=0):
    pbs, width = 4, 5
    offset = [base]

    def t(*shape):
        # Distinct values per field (each call continues the count), so a leaf
        # order swap in a round trip changes the values, not only the shapes.
        n = int(torch.tensor(shape).prod())
        out = torch.arange(offset[0], offset[0] + n).reshape(*shape)
        offset[0] += n
        return out

    return tail_writer.TailWriterCarry(
        variant=variant,
        accept_rest=(t(pbs, width - 1), t(pbs), t(pbs), t(pbs) > 1),
        positions=t(pbs * width),
        cache_loc=t(pbs * width),
        cache_loc_2d=t(pbs, width) if cache_loc_2d else None,
    )


def _same(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b) and a.dtype == b.dtype
    if isinstance(a, tuple):
        return isinstance(b, tuple) and len(a) == len(b) and all(map(_same, a, b))
    return a == b


class CarryTest(CustomTestCase):
    def test_pytree_round_trip_both_registries(self):
        from jax import tree_util
        from torch.utils import _pytree as pytree

        for kw in (dict(), dict(cache_loc_2d=False)):
            carry = _carry(**kw)
            leaves, spec = pytree.tree_flatten(carry)
            back = pytree.tree_unflatten(leaves, spec)
            self.assertTrue(_same(back.unpack(), carry.unpack()), kw)
            jleaves, jspec = tree_util.tree_flatten(carry)
            jback = tree_util.tree_unflatten(jspec, jleaves)
            self.assertTrue(_same(jback.unpack(), carry.unpack()), kw)
            self.assertEqual(back.variant, carry.variant)

    def test_key_paths_resolve_by_getattr_as_direct_compile_does(self):
        # direct_compile resolves every leaf of a call through its JAX key path
        # (GetAttrKey -> getattr, SequenceKey -> [idx]); a key naming a method
        # instead of an attribute fails only on TPU ("'method' object is not
        # subscriptable"), so resolve each path here.
        from jax import tree_util

        for kw in (dict(), dict(cache_loc_2d=False)):
            carry = _carry(**kw)
            for path, leaf in tree_util.tree_flatten_with_path(carry)[0]:
                value = carry
                for key in path:
                    if isinstance(key, tree_util.GetAttrKey):
                        value = getattr(value, key.name)
                    elif isinstance(key, tree_util.SequenceKey):
                        value = value[key.idx]
                    else:
                        self.fail(f"unexpected key {key!r}")
                self.assertIs(value, leaf, (kw, path))

    def test_key_is_stable_across_values(self):
        for kw in (dict(), dict(cache_loc_2d=False)):
            self.assertEqual(_carry(**kw).key(), _carry(base=1000, **kw).key(), kw)

    def test_key_splits_forms_not_values(self):
        a, b = _carry(), _carry()
        self.assertEqual(a.key(), b.key())
        self.assertNotEqual(a.key(), _carry("greedy_top_k").key())
        self.assertNotEqual(a.key(), _carry(cache_loc_2d=False).key())

    def test_key_splits_non_tensor_values(self):
        def carry(value):
            return tail_writer.TailWriterCarry(
                variant="sim_logits",
                accept_rest=(torch.zeros(4), value),
                positions=torch.zeros(8),
                cache_loc=torch.zeros(8),
                cache_loc_2d=None,
            )

        self.assertEqual(carry(3).key(), carry(3).key())
        self.assertNotEqual(carry(3).key(), carry(5).key())

    def test_unknown_variant_refused_at_build(self):
        with self.assertRaises(ValueError):
            _carry("sampled_whatever")

    def test_pending_slot_once(self):
        self.assertFalse(tail_writer.has_pending())
        tail_writer.set_pending(_carry())
        with self.assertRaises(RuntimeError):
            tail_writer.set_pending(_carry())
        self.assertIsNotNone(tail_writer.take_pending())
        self.assertIsNone(tail_writer.take_pending())


class PickleTest(CustomTestCase):
    """The shared SPMD compile pickles each graph's input / output interface to
    the other ranks (spmd_compiler._distribute -> dist.all_gather_object): every
    object of the carried verify must pickle by name (a factory-local
    TailWriterVerifyOutput does not)."""

    def _subprocess(self, code):
        # A fresh interpreter: unpickling where the class was never built.
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(sys.path)
        out = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(code)],
            env=env,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=600,
        )
        self.assertEqual(out.returncode, 0, out.stderr[-3000:])
        return out.stdout

    def test_verify_output_class_and_instance_round_trip(self):
        import pickle

        cls = tail_writer._verify_output_cls()
        self.assertEqual(cls.__qualname__, "TailWriterVerifyOutput")
        self.assertIs(tail_writer.TailWriterVerifyOutput, cls)
        self.assertIs(pickle.loads(pickle.dumps(cls)), cls)
        out = cls(
            next_token_logits=torch.ones(2, 3),
            hidden_states=torch.zeros(2, 4),
            dsv41_tail_writer=(torch.arange(3), torch.tensor([1])),
        )
        back = pickle.loads(pickle.dumps(out))
        self.assertIs(type(back), cls)
        self.assertTrue(torch.equal(back.dsv41_tail_writer[0], torch.arange(3)))

    def test_pytree_structures_pickle(self):
        import pickle

        from jax import tree_util

        cls = tail_writer._verify_output_cls()
        out = cls(
            next_token_logits=torch.ones(2, 3), dsv41_tail_writer=(torch.ones(1),)
        )
        for obj in (out, _carry(), _carry(cache_loc_2d=False)):
            treedef = tree_util.tree_structure(obj)
            self.assertEqual(pickle.loads(pickle.dumps(treedef)), treedef)
            self.assertEqual(pickle.loads(pickle.dumps(type(obj))), type(obj))
        carry = pickle.loads(pickle.dumps(_carry(cache_loc_2d=False)))
        self.assertEqual(carry.key(), _carry(cache_loc_2d=False).key())

    def test_unpickles_on_a_rank_that_never_built_the_class(self):
        import base64
        import pickle

        from jax import tree_util

        out_obj = tail_writer._verify_output_cls()(
            next_token_logits=None, dsv41_tail_writer=(torch.ones(1),)
        )
        blob = base64.b64encode(pickle.dumps(out_obj)).decode()
        # The shared compile ships the output PyTreeDef (ExecutableInterface).
        tree = base64.b64encode(
            pickle.dumps(tree_util.tree_structure(out_obj))
        ).decode()
        out = self._subprocess(
            f"""
            import base64, pickle
            obj = pickle.loads(base64.b64decode("{blob}"))
            print(type(obj).__qualname__, float(obj.dsv41_tail_writer[0][0]))
            treedef = pickle.loads(base64.b64decode("{tree}"))
            print("leaves", treedef.num_leaves)
            """
        )
        self.assertIn("TailWriterVerifyOutput 1.0", out)
        self.assertIn("leaves 1", out)


class _Pool:
    def __init__(self, tensors, swap=True):
        self.tensors = list(tensors)
        self.supports_kv_swap = swap
        self.marker = "primary"

    def get_state(self):
        return list(self.tensors)

    def set_state(self, state):
        self.tensors = list(state)


class WriterKVPoolTest(CustomTestCase):
    def test_state_order_split_and_swap(self):
        from sglang_tpu.models.deepseek_v41.compile_policy import _WriterKVPool

        p = [torch.zeros(2), torch.zeros(3)]
        d = [torch.ones(4)]
        pool = _WriterKVPool(primary=_Pool(p), draft_pool=_Pool(d))
        state = pool.get_state()
        self.assertEqual([t.numel() for t in state], [2, 3, 4])
        new = [torch.full((2,), 7.0), torch.full((3,), 8.0), torch.full((4,), 9.0)]
        pool.set_state(new)
        self.assertIs(pool._primary.tensors[1], new[1])
        self.assertIs(pool._draft_pool.tensors[0], new[2])
        self.assertTrue(pool.supports_kv_swap)
        self.assertEqual(pool.marker, "primary")  # everything else is the primary's
        off = _WriterKVPool(primary=_Pool(p), draft_pool=_Pool(d, swap=False))
        self.assertFalse(off.supports_kv_swap)

    def test_shared_tensor_refused(self):
        from sglang_tpu.models.deepseek_v41.compile_policy import _WriterKVPool

        shared = torch.zeros(2)
        pool = _WriterKVPool(primary=_Pool([shared]), draft_pool=_Pool([shared]))
        with self.assertRaises(ValueError):
            pool.get_state()

    def test_addressless_tensors_not_shared(self):
        # Empty and meta tensors report data_ptr() 0: distinct ones are not one
        # buffer.
        from sglang_tpu.models.deepseek_v41.compile_policy import _WriterKVPool

        for make in (lambda: torch.zeros(0), lambda: torch.zeros(2, device="meta")):
            pool = _WriterKVPool(primary=_Pool([make()]), draft_pool=_Pool([make()]))
            self.assertEqual(len(pool.get_state()), 2)


class MetadataFieldTest(CustomTestCase):
    def test_graph_input_only_with_flag(self):
        code = textwrap.dedent(
            """
            from sglang_tpu.models.deepseek_v41 import attention_backend as ab
            print("tail_writer" in ab._METADATA_INPUT_FIELDS)
            """
        )
        for flag, want in (("0", "False"), ("1", "True")):
            env = dict(os.environ, SGLANG_TPU_DSV41_WRITER_IN_TAIL=flag)
            out = subprocess.run(
                [sys.executable, "-c", code],
                env=env,
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=600,
            )
            self.assertEqual(
                out.stdout.strip().splitlines()[-1], want, out.stderr[-2000:]
            )


class DecisionTest(CustomTestCase):
    def setUp(self):
        H.bsw._WRITER_IN_TAIL_LOGGED.clear()

    def _decide(self, flag, **attrs):
        w = types.SimpleNamespace(
            **{"_accept_in_writer": True, "_relay_pad": False, **attrs}
        )
        with (
            WRITER_IN_TAIL.override(flag),
            tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT.override(True),
        ):
            return H.bsw._writer_in_tail_decision(w)

    def test_gates(self):
        self.assertFalse(self._decide(False))
        self.assertTrue(self._decide(True))
        self.assertFalse(self._decide(True, _accept_in_writer=False))
        self.assertFalse(self._decide(True, _relay_pad=True))
        with (
            WRITER_IN_TAIL.override(True),
            tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT.override(False),
        ):
            w = types.SimpleNamespace(_accept_in_writer=True, _relay_pad=False)
            self.assertFalse(H.bsw._writer_in_tail_decision(w))

    def test_refused_with_step_start_in_draft(self):
        # Its verify forms carry tpu_rows_in_trace, which the tail+writer warmup
        # does not set: serving's keys would miss every warmed form.
        self.assertFalse(self._decide(True, _step_start_in_draft=True))
        self.assertTrue(self._decide(True, _step_start_in_draft=False))

    def test_refused_when_the_backend_imported_flag_off(self):
        from unittest import mock

        with mock.patch.object(
            H.bsw, "_backend_carries_tail_writer", return_value=False
        ):
            self.assertFalse(self._decide(True))

    def test_refused_with_relay_at_step_start(self):
        # A held relay's pending history write would land between carry and commit.
        self.assertFalse(self._decide(True, _relay_at_step_start=True))


class DPSharedVariantTest(CustomTestCase):
    """Attention DP: every rank launches the same verify program each step. The
    variant comes from shared state only (bucket, logits form, simulated accept,
    the MLP sync's gathered is_tpu_sampled_in_batch); a rank whose own step does
    not fuse to it (sampled, rank-check) runs it committing nothing."""

    PBS = 4

    def _worker(self, *, sim, top_k_width=None, own_greedy=True, rank_check=False):
        bsw = H.bsw.TpuBlockSpecWorker
        draws = []
        forced = torch.zeros(self.PBS, dtype=torch.int32)

        def variant_of(self_, *, padded_bs, has_top_k, greedy):
            if sim:
                return "sim_top_k" if has_top_k else "sim_logits"
            if not greedy:
                return None
            return "greedy_top_k" if has_top_k else "greedy_logits"

        def simulated_accept(_, p):
            draws.append(p)
            return (torch.ones(p, dtype=torch.int32),)

        rows = types.SimpleNamespace(
            flat_positions=torch.arange(20),
            flat_cache_locs=torch.arange(20),
            cache_locs=torch.arange(20).reshape(4, 5),
        )
        w = types.SimpleNamespace(
            _writer_in_tail=True,
            _simulate_acc_len=3.51 if sim else 0,
            target_worker=types.SimpleNamespace(
                model_runner=types.SimpleNamespace(_tail_writer_ready=True)
            ),
            _verify_top_k_width=top_k_width,
            _simulated_correct={(self.PBS, 0): forced},
            _tail_writer_warm=lambda v, p: True,
            _writer_rows=lambda r, st, vi: rows,
        )
        bind = lambda f: types.MethodType(f, w)  # noqa: E731
        w._fused_accept_variant_of = bind(variant_of)
        w._simulated_accept = bind(simulated_accept)
        w._rank_check_due = lambda: rank_check
        w._verify_logits_output_mode = lambda b, d, batch=None: (
            H.bsw.LogitsOutputMode.DISTRIBUTED_TOP_K
            if top_k_width == 1
            and b.temperatures is None
            and not getattr(batch, "is_tpu_sampled_in_batch", False)
            else H.bsw.LogitsOutputMode.FULL_VOCAB
        )
        for name in (
            "_tail_writer_carry",
            "_idle_tail_writer_carry",
            "_dp_tail_writer_variant",
            "_build_tail_writer_carry",
            "_tail_writer_no_rows",
        ):
            setattr(w, name, bind(getattr(bsw, name)))
        bucket = types.SimpleNamespace(
            state=types.SimpleNamespace(seq_lens=torch.zeros(self.PBS)),
            live_mask=torch.ones(self.PBS, dtype=torch.bool),
            temperatures=None if own_greedy else torch.ones(self.PBS),
            top_ks=None if own_greedy else torch.ones(self.PBS),
        )
        draft = types.SimpleNamespace(
            draft_tokens=torch.zeros(self.PBS, 4, dtype=torch.int64),
            num_verify_drafts=torch.full((self.PBS,), 4, dtype=torch.int32),
        )
        return w, bucket, draft, draws, forced

    def _run(self, fn, w, bucket, draft, *, dp=8, sampled_anywhere=False):
        from unittest import mock

        batch = types.SimpleNamespace(is_tpu_sampled_in_batch=sampled_anywhere)
        with mock.patch.object(H.bsw, "_attn_dp_size", return_value=dp):
            return getattr(w, fn)(bucket, draft, None, None, batch)

    def test_served_steps_fuse_only_when_no_rank_samples(self):
        w, bucket, draft, draws, _ = self._worker(sim=False)
        carry, accept = self._run("_tail_writer_carry", w, bucket, draft)
        self.assertEqual(carry.variant, "greedy_logits")
        self.assertIsNotNone(accept)  # this greedy rank commits through it
        # Any rank sampling: every rank keeps the plain tail.
        self.assertIsNone(
            self._run("_tail_writer_carry", w, bucket, draft, sampled_anywhere=True)
        )
        self.assertIsNone(
            self._run(
                "_idle_tail_writer_carry", w, bucket, draft, sampled_anywhere=True
            )
        )
        # A batch without the gathered column never assumes its peers greedy.
        self.assertIsNone(w._dp_tail_writer_variant(self.PBS, object()))
        self.assertEqual(draws, [])

    def test_rank_check_step_runs_the_program_committing_nothing(self):
        w, bucket, draft, draws, forced = self._worker(sim=True, rank_check=True)
        carry, accept = self._run("_tail_writer_carry", w, bucket, draft)
        self.assertEqual(carry.variant, "sim_logits")  # the peers' program
        self.assertIsNone(accept)  # its own standalone accept follows
        rest = carry.unpack()[0]
        self.assertIs(rest[1], forced)  # no draw: the separate path draws once
        self.assertFalse(bool(rest[-1].any()))  # every row padding
        self.assertEqual(draws, [])

    def test_sim_step_commits_and_draws_once(self):
        # Greedy across all DP ranks: sim_top_k engages and draws once.
        w, bucket, draft, draws, _ = self._worker(sim=True, top_k_width=1)
        carry, accept = self._run(
            "_tail_writer_carry", w, bucket, draft, sampled_anywhere=False
        )
        self.assertEqual(carry.variant, "sim_top_k")
        self.assertIsNotNone(accept)
        self.assertEqual(draws, [self.PBS])

        # Any rank sampling under simulation: DP shared variant falls back to
        # sim_logits (FULL_VOCAB) both for non-greedy local rank and greedy local
        # rank paired with a sampling peer, never greedy top-1 on temp > 0.
        for own_greedy in (False, True):
            w2, bucket2, draft2, draws2, _ = self._worker(
                sim=True, top_k_width=1, own_greedy=own_greedy
            )
            carry2, accept2 = self._run(
                "_tail_writer_carry", w2, bucket2, draft2, sampled_anywhere=True
            )
            self.assertEqual(carry2.variant, "sim_logits", own_greedy)
            self.assertIsNotNone(accept2, own_greedy)
            self.assertEqual(draws2, [self.PBS], own_greedy)

    def test_idle_rank_carries_the_shared_variant_without_a_draw(self):
        for width, want in ((1, "sim_top_k"), (None, "sim_logits")):
            w, bucket, draft, draws, forced = self._worker(sim=True, top_k_width=width)
            carry, accept = self._run("_idle_tail_writer_carry", w, bucket, draft)
            self.assertEqual(carry.variant, want)
            self.assertIsNone(accept)
            self.assertIs(carry.unpack()[0][1], forced)
            self.assertEqual(draws, [])

    def test_no_commit_rows_are_cached_per_bucket(self):
        """The no-commit carry's all-padding mask is one cached tensor per bucket
        (warmup fills it): no eager zeros_like per idle step at serving time."""
        w, bucket, draft, _, _ = self._worker(sim=True)
        first = self._run("_idle_tail_writer_carry", w, bucket, draft)[0]
        second = self._run("_idle_tail_writer_carry", w, bucket, draft)[0]
        a, b = first.unpack()[0][-1], second.unpack()[0][-1]
        self.assertIs(a, b)
        self.assertFalse(bool(a.any()))
        self.assertEqual(tuple(a.shape), (self.PBS,))

    def test_one_dp_rank_keeps_its_own_decision(self):
        w, bucket, draft, _, _ = self._worker(sim=False, own_greedy=False)
        self.assertIsNone(self._run("_tail_writer_carry", w, bucket, draft, dp=1))
        self.assertIsNone(self._run("_idle_tail_writer_carry", w, bucket, draft, dp=1))
        w, bucket, draft, _, _ = self._worker(sim=True, rank_check=True)
        self.assertIsNone(self._run("_tail_writer_carry", w, bucket, draft, dp=1))


class CommitGuardTest(CustomTestCase):
    """commit()'s and verify()'s guards on a carried step."""

    def _out(self, n=9):
        return types.SimpleNamespace(
            dsv41_tail_writer=tuple(torch.tensor([i]) for i in range(n)),
            has_next_token_global_top_k=False,
        )

    def test_verify_without_writer_or_in_another_form_raises(self):
        check = H.bsw.TpuBlockSpecWorker._check_tail_writer_output
        bucket = types.SimpleNamespace(live_mask=torch.ones(4, dtype=torch.bool))
        check(None, bucket, self._out(9), "sim_logits")  # writer ran, logits form
        with self.assertRaisesRegex(RuntimeError, "did not run"):
            check(
                None,
                bucket,
                types.SimpleNamespace(has_next_token_global_top_k=False),
                "sim_logits",
            )
        top_k = self._out(9)
        top_k.has_next_token_global_top_k = True
        with self.assertRaisesRegex(RuntimeError, "logits form"):
            check(None, bucket, top_k, "sim_logits")


class DeferredWarmupTest(CustomTestCase):
    """The carried warmup under the shared SPMD compile: submitted inside the
    warmup scope, executed only at its join, so the carry must be on the
    metadata both while the call's inputs are captured and at the deferred
    wait, and off it in between and afterwards."""

    def test_carry_bound_at_submit_and_repinned_at_wait(self):
        from unittest import mock

        from sglang_tpu.compilation.pending_call import PendingCall
        from sglang_tpu.models.deepseek_v41 import compile_policy as cp

        md = types.SimpleNamespace(tail_writer=None)
        ctx = types.SimpleNamespace(
            attn_backend=types.SimpleNamespace(forward_metadata=md)
        )
        carry, seen = _carry(), []

        def warm(*args, **kwargs):
            seen.append(("submit", md.tail_writer))
            return PendingCall(lambda: seen.append(("run", md.tail_writer)) or "out")

        with mock.patch.object(cp, "get_forward_context", return_value=ctx):
            pending = cp._carrying_tail_writer_warm(carry, warm)()
            self.assertIsNone(md.tail_writer)  # off between submit and join
            self.assertEqual(pending.wait(), "out")
        self.assertIsNone(md.tail_writer)
        self.assertEqual(seen, [("submit", carry), ("run", carry)])


class SpecializationKeyTest(CustomTestCase):
    def test_carry_form_enters_the_verify_key(self):
        from unittest import mock

        from sglang_tpu.compilation.decoder_compile_policy import (
            DecoderTpuCompilePolicy,
        )
        from sglang_tpu.models.deepseek_v41 import attention_backend as ab
        from sglang_tpu.models.deepseek_v41 import compile_policy as cp

        policy = object.__new__(cp.DeepseekV4DecoderTpuCompilePolicy)
        for name in ("_step_start_in_draft", "_rows_in_trace_on", "_decoder_replay_on"):
            setattr(policy, name, lambda: False)

        def key(md):
            return policy._direct_compile_specialization_key(md)

        with mock.patch.object(
            DecoderTpuCompilePolicy,
            "_direct_compile_specialization_key",
            lambda self, md, *a, **k: ("base",),
        ):
            with mock.patch.object(ab, "TAIL_WRITER_FIELDS_ON", False):
                self.assertEqual(
                    key(types.SimpleNamespace(tail_writer=None)), ("base",)
                )
            with mock.patch.object(ab, "TAIL_WRITER_FIELDS_ON", True):
                plain = key(types.SimpleNamespace(tail_writer=None))
                logits = key(types.SimpleNamespace(tail_writer=_carry("sim_logits")))
                top_k = key(types.SimpleNamespace(tail_writer=_carry("sim_top_k")))
                no_2d = key(
                    types.SimpleNamespace(
                        tail_writer=_carry("sim_logits", cache_loc_2d=False)
                    )
                )
        self.assertEqual(plain, ("base", None))
        self.assertEqual(len({plain, logits, top_k, no_2d}), 4)


class _MergedRun(H._Run):
    """_Run whose simulated sampler draws from a persistent host RNG (recording
    the draw sequence) and whose target forward, with a pending carry, runs the
    writer body as the target policy's tail+writer program does."""

    def __init__(self, worker, case, gen, draws, merged_steps):
        super().__init__(worker, case)
        self._gen, self._draws, self._merged = gen, draws, merged_steps

    def __call__(self):
        w, c = self.worker, self.case
        gen, draws, merged = self._gen, self._draws, self._merged
        n = c.width - 1

        def simulated_accept(p):
            # AL 3.51: accept lengths in [0, n], mean ~SIM_AL, from one host RNG.
            k = torch.poisson(torch.full((p,), SIM_AL - 1.0), generator=gen) + 1
            forced = k.clamp(0, n).to(c.forced.dtype)
            draws.append(forced.clone())
            return forced, c.bonus, c.draft_tokens

        orig_init = H._Run.__call__

        def patched_forward(fwd):
            def forward_target_verify(**kw):
                carry = tail_writer.take_pending()
                out = fwd(**kw)
                if carry is None:
                    return out
                merged.append(carry.variant)
                return tail_writer.with_writer(
                    out, tail_writer.run_writer(w._block_draft_worker, out, carry)
                )

            return forward_target_verify

        # _Run installs its own stubs inside __call__; wrap them after install.
        real_setattr = type(w).__setattr__

        def setattr_hook(obj, name, value):
            if name == "_forward_target_verify":
                value = patched_forward(value)
            elif name == "_simulated_accept":
                value = simulated_accept
            real_setattr(obj, name, value)

        cls = type(w)
        cls.__setattr__ = setattr_hook
        try:
            return orig_init(self)
        finally:
            cls.__setattr__ = real_setattr


class _MergedShell(H._Shell):
    # The decisions read support from the class's own body (vars(type(worker))).
    _supports_packed_result_d2h = True
    _supports_accept_in_writer = True


_MergedShell.__abstractmethods__ = frozenset()


def _run_steps(flag, steps, *, mode="sim", top_k=False, seed=0, rank_check=0, tp=1):
    """N decode steps (one per (pbs, bs) in ``steps``) through the real
    step / verify / commit; returns (per-step (accept, state, kv_fence_tail),
    draw sequence, merged variants)."""
    gen = torch.Generator().manual_seed(1234)
    draws, merged, out = [], [], []
    with (
        H.FLAG.override(True),
        H.PACK.override(True),
        H.SIM_COMPILED.override(True),
        WRITER_IN_TAIL.override(flag),
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT.override(True),
    ):
        worker, _ = H._worker(
            width=5,
            mode=mode,
            top_k=top_k,
            rank_check=rank_check,
            tp=tp,
            cls=_MergedShell,
        )
        if mode == "sim":
            worker._simulate_acc_len = SIM_AL
        if rank_check:
            # The digest's collective is not this test's subject: count the verify
            # as _check_rank_agreement does (same in both runs).
            def check(accept, _w=worker):
                _w._verify_ct += 1

            worker._check_rank_agreement = check
        worker._writer_in_tail = H.bsw._writer_in_tail_decision(worker)
        worker._target_worker.model_runner._tail_writer_ready = True
        worker._tail_writer_warm_set = _ALL_FORMS  # every form warmed
        for i, (pbs, bs) in enumerate(steps):
            case = H._Case(
                torch.Generator().manual_seed(seed + i), pbs=pbs, bs=bs, width=5
            )
            run = _MergedRun(worker, case, gen, draws, merged)
            run()
            accept, commit = run.steps[-1][2], run.steps[-1][0]
            out.append((accept, commit.state, commit.kv_fence_tail))
    return out, draws, merged


# Requests finish (bs falls) and are admitted (bs rises) mid-run; buckets change.
_STEPS = [
    (4, 4),
    (4, 3),
    (4, 3),
    (2, 2),
    (4, 4),
    (8, 6),
    (8, 8),
    (4, 2),
    (1, 1),
    (2, 2),
]


class StepsBitwiseTest(CustomTestCase):
    def setUp(self):
        H.pr._LOGGED.clear()
        H.bsw._ACCEPT_IN_WRITER_LOGGED.clear()
        H.bsw._WRITER_IN_TAIL_LOGGED.clear()

    def _check(self, **kw):
        on, draws_on, merged = _run_steps(True, _STEPS, **kw)
        off, draws_off, merged_off = _run_steps(False, _STEPS, **kw)
        self.assertEqual(merged_off, [])
        return on, off, draws_on, draws_off, merged

    def _assert_same_steps(self, on, off, draws_on, draws_off):
        self.assertEqual(len(draws_on), len(draws_off))
        for i, (a, b) in enumerate(zip(draws_on, draws_off)):
            self.assertTrue(torch.equal(a, b), ("draw", i))
        for i, (x, y) in enumerate(zip(on, off)):
            for name, a, b in zip(("accept", "state", "kv_fence_tail"), x, y):
                H._assert_tensors_same(self, a, b, ("step", i, name))

    def test_sim_al351_logits_finish_admit_bitwise(self):
        on, off, d_on, d_off, merged = self._check(mode="sim", top_k=False)
        self.assertEqual(merged, ["sim_logits"] * len(_STEPS))
        self.assertEqual(len(d_on), len(_STEPS))  # one draw per step
        self._assert_same_steps(on, off, d_on, d_off)

    def test_sim_al351_top_k_bitwise(self):
        on, off, d_on, d_off, merged = self._check(mode="sim", top_k=True)
        self.assertEqual(merged, ["sim_top_k"] * len(_STEPS))
        self._assert_same_steps(on, off, d_on, d_off)

    def test_greedy_bitwise(self):
        for top_k in (False, True):
            on, off, d_on, d_off, merged = self._check(mode="real", top_k=top_k)
            want = "greedy_top_k" if top_k else "greedy_logits"
            self.assertEqual(merged, [want] * len(_STEPS))
            self.assertEqual(d_on, [])
            self._assert_same_steps(on, off, d_on, d_off)

    def test_rank_check_steps_keep_separate_writer(self):
        on, off, d_on, d_off, merged = self._check(mode="sim", rank_check=3, tp=2)
        # Every third verify is a rank-check step: separate writer there.
        self.assertEqual(len(merged), len(_STEPS) - len(_STEPS) // 3)
        self._assert_same_steps(on, off, d_on, d_off)

    def test_cold_form_after_freeze_keeps_separate_writer(self):
        gen = torch.Generator().manual_seed(1)
        draws, merged = [], []
        with (
            H.FLAG.override(True),
            H.PACK.override(True),
            H.SIM_COMPILED.override(True),
            WRITER_IN_TAIL.override(True),
            tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT.override(True),
        ):
            worker, _ = H._worker(width=5, mode="sim", cls=_MergedShell)
            worker._writer_in_tail = True
            worker._target_worker.model_runner._tail_writer_ready = True
            worker._tail_writer_warm_set = frozenset({("sim_logits", 8)})
            for pbs, bs in ((4, 4), (8, 8)):
                case = H._Case(
                    torch.Generator().manual_seed(pbs), pbs=pbs, bs=bs, width=5
                )
                _MergedRun(worker, case, gen, draws, merged)()
        self.assertEqual(merged, ["sim_logits"])  # only the warmed bucket 8 merged
        # The refused cold step drew once too, as the separate path does.
        self.assertEqual(len(draws), 2)

    def test_not_ready_keeps_separate_writer(self):
        gen = torch.Generator().manual_seed(1)
        draws, merged = [], []
        with (
            H.FLAG.override(True),
            H.PACK.override(True),
            H.SIM_COMPILED.override(True),
            WRITER_IN_TAIL.override(True),
            tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT.override(True),
        ):
            worker, _ = H._worker(width=5, mode="sim", cls=_MergedShell)
            worker._writer_in_tail = True
            case = H._Case(torch.Generator().manual_seed(0), pbs=4, bs=4, width=5)
            _MergedRun(worker, case, gen, draws, merged)()
        self.assertEqual(merged, [])


class SimDevCarryTest(CustomTestCase):
    """With SIM_ACCEPT_ON_DEVICE (sim_dev_* variants) the tail+writer carry passes the
    draw parameters [lower, upper, threshold], as _pending_accept does, not the host
    sampler's per-request forced counts."""

    def test_sim_dev_carry_takes_the_draw_parameters(self):
        from sglang_tpu.experimental.speculative import spec_ops
        from sglang_tpu.experimental.speculative.block_spec_worker import (
            TpuBlockSpecWorker,
        )

        pbs, n = 4, 5
        worker = object.__new__(TpuBlockSpecWorker)
        # AL 3: commit lengths 3 or 4, threshold 0 (always the lower one).
        worker._sim_draw_params = torch.tensor([3, 4, 0], dtype=torch.int32)
        worker._simulated_accept = lambda bs: (torch.full((bs,), 2),)
        worker._simulated_correct = {(pbs, 0): torch.zeros((pbs,), dtype=torch.int32)}
        worker._tail_writer_warm = lambda variant, bs: True
        rows = types.SimpleNamespace(
            flat_positions=torch.zeros((pbs * (n + 1),), dtype=torch.int64),
            flat_cache_locs=torch.zeros((pbs * (n + 1),), dtype=torch.int64),
            cache_locs=torch.zeros((pbs, n + 1), dtype=torch.int64),
        )
        worker._writer_rows = lambda rows_, state, verify_input: rows
        draft_tokens = torch.arange(pbs * n, dtype=torch.int64).reshape(pbs, n)
        seq_lens = torch.full((pbs,), 100, dtype=torch.int64)
        bucket = types.SimpleNamespace(
            state=types.SimpleNamespace(seq_lens=seq_lens),
            live_mask=torch.ones((pbs,), dtype=torch.bool),
        )
        draft_result = types.SimpleNamespace(
            draft_tokens=draft_tokens,
            num_verify_drafts=torch.full((pbs,), n),
        )
        captured = {}
        real = tail_writer.TailWriterCarry
        tail_writer.TailWriterCarry = lambda **kw: captured.update(kw) or object()
        try:
            worker._build_tail_writer_carry(
                "sim_dev_logits", pbs, bucket, draft_result, rows, None, commits=True
            )
        finally:
            tail_writer.TailWriterCarry = real
        forced = captured["accept_rest"][1]
        self.assertIs(forced, worker._sim_draw_params)
        accepted = spec_ops.draw_simulated_correct(draft_tokens, seq_lens, forced)
        # Two accepted drafts per request (commit 3 minus the bonus); the host
        # forced counts [2, 2, 2, 2] read as parameters would give one.
        self.assertEqual(accepted.tolist(), [2] * pbs)
        wrong = spec_ops.draw_simulated_correct(
            draft_tokens, seq_lens, torch.full((pbs,), 2, dtype=torch.int32)
        )
        self.assertEqual(wrong.tolist(), [1] * pbs)


if __name__ == "__main__":
    unittest.main()
