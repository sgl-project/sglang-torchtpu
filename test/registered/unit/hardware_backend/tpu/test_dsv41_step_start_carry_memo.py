"""SGLANG_TPU_DSV41_STEP_START_CARRY_MEMO: the carried step start split once
(draft_step_start.step_carry) gives the draft the same StepStartCarry as the
plain build, and the same keys.

Over randomized relay / step argument forms (tensors, ints, None, the ring
constants, held relays with shares): the draft carry's tensors are the same
objects, its static context and both pytree flattenings equal, the draft
specialization key, the step-start key and the in-trace rows key equal tuples;
the memo's keys are kept on the carry. The serving chain's digests are in
test_dsv41_draft_chain_harness (test_step_start_carry_memo_matches_plain_chain).
"""

import random
import unittest
from unittest import mock

import torch
from jax import tree_util
from torch.utils import _pytree as pytree

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.speculative import block_spec_worker as bsw
from sglang_tpu.models.deepseek_v41 import draft_step_start as dss

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

FLAG = tpu_envs.SGLANG_TPU_DSV41_STEP_START_CARRY_MEMO
_DTYPES = (torch.int32, torch.int64, torch.bool, torch.float32)


def _commit_op():
    """A module-level compiled op stand-in: keyed by its __qualname__."""


def _tensor(rng):
    shape = tuple(rng.randrange(1, 7) for _ in range(rng.randrange(1, 3)))
    return torch.zeros(shape, dtype=rng.choice(_DTYPES))


def _step_args(rng):
    """select_step_rows_packed's arguments as _step_start_args builds them."""
    pbs = rng.choice((1, 2, 4))
    ring = rng.random() < 0.5
    return (
        torch.zeros(pbs, 13, dtype=torch.int32),
        torch.zeros(pbs, dtype=torch.int64),
        6,
        torch.zeros(pbs, dtype=torch.int64),
        torch.zeros(pbs, dtype=torch.bool),
        rng.randrange(1000),
        6,
        torch.zeros(pbs, dtype=torch.int64) if ring else None,
        (1, 16, 64) if ring else None,
    )


def _relay(rng, step_args):
    """A held relay's arguments after share_step_args, or the no-relay carry."""
    if rng.random() < 0.3:
        return None, None, ""
    args = [_tensor(rng) for _ in range(rng.randrange(4, 9))]
    args.insert(rng.randrange(len(args)), rng.randrange(5))
    if rng.random() < 0.5:
        args.append(None)
    relay_args, shares = tuple(args), ",".join(
        f"{i}={j}" for i, j in ((1, 0), (3, 3)) if rng.random() < 0.5
    )
    return relay_args, (_commit_op, rng.randrange(3)), shares


def _cases(n, seed=0):
    rng = random.Random(seed)
    for _ in range(n):
        step_args = _step_args(rng)
        relay_args, relay_key, shares = _relay(rng, step_args)
        buffers = tuple(_tensor(rng) for _ in range(rng.randrange(1, 5)))
        layout = rng.choice(("", "fields:6", "fields:12|ring"))
        yield relay_args, relay_key, shares, step_args, buffers, layout


def _same_tree(test, a, b, msg):
    """Leaves pairwise identical (tensors by identity, others by value) and
    equal structure, under JAX's keyed and torch's flattening."""
    (la, sa), (lb, sb) = (tree_util.tree_flatten_with_path(x) for x in (a, b))
    test.assertEqual(sa, sb, msg)
    test.assertEqual([p for p, _ in la], [p for p, _ in lb], msg)
    for (_, x), (_, y) in zip(la, lb):
        test.assertTrue(x is y if isinstance(x, torch.Tensor) else x == y, msg)
    (ta, ca), (tb, cb) = pytree.tree_flatten(a), pytree.tree_flatten(b)
    test.assertEqual(ca, cb, msg)
    test.assertTrue(all(x is y for x, y in zip(ta, tb)), msg)


class StepStartCarryMemoTest(CustomTestCase):
    def setUp(self):
        dss._CARRY_MEMO_ON[0] = None
        self.addCleanup(dss._CARRY_MEMO_ON.__setitem__, 0, None)
        bsw._STEP_START_IN_DRAFT_LOGGED.clear()

    def test_draft_carry_and_keys_equal_the_plain_build(self):
        for i, (relay_args, relay_key, shares, step_args, buffers, layout) in (
            enumerate(_cases(200))
        ):
            plain_tuple = (relay_args, relay_key, shares, step_args)
            plain = dss.draft_carry(plain_tuple, buffers, layout)
            carried = dss.step_carry(relay_args, relay_key, shares, step_args)
            self.assertEqual(tuple(carried), plain_tuple)
            memo = dss.draft_carry(carried, buffers, layout)
            msg = (i, shares, layout)
            self.assertIs(memo.step, carried.base.step)
            self.assertEqual(
                [list(map(id, part)) for part in memo.tensors()],
                [list(map(id, part)) for part in plain.tensors()],
                msg,
            )
            self.assertEqual(memo.static(), plain.static(), msg)
            self.assertEqual(repr(memo.static()), repr(plain.static()), msg)
            _same_tree(self, memo, plain, msg)
            self.assertEqual(memo.relay_args(), plain.relay_args(), msg)
            _same_tree(self, memo.step_args(), plain.step_args(), msg)
            # The draft's specialization-key part: equal tuples, kept on the memo.
            self.assertIsNone(plain._key)
            key = dss.key(memo)
            self.assertEqual(key, dss.key(plain), msg)
            self.assertEqual(repr(key), repr(dss.key(plain)), msg)
            self.assertIs(dss.key(memo), key)
            self.assertIsNone(plain._key)  # the plain path caches nothing
            # The step-start key, from the tuple or the StepCarry.
            self.assertEqual(
                bsw._carry_step_key(carried), bsw._carry_step_key(plain_tuple), msg
            )
            # The traced unflatten is a plain carry again.
            leaves, spec = tree_util.tree_flatten(memo)
            back = tree_util.tree_unflatten(spec, leaves)
            self.assertIsNone(back._rs_sig)
            self.assertEqual(dss.key(back), key, msg)

    def test_rows_key_equal_with_the_flag(self):
        rng = random.Random(3)
        for i in range(100):
            rows = dss.RowsInTrace(
                _tensor(rng),
                _tensor(rng),
                tuple(_tensor(rng) for _ in range(rng.randrange(0, 5))),
                rng.choice(("fields:6", "fields:12")),
            )
            with FLAG.override(False):
                dss._CARRY_MEMO_ON[0] = None
                plain = dss.rows_key(rows)
            with FLAG.override(True):
                dss._CARRY_MEMO_ON[0] = None
                fast = dss.rows_key(rows)
            self.assertEqual(fast, plain, i)
            self.assertEqual(repr(fast), repr(plain), i)
        self.assertEqual(dss.rows_key(None), (None,))

    def test_draft_buffers_must_be_tensors(self):
        carried = dss.step_carry(None, None, "", _step_args(random.Random(1)))
        with self.assertRaises(TypeError):
            dss.draft_carry(carried, (torch.zeros(1), 3), "")

    def test_worker_decision(self):
        worker = mock.Mock(_step_start_in_draft=True)
        with FLAG.override(False), self.assertNoLogs(bsw.logger, "INFO"):
            self.assertFalse(bsw._step_start_carry_memo_decision(worker))
        with FLAG.override(True), self.assertLogs(bsw.logger, "INFO") as logs:
            self.assertTrue(bsw._step_start_carry_memo_decision(worker))
            worker._step_start_in_draft = False
            self.assertFalse(bsw._step_start_carry_memo_decision(worker))
        self.assertEqual(
            [m.split("site=step_start_carry_memo ")[1] for m in logs.output],
            [
                "used=True why=step_start_in_draft",
                "used=False why=step_start_in_draft_off",
            ],
        )


if __name__ == "__main__":
    unittest.main()
