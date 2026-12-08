# SPDX-License-Identifier: Apache-2.0
"""compiled_op._canonical_tensor_cached (SGLANG_OPT_COMPILED_OP_STRIDE_CACHE)
decides exactly as the uncached _canonical_tensor rule: pass a tensor through only at storage offset 0 with exactly the
row-major strides of its shape (size-1 and size-0 dims counted as 1), else
return a contiguous clone with the same values."""

import random
import unittest

import torch

from sglang.srt.compilation import compiled_op
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(est_time=5, suite="stage-a-test-tpu-unit", chips=1)


def _reference(value):
    if not isinstance(value, torch.Tensor):
        return value
    strides, step = [], 1
    for size in reversed(value.shape):
        strides.append(step)
        step *= max(size, 1)
    if value.storage_offset() == 0 and value.stride() == tuple(reversed(strides)):
        return value
    return value.clone(memory_format=torch.contiguous_format)


def _cases(rng):
    yield torch.zeros(4, 8)
    yield torch.zeros(0, 3)
    yield torch.zeros(1, 5)
    yield torch.zeros(5, 1)
    yield torch.zeros(3, 4)[1:]  # offset
    yield torch.zeros(4, 3).t()  # transposed
    yield torch.zeros(1, 4).expand(3, 4)  # stride 0
    yield torch.zeros(4, 1, 6).as_strided((4, 1, 6), (6, 99, 1))  # odd size-1 stride
    yield torch.tensor(3.0)  # 0-d
    yield 7
    yield None
    for _ in range(300):
        dims = rng.randint(0, 4)
        shape = [rng.choice([0, 1, 1, 2, 3, 5]) for _ in range(dims)]
        base = (
            torch.randn(*[s + rng.randint(0, 2) for s in shape])
            if dims
            else torch.randn(())
        )
        if dims and rng.random() < 0.5:
            yield base[tuple(slice(0, s) for s in shape)]
        elif dims > 1 and rng.random() < 0.3:
            yield base.transpose(0, dims - 1)
        else:
            yield base


class TestCanonicalTensor(CustomTestCase):
    def test_matches_uncached_rule(self):
        rng = random.Random(7)
        for value in _cases(rng):
            got = compiled_op._canonical_tensor_cached(value)
            want = _reference(value)
            if isinstance(value, torch.Tensor):
                served = compiled_op._canonical_tensor(value)
                self.assertEqual(served is value, want is value)
            if not isinstance(value, torch.Tensor):
                self.assertIs(got, value)
                continue
            self.assertEqual(got is value, want is value, (value.shape, value.stride()))
            self.assertEqual(got.stride(), want.stride())
            self.assertEqual(got.storage_offset(), want.storage_offset())
            self.assertTrue(torch.equal(got, want))

    def test_unhashable_shape_takes_the_uncached_rule(self):
        original = compiled_op._contiguous_strides

        def unhashable(shape):
            raise TypeError("unhashable type: 'SymInt'")

        value = torch.zeros(3, 4)[1:]
        try:
            compiled_op._contiguous_strides = unhashable
            got = compiled_op._canonical_tensor_cached(value)
        finally:
            compiled_op._contiguous_strides = original
        self.assertTrue(got.is_contiguous() and got is not value)
        self.assertTrue(torch.equal(got, value))


if __name__ == "__main__":
    unittest.main()
