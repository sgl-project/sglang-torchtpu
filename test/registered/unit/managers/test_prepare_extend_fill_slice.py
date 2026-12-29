"""CPU test: the extend_fill_ids seam in schedule_batch.

- With no plugin hook, extend_fill_ids(reqs) is exactly the inline expression
  prepare_for_extend used before the seam, ``[r.get_fill_ids()[r.prefix_len:]
  for r in reqs]`` (type, typecode, values), for every prefix / extend_end /
  fill length relation, negative and out-of-range prefixes included.
- prepare_for_extend resolves the module attribute at call time, so an AROUND
  hook applied through HookRegistry on
  ``sglang.srt.managers.schedule_batch.extend_fill_ids`` is the function it runs.
"""

import random
import unittest
from array import array
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers import schedule_batch as sb  # noqa: E402
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch  # noqa: E402
from sglang.srt.plugins.hook_registry import (  # noqa: E402
    HookRegistry,
    HookType,
    _propagate_patch,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

TARGET = "sglang.srt.managers.schedule_batch.extend_fill_ids"


def _req(fill, prefix, end):
    r = object.__new__(Req)
    r.full_untruncated_fill_ids = fill
    r.prefix_len = prefix
    r.extend_end = end
    return r


def random_reqs(seed=0, n=2000):
    """Real Req instances (only the three fields get_fill_ids / the seam read)."""
    rng = random.Random(seed)
    reqs = []
    for _ in range(n):
        size = rng.choice([0, 1, 5, 256, 1000, 2000])
        fill = array(
            rng.choice("iIqlQ"), (rng.randrange(0, 1 << 20) for _ in range(size))
        )
        end = rng.choice(
            [0, size, max(size - 1, 0), size + 5, rng.randrange(0, size + 1), -2]
        )
        if rng.random() < 0.05:
            end = None  # get_fill_ids()[:None]: the whole fill
        e = size if end is None else end
        prefix = rng.choice(
            [
                0,
                e,
                e + 3,
                size + 7,
                rng.randrange(0, max(e, 0) + 1),
                max(e - 1024, 0),
                -1,
                -rng.randrange(1, 7),
                -(size + 3),
            ]
        )
        reqs.append(_req(fill, prefix, end))
    return reqs


def assert_same_lists(got, want):
    assert type(got) is type(want) is list
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert type(g) is type(w)
        if isinstance(w, array):
            assert g.typecode == w.typecode
            assert g.tobytes() == w.tobytes()
        assert g == w


class _Seen(Exception):
    pass


class TestExtendFillIdsSeam(unittest.TestCase):
    def test_seam_without_hook_is_the_inline_expression(self):
        assert not hasattr(sb.extend_fill_ids, "__wrapped__")  # no hook applied
        reqs = random_reqs()
        inline = [r.get_fill_ids()[r.prefix_len :] for r in reqs]
        assert_same_lists(sb.extend_fill_ids(reqs), inline)
        assert sb.extend_fill_ids([]) == []

    def test_prepare_for_extend_resolves_the_seam_at_call_time(self):
        """An AROUND applied by HookRegistry (setattr on the module) is the callee."""
        original = sb.extend_fill_ids
        seen = []

        def around(orig, reqs):
            seen.append((orig, reqs))
            raise _Seen  # stop prepare_for_extend right after the seam

        try:
            # The registry's own patching step (setattr + stale-binding propagation),
            # without touching its global hook table.
            HookRegistry._apply_target(TARGET, [(HookType.AROUND, around, None)])
            wrapped = sb.extend_fill_ids
            assert wrapped is not original and wrapped.__wrapped__ is original
            reqs = [_req(array("q", [1, 2, 3]), 1, 3)]
            batch = object.__new__(ScheduleBatch)
            batch.reqs = reqs
            batch.forward_mode = None
            batch.is_dllm = lambda: False
            with patch.object(
                sb.current_platform, "get_batch_input_device", return_value="cpu"
            ):
                try:
                    batch.prepare_for_extend()
                except _Seen:
                    pass
                else:
                    raise AssertionError(
                        "prepare_for_extend did not call the hooked seam"
                    )
            assert seen == [(original, reqs)]
        finally:
            wrapped = sb.extend_fill_ids
            sb.extend_fill_ids = original
            if wrapped is not original:
                _propagate_patch(wrapped, original, sb)
        assert sb.extend_fill_ids is original


if __name__ == "__main__":
    unittest.main()
