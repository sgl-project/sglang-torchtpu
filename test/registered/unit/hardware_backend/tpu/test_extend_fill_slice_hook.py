"""SGLANG_TPU_PREPARE_EXTEND_FILL_SLICE (hooks/extend_fill_slice.py): the AROUND
on schedule_batch.extend_fill_ids is registered only with the env, and gives the
same input ids (type, typecode, values) as the core seam with the env off, for
every prefix / extend_end / fill length relation, negative and out-of-range
prefixes included. Requests whose get_fill_ids is not the pinned upstream method,
and an unpinned upstream get_fill_ids, go through the original."""

import logging
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

maybe_stub_sgl_kernel()

import random  # noqa: E402
from array import array  # noqa: E402

from sglang.srt.managers import schedule_batch as sb  # noqa: E402
from sglang.srt.managers.schedule_batch import Req  # noqa: E402
from sglang.srt.plugins.hook_registry import HookType, _wrap_fn  # noqa: E402
from sglang_tpu import hooks as tpu_hooks  # noqa: E402
from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.hooks import extend_fill_slice as efs  # noqa: E402


def _req(fill, prefix, end, cls=Req):
    r = object.__new__(cls)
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


TARGET = "sglang.srt.managers.schedule_batch.extend_fill_ids"
SEAM = sb.extend_fill_ids


def _hooked():
    with tpu_envs.SGLANG_TPU_PREPARE_EXTEND_FILL_SLICE.override(True):
        ((target, hook, kind),) = efs.hook_specs()
    assert target == TARGET and kind is HookType.AROUND
    return _wrap_fn(SEAM, hook, kind)


class TestExtendFillSliceHook(unittest.TestCase):
    def setUp(self):
        efs._state.clear()

    def tearDown(self):
        efs._state.clear()

    def test_registered_only_with_env(self):
        self.assertFalse(tpu_envs.SGLANG_TPU_PREPARE_EXTEND_FILL_SLICE.get())
        self.assertEqual(efs.hook_specs(), [])
        with tpu_envs.SGLANG_TPU_PREPARE_EXTEND_FILL_SLICE.override(True):
            self.assertEqual(
                efs.hook_specs(),
                [(TARGET, efs.extend_fill_ids, HookType.AROUND)],
            )
        # Wired into the plugin's hook list (env off at import: nothing added).
        self.assertIn(efs.hook_specs, tpu_hooks.__dict__.values())
        self.assertNotIn(efs.extend_fill_ids, [h for _, h, _ in tpu_hooks.HOOKS])

    def test_target_resolves_to_the_core_seam(self):
        import pkgutil

        self.assertIs(pkgutil.resolve_name(TARGET), SEAM)

    def test_env_on_equals_env_off(self):
        hooked = _hooked()
        for seed in range(3):
            reqs = random_reqs(seed)
            want = SEAM(reqs)  # env off: no hook
            with self.assertLogs(efs.logger, logging.INFO) as cm:
                got = hooked(reqs)
            assert_same_lists(got, want)
            self.assertEqual(
                cm.output,
                [
                    "INFO:%s:[prepare_extend] site=extend_fill_slice used=True"
                    % efs.logger.name
                ],
            )
            efs._state.clear()

    def test_engagement_logged_once(self):
        hooked = _hooked()
        reqs = random_reqs(7, 50)
        with self.assertLogs(efs.logger, logging.INFO) as cm:
            hooked(reqs)
            hooked(reqs)
        self.assertEqual(len(cm.output), 1)

    def test_fast_path_and_overridden_get_fill_ids(self):
        """A non-negative prefix is one slice of the fill; a subclass that
        overrides get_fill_ids goes through it."""
        calls = []

        class Overriding(Req):
            def get_fill_ids(self):
                calls.append(1)
                return array("q", [9, 9])

        hooked = _hooked()
        r = _req(array("q", range(10)), 3, 8)
        c = _req(array("q", range(10)), 1, 8, cls=Overriding)
        self.assertEqual(hooked([r, c]), [array("q", [3, 4, 5, 6, 7]), array("q", [9])])
        self.assertEqual(calls, [1])

    def test_digest_mismatch_falls_back_to_original(self):
        called = []

        def original(reqs):
            called.append(reqs)
            return SEAM(reqs)

        reqs = random_reqs(3, 20)
        with (
            patch.object(efs, "PINNED_GET_FILL_IDS", "0" * 64),
            self.assertLogs(efs.logger, logging.WARNING) as cm,
        ):
            assert_same_lists(efs.extend_fill_ids(original, reqs), SEAM(reqs))
        self.assertEqual(called, [reqs])
        self.assertIn("used=False why=get_fill_ids", cm.output[0])
        self.assertIsNone(efs._state["fn"])

    def test_instance_override_goes_through_it(self):
        hooked = _hooked()
        r = _req(array("q", range(10)), 2, 8)
        r.get_fill_ids = lambda: array("i", [7, 7, 7, 7])
        got = hooked([r])
        assert_same_lists(got, [array("i", [7, 7])])

    def test_override_that_moves_prefix_reads_it_after_the_call(self):
        class Moving(Req):
            def get_fill_ids(self):
                self.prefix_len = 1
                return self.full_untruncated_fill_ids[: self.extend_end]

        hooked = _hooked()
        r = _req(array("q", range(10)), 4, 8, cls=Moving)
        want = [r.get_fill_ids()[r.prefix_len :]]
        r.prefix_len = 4
        assert_same_lists(hooked([r]), want)
        self.assertEqual(want, [array("q", range(1, 8))])

    def test_other_hook_on_get_fill_ids_goes_through_it(self):
        upstream = Req.__dict__["get_fill_ids"]
        hooked = _hooked()
        hooked([])  # pin the plain method first, as in serving
        calls = []

        def wrapped(self):
            calls.append(1)
            return upstream(self)[:-1]

        Req.get_fill_ids = wrapped
        try:
            reqs = random_reqs(11, 200)
            want = [r.get_fill_ids()[r.prefix_len :] for r in reqs]
            calls.clear()
            assert_same_lists(hooked(reqs), want)
            self.assertEqual(len(calls), len(reqs))
        finally:
            Req.get_fill_ids = upstream

    def test_plugin_hook_list_registers_with_env_in_a_fresh_process(self):
        code = (
            "from sglang.test.test_utils import maybe_stub_sgl_kernel\n"
            "maybe_stub_sgl_kernel()\n"
            "from sglang_tpu import hooks\n"
            "from sglang_tpu.hooks import extend_fill_slice as efs\n"
            "print(sum(1 for t, h, k in hooks.HOOKS if h is efs.extend_fill_ids"
            " and t == 'sglang.srt.managers.schedule_batch.extend_fill_ids'"
            " and k.name == 'AROUND'))\n"
        )
        for value, want in (("1", "1"), ("0", "0")):
            env = dict(os.environ, SGLANG_TPU_PREPARE_EXTEND_FILL_SLICE=value)
            out = subprocess.run(
                [sys.executable, "-c", code],
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=600,
                check=True,
            )
            self.assertEqual(out.stdout.strip().splitlines()[-1], want, out.stderr)

    def test_pinned_digest_matches_upstream(self):
        efs._state.clear()
        self.assertIs(efs._plain_get_fill_ids(), Req.__dict__["get_fill_ids"])


if __name__ == "__main__":
    unittest.main()
