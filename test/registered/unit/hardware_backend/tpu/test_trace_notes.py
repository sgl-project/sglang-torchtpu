"""Trace notes reach graphs bound without tracing (sglang_tpu.compilation.trace_notes)."""

import sys

import pytest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.compilation import trace_notes

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestTraceNotes(CustomTestCase):
    def setUp(self):
        self.seen = []
        trace_notes.register_replay("test.kind", self.seen.append)
        self.addCleanup(trace_notes._REPLAY.pop, "test.kind", None)

    def test_notes_of_one_trace_replay_as_recorded(self):
        """Only notes taken inside the trace are kept; the store writes them as
        JSON, so replay hands the handler the decoded payload (lists)."""
        self.assertFalse(trace_notes.record("test.kind", [0]))
        with trace_notes.collect() as notes:
            self.assertTrue(trace_notes.record("test.kind", [[2, 7], 6, None, 4]))
        self.assertFalse(trace_notes.record("test.kind", [3]))
        trace_notes.replay(tuple(notes))
        self.assertEqual(self.seen, [[[2, 7], 6, None, 4]])

    def test_an_unknown_kind_replays_nothing_and_raises(self):
        """A note without a handler must not be dropped: the check that reads it
        would pass on a graph bound without tracing."""
        notes = (("test.kind", "1"), ("test.unknown", "2"))
        self.assertEqual(trace_notes.missing_handlers(notes), ["test.unknown"])
        with self.assertRaises(RuntimeError) as caught:
            trace_notes.replay(notes)
        self.assertIn("test.unknown", str(caught.exception))
        self.assertEqual(self.seen, [])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
