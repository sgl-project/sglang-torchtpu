"""An AbortReq that reaches the prefill transfer queue after the KV landed must not fail the transfer."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.managers.io_struct import AbortReq
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _req(rid: str, poll: KVPoll) -> SimpleNamespace:
    sender = MagicMock()
    sender.poll.return_value = poll
    return SimpleNamespace(rid=rid, disagg_kv_sender=sender)


class TestPrefillAbortAfterSuccess(unittest.TestCase):
    def _abort(self, reqs: list[SimpleNamespace], rid: str) -> None:
        scheduler = SimpleNamespace(disagg_prefill_transfer_queue=reqs)
        SchedulerDisaggregationPrefillMixin._abort_prefill_transfer(
            scheduler, AbortReq(rid=rid)
        )

    def test_finished_transfer_is_not_aborted(self) -> None:
        req = _req("r1", KVPoll.Success)
        self._abort([req], "r1")
        req.disagg_kv_sender.abort.assert_not_called()

    def test_inflight_transfer_is_aborted(self) -> None:
        req = _req("r1", KVPoll.Transferring)
        self._abort([req], "r1")
        req.disagg_kv_sender.abort.assert_called_once()

    def test_other_requests_untouched(self) -> None:
        done, inflight = _req("r1", KVPoll.Success), _req("r2", KVPoll.Transferring)
        self._abort([done, inflight], "r2")
        done.disagg_kv_sender.abort.assert_not_called()
        inflight.disagg_kv_sender.abort.assert_called_once()


if __name__ == "__main__":
    unittest.main()
