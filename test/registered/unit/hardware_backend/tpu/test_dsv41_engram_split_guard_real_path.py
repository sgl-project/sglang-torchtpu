"""SGLANG_TPU_DSV41_ENGRAM_SPLIT_GUARD v1 through the REAL decode result path
(CPU): the real SchedulerBatchResultProcessor.process_batch_result_decode and
real Req objects, behind the real guard hooks. Collaborators that do not decide
which rows commit (metrics, beam coordinator, logprobs, allocator free groups)
are mocks; the retirer is a recording one that removes the request from the
scheduler's lists as RequestRetirer._leave_owner_list does.

Scenario (overlap): step N is launched and fails staging on this rank; the
run_batch hook marks it. The already launched step N+1 is in flight. Then the
results of N and N+1 are processed.

Asserted:
- the poisoned request's output_ids gain nothing from N or N+1;
- the stream sends never include it after the abort, and the abort carries a
  503 FINISH_ABORT with the explicit message, once;
- an unaffected request in another rank's (here: a separate healthy) batch
  still commits and streams its tokens (exactness for unaffected requests);
- no release with checkpoint=True and no radix-cache insert is attempted for it.

Not covered here (needs the Scheduler's event loop and a real allocator):
exactly-once freeing of N+1's over-allocated slots under the forward fence;
that is checked on TPU by the scheduler's idle memory check.
"""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.request_list import (
    KeyedReqList,
    ListKind,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import published_topology
from sglang_tpu.models.deepseek_v41 import engram_split_guard as g

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _Mode:
    def is_decode(self):
        return True

    def is_extend(self):
        return False

    def is_idle(self):
        return False


class _Spec:
    def is_none(self):
        return True

    def is_dflash(self):
        return False


class _Batch:
    def __init__(self, reqs, forward_iter):
        self.reqs = reqs
        self.forward_iter = forward_iter
        self.forward_mode = _Mode()
        self.spec_algorithm = _Spec()
        self.has_grammar = False
        self.return_logprob = False
        self.mixed_verify_batch = None
        self.decoding_reqs = None
        self.mamba_track_mask_cpu = None

    def batch_size(self):
        return len(self.reqs)


def _req(rid):
    sp = SamplingParams(max_new_tokens=64, temperature=0)
    sp.normalize(None)
    req = Req(
        rid=rid, origin_input_text="", origin_input_ids=[1, 2, 3], sampling_params=sp
    )
    req.output_ids = [10]
    return req


class _Scheduler:
    """The scheduler state the hooks and the processor read."""

    def __init__(self, reqs):
        self.running = list(reqs)
        self.waiting_queue = []
        self.chunked_req = None
        self._pending_chunked_abort_req = None
        self.gracefully_exit = False
        self.aborts = []
        self.releases = []
        sched = self

        class Retirer:
            def abort(
                self, req, *, reason=None, finished_reason=None, checkpoint=False
            ):
                sched.aborts.append((req.rid, reason, finished_reason, checkpoint))
                req.finished_reason = reason
                if req in sched.running:
                    sched.running.remove(req)

            def release(self, req, *, checkpoint, **kwargs):
                sched.releases.append((req.rid, checkpoint))
                if req in sched.running:
                    sched.running.remove(req)

        self.request_retirer = Retirer()

    def still_in_batch(self, req):
        return any(r is req for r in self.running)


def _processor(sched, streamed):
    def stream_output(reqs, *args, **kwargs):
        streamed.append([r.rid for r in reqs])

    return SchedulerBatchResultProcessor(
        is_generation=True,
        disaggregation_mode=None,
        model_config=SimpleNamespace(
            think_end_ids=None, self_opened_think_start_ids=None
        ),
        token_to_kv_pool_allocator=MagicMock(),
        tree_cache=MagicMock(),
        hisparse_coordinator=None,
        req_to_token_pool=None,
        kv_weight_version_tracker=None,
        decode_offload_manager=None,
        metrics_collector=MagicMock(),
        metrics_reporter=MagicMock(),
        draft_worker=None,
        model_worker=MagicMock(),
        logprob_result_processor=MagicMock(),
        output_streamer=SimpleNamespace(stream_output=stream_output),
        beam_coordinator=MagicMock(),
        request_retirer=sched.request_retirer,
        abort_request=lambda *a, **k: None,
        still_in_batch=sched.still_in_batch,
        prefill_launched_reqs=KeyedReqList(ListKind.PREFILL_LAUNCHED),
    )


def _result(tokens):
    return GenerationBatchResult(next_token_ids=torch.tensor(tokens, dtype=torch.long))


def test_poisoned_step_and_the_inflight_next_step_commit_and_stream_nothing():
    with published_topology():
        _scenario()


def _scenario():
    from sglang_tpu.hooks import engram_split_guard as hooks

    poisoned, healthy = _req("p"), _req("h")
    sched = _Scheduler([poisoned, healthy])
    streamed = []
    proc = _processor(sched, streamed)

    def process(scheduler, batch, result):
        proc.process_batch_result_decode(batch, result)

    g.register(None)
    g.take_step_failure()
    # Step N on this rank (the poisoned request) fails staging inside run_batch.
    batch_n = _Batch([poisoned], forward_iter=5)
    result_n = _result([111])

    def run_n(scheduler, batch):
        g.note_step_failure("StagingDeadlineError: late")
        return result_n

    hooks.guarded_run_batch(run_n, sched, batch_n)
    # The already launched next step N+1 for the same request.
    batch_n1 = _Batch([poisoned], forward_iter=6)
    result_n1 = _result([222])
    # A healthy step for an unaffected request.
    batch_h = _Batch([healthy], forward_iter=5)

    hooks.guarded_process_batch_result(process, sched, batch_n, result_n)
    hooks.guarded_process_batch_result(process, sched, batch_n1, result_n1)
    hooks.guarded_process_batch_result(process, sched, batch_h, _result([333]))

    # Nothing from N or N+1 for the poisoned request; the unaffected one commits.
    assert poisoned.output_ids == [10]
    assert healthy.output_ids == [10, 333]
    assert all("p" not in rids for rids in streamed)
    assert ["h"] in streamed
    # One explicit 503 abort, without checkpoint; never released with checkpoint=True.
    assert len(sched.aborts) == 1
    rid, reason, finished, checkpoint = sched.aborts[0]
    assert rid == "p" and checkpoint is False
    assert isinstance(reason, FINISH_ABORT) and reason.status_code == 503
    assert "no token from the step was kept" in reason.message
    assert finished["type"] == "abort"
    assert ("p", True) not in sched.releases
    assert poisoned.skip_radix_cache_insert is True


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
