"""padded_h2d keeps each upload's host source until an event after its copy passes."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import gc
import weakref
from unittest.mock import patch

import torch

from sglang_tpu.experimental.speculative import spec_utils


class _Event:
    def __init__(self):
        self.done = False

    def query(self):
        return self.done


def test_sources_live_until_their_copies_pass_in_issue_order():
    spec_utils._IN_FLIGHT.clear()
    events, sources = [], []
    zeros = torch.zeros

    def record(device):
        events.append(_Event())
        return events[-1]

    def tracked_zeros(*args, **kwargs):
        tensor = zeros(*args, **kwargs)
        sources.append(weakref.ref(tensor))
        return tensor

    with (
        patch.object(spec_utils, "_record_event", record),
        patch.object(spec_utils.torch, "zeros", tracked_zeros),
    ):
        uploaded = spec_utils.padded_h2d(torch.tensor([[1, 2]]), 4, "meta")
        spec_utils.padded_h2d(torch.tensor([[3, 4]]), 4, "meta")
        assert uploaded.shape == (4, 2) and uploaded.device.type == "meta"
        # A later copy passing first releases nothing: release is in issue order.
        events[1].done = True
        spec_utils.padded_h2d(torch.tensor([[5, 6]]), 4, "meta")
        gc.collect()
        assert all(source() is not None for source in sources)
        events[0].done = True
        spec_utils.padded_h2d(torch.tensor([[7, 8]]), 4, "meta")
        gc.collect()
        assert [source() is None for source in sources] == [True, True, False, False]
    spec_utils._IN_FLIGHT.clear()


def test_cpu_device_pads_and_holds_nothing():
    spec_utils._IN_FLIGHT.clear()
    out = spec_utils.padded_h2d(torch.tensor([[1, 2]]), 3, "cpu")
    assert torch.equal(out, torch.tensor([[1, 2], [0, 0], [0, 0]]))
    assert not spec_utils._IN_FLIGHT
