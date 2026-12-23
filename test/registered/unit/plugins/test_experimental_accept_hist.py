"""CPU contract of the chain spec worker's per-position accept histogram log."""

import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.experimental.speculative.accept_hist import AcceptHistogram

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestAcceptHistogram(CustomTestCase):
    def test_conditional_rates_per_position(self):
        hist = AcceptHistogram(interval=1000)
        # width 4 (3 drafts): 4 requests accepted 0, 1, 3, 3 drafts.
        hist.add([0, 1, 3, 3], width=4)
        hist.add([2], width=1)  # no drafts: not counted
        text = hist.summary()
        self.assertIn("width 4: n=4", text)
        self.assertIn("accept_len=2.750", text)
        # p1 = 3/4 reached 1; p2 = 2/3; p3 = 2/2.
        self.assertIn("p(k|k-1)=[0.750 0.667 1.000]", text)
        self.assertIn("hist=[1,1,0,2]", text)
        self.assertNotIn("width 1", text)


if __name__ == "__main__":
    unittest.main()
