import unittest
from array import array

from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestRefreshFillIds(CustomTestCase):
    def make_req(self, n):
        return Req("r", "", array("q", range(n)), SamplingParams())

    def test_no_output_shares_the_prompt_buffer(self):
        req = self.make_req(300)
        req.refresh_fill_ids()
        self.assertIs(req.full_untruncated_fill_ids, req.origin_input_ids)
        req.refresh_fill_ids()
        self.assertIs(req.full_untruncated_fill_ids, req.origin_input_ids)

    def test_output_copies_and_leaves_the_prompt_alone(self):
        req = self.make_req(300)
        req.refresh_fill_ids()
        req.output_ids.extend([7, 8])
        req.refresh_fill_ids()
        self.assertIsNot(req.full_untruncated_fill_ids, req.origin_input_ids)
        self.assertEqual(len(req.origin_input_ids), 300)
        self.assertEqual(
            req.full_untruncated_fill_ids, array("q", range(300)) + array("q", [7, 8])
        )
        req.output_ids.append(9)
        req.refresh_fill_ids()
        self.assertEqual(req.full_untruncated_fill_ids[-3:], array("q", [7, 8, 9]))
        self.assertEqual(len(req.origin_input_ids), 300)

    def test_retraction_goes_back_to_the_prompt(self):
        req = self.make_req(300)
        req.output_ids.extend([7, 8])
        req.refresh_fill_ids()
        req.output_ids = array("q")  # what a retraction leaves
        req.refresh_fill_ids()
        self.assertIs(req.full_untruncated_fill_ids, req.origin_input_ids)


if __name__ == "__main__":
    unittest.main()
