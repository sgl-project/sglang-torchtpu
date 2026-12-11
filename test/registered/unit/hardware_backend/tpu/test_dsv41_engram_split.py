"""engram_split: where the DSV4.1 target forward splits at its host Engram layer,
and the configurations the split forward refuses."""

import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.models.deepseek_v41 import engram_split

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

# The DSV4.1-Flash checkpoint: Engram layers [1, 14], DSpark aux [37, 38, 39].
_CHECKPOINT = dict(
    engram_layer_ids=[1, 14],
    num_layers=40,
    dspark_layers=[37, 38, 39],
)


class TestPlanSplit(unittest.TestCase):
    def test_first_splits_at_the_host_layer(self):
        plan = engram_split.plan_split(hbm_hash_indices=(0,), **_CHECKPOINT)
        self.assertEqual(plan.split_layer, 14)
        self.assertEqual(plan.host_hash_index, 1)
        self.assertEqual(plan.head_hash_indices, (0,))
        self.assertEqual(plan.head_layers, range(0, 14))
        self.assertEqual(plan.tail_layers, range(14, 40))

    def test_refuses_no_or_two_host_layers(self):
        for hbm in ((0, 1), ()):
            with (
                self.subTest(hbm=hbm),
                self.assertRaisesRegex(ValueError, "exactly one host-packed"),
            ):
                engram_split.plan_split(hbm_hash_indices=hbm, **_CHECKPOINT)

    def test_refuses_a_host_layer_in_the_head(self):
        # HBM serves Layer 14 only: Layer 1 would be a host layer in the head.
        with self.assertRaisesRegex(ValueError, "is not inside|exactly one"):
            engram_split.plan_split(
                engram_layer_ids=[0, 14],
                hbm_hash_indices=(1,),
                num_layers=40,
            )

    def test_refuses_aux_capture_in_the_head(self):
        with self.assertRaisesRegex(ValueError, "DSpark capture layers \\[3\\]"):
            engram_split.plan_split(
                engram_layer_ids=[1, 14],
                hbm_hash_indices=(0,),
                num_layers=40,
                dspark_layers=[3, 38],
            )

    def test_refuses_a_decoder_tail_before_the_split(self):
        with self.assertRaisesRegex(ValueError, "decoder replay tail"):
            engram_split.plan_split(
                hbm_hash_indices=(0,), late_layer_start=9, **_CHECKPOINT
            )
        plan = engram_split.plan_split(
            hbm_hash_indices=(0,), late_layer_start=21, **_CHECKPOINT
        )
        self.assertEqual(plan.split_layer, 14)

    def test_a_decoder_tail_at_the_split_layer_is_accepted(self):
        # The boundary: the replay tail starts at the first tail layer, so the
        # head (layers [0, 14)) still carries every row.
        plan = engram_split.plan_split(
            hbm_hash_indices=(0,), late_layer_start=14, **_CHECKPOINT
        )
        self.assertEqual(plan.split_layer, 14)
        with self.assertRaisesRegex(ValueError, "decoder replay tail"):
            engram_split.plan_split(
                hbm_hash_indices=(0,), late_layer_start=13, **_CHECKPOINT
            )


class TestCheckSupported(unittest.TestCase):
    _OK = dict(
        hbm_mode="first",
        device_history=False,
        pp_size=1,
        enable_two_batch_overlap=False,
        cp_size=1,
    )

    def test_b_recipe_is_supported(self):
        engram_split.check_supported(**self._OK)

    def test_each_refusal_names_its_reason(self):
        cases = {
            "ENGRAM_HBM='off'": dict(hbm_mode="off"),
            "ENGRAM_HBM='all'": dict(hbm_mode="all"),
            "DEVICE_HISTORY=1": dict(device_history=True),
            "pipeline parallel": dict(pp_size=2),
            "two-batch overlap": dict(enable_two_batch_overlap=True),
            "context parallel": dict(cp_size=2),
        }
        for reason, change in cases.items():
            with (
                self.subTest(reason=reason),
                self.assertRaisesRegex(ValueError, reason),
            ):
                engram_split.check_supported(**{**self._OK, **change})


if __name__ == "__main__":
    unittest.main()
