# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Euclidean slot modulo in batched_rpa_pcp pipeline staging."""

import importlib.util
import unittest

from sglang.test.ci.ci_register import register_cpu_ci, register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
register_tpu_ci(est_time=15, suite="stage-a-test-tpu-unit", chips=1)


@unittest.skipUnless(importlib.util.find_spec("jax"), "requires JAX")
class TestBatchedRpaPcpSlotModulo(CustomTestCase):
    def test_rem_is_euclidean_for_negative_traced_steps(self):
        import jax
        import jax.numpy as jnp

        from sglang_tpu.attention.pallas.batched_rpa_pcp import pipeline

        for n in (2, 3):
            for val in (-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5):
                py_mod = pipeline._rem(val, n)
                jax_mod = int(
                    jax.jit(lambda x, m=n: pipeline._rem(x, m))(jnp.int32(val))
                )
                self.assertEqual(py_mod, val % n)
                self.assertEqual(jax_mod, val % n)
                self.assertGreaterEqual(jax_mod, 0)
                self.assertLess(jax_mod, n)

    def test_manual_triple_buffer_never_passes_negative_slot(self):
        import jax
        import jax.numpy as jnp
        from jax._src.state import discharge as state_discharge

        from sglang_tpu.attention.pallas.batched_rpa_pcp import configs, pipeline

        class _SlotRecorderRef:
            def __init__(self, ok_ref, bound: int):
                self.ok_ref = ok_ref
                self.bound = bound

            def _record(self, slot):
                slot_arr = jnp.asarray(slot, dtype=jnp.int32)
                self.ok_ref[...] = (
                    self.ok_ref[...] & (slot_arr >= 0) & (slot_arr < self.bound)
                )

            def copy_in(self, step, slot, total_steps):
                del step, total_steps
                self._record(slot)

            def wait_in(self, step, slot, total_steps):
                del step, total_steps
                self._record(slot)

            def copy_out(self, step, slot, total_steps):
                del step, total_steps
                self._record(slot)

            def wait_out(self, step, slot, total_steps):
                del step, total_steps
                self._record(slot)

        @jax.jit
        def check_all_slots_in_bounds(total_steps):
            @state_discharge.run_state
            def _run(refs):
                ok_ref, steps_ref = refs
                total = steps_ref[...]
                q_ref = _SlotRecorderRef(ok_ref, configs.NUM_INPUT_SLOTS)
                kv_ref = _SlotRecorderRef(ok_ref, configs.NUM_INPUT_SLOTS)
                o_ref = _SlotRecorderRef(ok_ref, configs.NUM_OUTPUT_SLOTS)
                lse_ref = _SlotRecorderRef(ok_ref, configs.NUM_OUTPUT_SLOTS)

                def body(
                    step,
                    comp_slot,
                    total_s,
                    *,
                    out_slot,
                    start_next_fetch,
                    start_kv_writeback,
                ):
                    del step, total_s
                    q_ref._record(comp_slot)
                    o_ref._record(out_slot)
                    start_kv_writeback()
                    start_next_fetch()

                pipeline.run_manual_triple_buffer(
                    total, body, q_ref, o_ref, kv_ref, lse_bref=lse_ref
                )

            ok_out, _ = _run((jnp.bool_(True), total_steps))
            return ok_out

        for total_steps in (0, 1, 2, 4):
            with self.subTest(total_steps=total_steps):
                self.assertTrue(bool(check_all_slots_in_bounds(jnp.int32(total_steps))))


if __name__ == "__main__":
    unittest.main()
