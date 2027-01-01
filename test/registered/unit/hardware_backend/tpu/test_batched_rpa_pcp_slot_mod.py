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


@unittest.skipUnless(importlib.util.find_spec("jax"), "requires JAX")
class TestBatchedRpaPcpFloat32Softmax(CustomTestCase):
    def test_float32_softmax_state_avoids_bf16_logit_and_l_rounding(self):
        import jax.numpy as jnp

        from sglang_tpu.attention.pallas.batched_rpa_pcp import (
            configs,
            flash_attention,
            wrapper,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with tpu_info_for_cpu_export():
            model = configs.ModelConfigs(
                num_q_heads=8,
                num_kv_heads=1,
                head_dim=128,
                mask_value=float("-inf"),
                sm_scale=1.0,
            )
            serve = configs.ServingConfigs(
                num_seqs=1,
                num_page_indices=256,
                total_q_tokens=16,
                dtype_q=jnp.bfloat16,
                dtype_kv=jnp.bfloat16,
                dtype_out=jnp.bfloat16,
                page_size=256,
                kv_layout=configs.KVLayout.HEAD_ALONG_SUBLANE,
                float32_softmax_state=True,
            )
            block = configs.BlockSizes(bq_sz=16, bq_c_sz=16, bkv_sz=256, batch_size=1)
            cfgs = configs.RpaConfigs(
                model=model,
                serve=serve,
                block=block,
                mode=configs.RpaCase.MIXED,
                vmem_limit_bytes=67108864,
            )
            self.assertEqual(cfgs.softmax_state_dtype, jnp.float32)

            calc = wrapper.CPBlockSizeCalculator(model, serve, 67108864)
            rows = model.num_kv_heads * 16 * cfgs.aligned_num_q_heads_per_kv_head
            expected_bytes = rows * 128 * 4 + rows * 128 * 4 + rows * 128 * 4
            self.assertEqual(calc.softmax_state_bytes(16), expected_bytes)

            # Sum of exact bf16 terms (0.5 * 100.0 + 0.125 * 1.0 = 50.125) is not
            # representable in bf16 (which rounds to 50.0 at ULP=0.25); with
            # float32_softmax_state, m and l stay exact in float32 without
            # bf16 rounding or losing small updates onto l_prev = 65536.0.
            q = (
                jnp.zeros((1, 1, 16 * 128, 128), dtype=jnp.bfloat16)
                .at[:, :, :, 0]
                .set(0.5)
                .at[:, :, :, 1]
                .set(0.125)
            )
            k = (
                jnp.zeros((1, 1, 256, 128), dtype=jnp.bfloat16)
                .at[:, :, :, 0]
                .set(100.0)
                .at[:, :, :, 1]
                .set(1.0)
            )
            v = jnp.ones((1, 1, 256, 128), dtype=jnp.bfloat16)
            m_prev = jnp.full((1, 16 * 128, 128), 50.125, dtype=jnp.float32)
            l_prev = jnp.full((1, 16 * 128, 128), 65536.0, dtype=jnp.float32)
            o_prev = jnp.zeros((1, 16 * 128, 128), dtype=jnp.float32)
            is_last_k = jnp.zeros((1, 1), dtype=jnp.int32)
            mask = [jnp.ones((1, 16 * 128, 256), dtype=bool)]

            p, alpha_list, m_next, l_next, m_carry, l_carry = (
                flash_attention.flash_attention_qk_softmax(
                    jnp.int32(0),
                    q,
                    k,
                    m_prev,
                    l_prev,
                    is_last_k,
                    custom_mask=mask,
                    cfgs=cfgs,
                    bq_start=0,
                )
            )
            self.assertEqual(m_next.dtype, jnp.float32)
            self.assertEqual(m_carry.dtype, jnp.float32)
            self.assertEqual(l_next.dtype, jnp.float32)
            self.assertEqual(l_carry.dtype, jnp.float32)
            self.assertTrue(bool(jnp.all(m_next == 50.125)))
            self.assertTrue(bool(jnp.all(l_next == 65536.0 + 256.0)))

            o_next, o_carry = flash_attention.flash_attention_pv(
                p,
                v,
                alpha_list,
                o_prev,
                jnp.int32(0),
                is_last_k,
                cfgs=cfgs,
            )
            self.assertEqual(o_next.dtype, jnp.float32)
            self.assertEqual(o_carry.dtype, jnp.float32)


if __name__ == "__main__":
    unittest.main()
