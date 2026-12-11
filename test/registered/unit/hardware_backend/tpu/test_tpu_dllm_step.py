# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for TPU dLLM denoising step parity and hooks."""

from __future__ import annotations

import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.dllm.algorithm.joint_threshold import JointThreshold
from sglang.srt.dllm.algorithm.low_confidence import LowConfidence
from sglang.srt.dllm.config import DllmConfig
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.dllm_step import (
    _argmax_and_confidence_device,
    step_joint_threshold_tpu,
    step_low_confidence_tpu,
)
from sglang_tpu.hooks.dllm import hook_specs as dllm_hook_specs
from sglang_tpu.hooks.dllm import joint_threshold_step, low_confidence_step

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_config(
    algorithm: str,
    *,
    block_size: int = 8,
    mask_id: int = 99,
    algorithm_config: dict | None = None,
    fdfo: bool = False,
) -> DllmConfig:
    return DllmConfig(
        algorithm=algorithm,
        algorithm_config=algorithm_config or {},
        block_size=block_size,
        mask_id=mask_id,
        max_running_requests=4,
        first_done_first_out_mode=fdfo,
    )


def _pad_logits_with_poison(logits: torch.Tensor, pad_rows: int) -> torch.Tensor:
    if pad_rows <= logits.shape[0]:
        return logits
    poison = torch.full(
        (pad_rows - logits.shape[0], logits.shape[1]),
        float("nan"),
        dtype=logits.dtype,
    )
    return torch.cat([logits, poison], dim=0)


class TestTpuDllmStepParity(CustomTestCase):
    def test_argmax_and_confidence_matches_softmax_gather(self):
        torch.manual_seed(0)
        logits = torch.randn(24, 257, dtype=torch.float32) * 3.0
        # Include an exact tie to verify tie-breaking matches torch.argmax.
        logits[3, 17] = 50.0
        logits[3, 42] = 50.0

        x, p = _argmax_and_confidence_device(logits)
        ref_x = torch.argmax(logits, dim=-1)
        ref_p = torch.gather(
            torch.softmax(logits, dim=-1), dim=-1, index=ref_x.unsqueeze(-1)
        ).squeeze(-1)

        self.assertTrue(torch.equal(x, ref_x))
        self.assertTrue(torch.allclose(p, ref_p, atol=1e-6, rtol=1e-6))

    def test_low_confidence_parity_padded_and_prompt_mask(self):
        torch.manual_seed(7)
        cfg = _make_config(
            "LowConfidence",
            block_size=8,
            mask_id=99,
            algorithm_config={"threshold": 0.6},
        )
        algo = LowConfidence(cfg)

        ids_init = torch.tensor(
            [
                10,
                99,
                99,
                99,
                99,
                99,
                99,
                99,  # row 0: 1 prompt + 7 masks
                99,
                12,
                13,
                99,
                99,
                99,
                99,
                99,  # row 1: literal mask at pos 0
                20,
                21,
                22,
                23,
                24,
                25,
                26,
                27,  # row 2: already done
            ],
            dtype=torch.int64,
        )
        prompt_mask = torch.tensor(
            [
                [True, False, False, False, False, False, False, False],
                [True, True, True, False, False, False, False, False],
                [True] * 8,
            ],
            dtype=torch.bool,
        )

        fb_ref = SimpleNamespace(
            batch_size=3,
            input_ids=ids_init.clone(),
            dllm_prompt_mask=prompt_mask.clone(),
        )
        fb_tpu = SimpleNamespace(
            batch_size=3,
            input_ids=ids_init.clone(),
            dllm_prompt_mask=prompt_mask.clone(),
        )

        for step_idx in range(10):
            logits = torch.randn(24, 64, dtype=torch.float32) * (1.0 + 0.5 * step_idx)
            padded = _pad_logits_with_poison(logits, pad_rows=32)

            done_ref = algo.step(fb_ref, logits, [None] * 3)
            done_tpu = step_low_confidence_tpu(algo, fb_tpu, padded, [None] * 3)

            self.assertEqual(done_tpu, done_ref)
            self.assertTrue(torch.equal(fb_tpu.input_ids, fb_ref.input_ids))
            if all(done_ref):
                break

    def test_joint_threshold_parity_per_row_and_shared_and_penalty(self):
        for vectorized in (False, True):
            for penalty_lambda in (0.0, 0.35):
                with self.subTest(vectorized=vectorized, penalty_lambda=penalty_lambda):
                    torch.manual_seed(11 + int(vectorized) + int(penalty_lambda > 0))
                    cfg = _make_config(
                        "JointThreshold",
                        block_size=8,
                        mask_id=99,
                        algorithm_config={
                            "threshold": 0.5,
                            "edit_threshold": 0.4,
                            "max_post_edit_steps": 3,
                            "penalty_lambda": penalty_lambda,
                            "vectorized_decoding": vectorized,
                        },
                    )
                    algo = JointThreshold(cfg)

                    ids_init = torch.tensor(
                        [
                            5,
                            6,
                            99,
                            99,
                            99,
                            99,
                            99,
                            99,
                            99,
                            7,
                            8,
                            99,
                            99,
                            99,
                            99,
                            99,
                            1,
                            2,
                            3,
                            4,
                            5,
                            6,
                            99,
                            99,
                        ],
                        dtype=torch.int64,
                    )
                    prompt_mask = torch.tensor(
                        [
                            [True, True, False, False, False, False, False, False],
                            [True, True, True, False, False, False, False, False],
                            [True, True, True, True, True, True, False, False],
                        ],
                        dtype=torch.bool,
                    )

                    fb_ref = SimpleNamespace(
                        batch_size=3,
                        input_ids=ids_init.clone(),
                        dllm_prompt_mask=prompt_mask.clone(),
                    )
                    fb_tpu = SimpleNamespace(
                        batch_size=3,
                        input_ids=ids_init.clone(),
                        dllm_prompt_mask=prompt_mask.clone(),
                    )

                    states_ref = algo.init_step_state(fb_ref)
                    states_tpu = copy.deepcopy(states_ref)

                    for step_idx in range(16):
                        logits = torch.randn(24, 128, dtype=torch.float32) * (
                            1.5 + 0.3 * step_idx
                        )
                        padded = _pad_logits_with_poison(logits.clone(), pad_rows=32)

                        done_ref = algo.step(fb_ref, logits.clone(), states_ref)
                        done_tpu = step_joint_threshold_tpu(
                            algo, fb_tpu, padded, states_tpu
                        )

                        self.assertEqual(done_tpu, done_ref)
                        self.assertTrue(torch.equal(fb_tpu.input_ids, fb_ref.input_ids))
                        if all(done_ref):
                            break

    def test_hooks_delegate_on_cpu_and_register_both_targets(self):
        targets = {target for target, _, _ in dllm_hook_specs()}
        self.assertEqual(
            targets,
            {
                "sglang.srt.dllm.algorithm.low_confidence.LowConfidence.step",
                "sglang.srt.dllm.algorithm.joint_threshold.JointThreshold.step",
            },
        )
        sentinel = [True]

        def orig(*args):
            return sentinel

        cpu_logits = torch.zeros(8, 16)
        self.assertIs(low_confidence_step(orig, None, None, cpu_logits, []), sentinel)
        self.assertIs(joint_threshold_step(orig, None, None, cpu_logits, []), sentinel)

        fake_tpu_logits = SimpleNamespace(device=SimpleNamespace(type="tpu"))
        with patch(
            "sglang_tpu.dllm_step.step_low_confidence_tpu", return_value=[False]
        ) as mock_lc:
            self.assertEqual(
                low_confidence_step(orig, "a", "b", fake_tpu_logits, []), [False]
            )
            mock_lc.assert_called_once_with("a", "b", fake_tpu_logits, [])
        with patch(
            "sglang_tpu.dllm_step.step_joint_threshold_tpu", return_value=[True]
        ) as mock_jt:
            self.assertEqual(
                joint_threshold_step(orig, "a", "b", fake_tpu_logits, []), [True]
            )
            mock_jt.assert_called_once_with("a", "b", fake_tpu_logits, [])


if __name__ == "__main__":
    unittest.main()
