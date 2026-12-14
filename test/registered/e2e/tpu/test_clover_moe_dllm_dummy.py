# SPDX-License-Identifier: Apache-2.0
"""End-to-end TPU smoke test for CloverMoeModelLM + CloverLowConfidence (dummy weights)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(est_time=180, suite="stage-a-test-tpu-unit", chips=1)


TINY_CLOVER_CONFIG = {
    "architectures": ["CloverMoeModelLM"],
    "model_type": "clover_moe",
    "vocab_size": 2048,
    "mask_token_id": 2000,
    "eos_token_id": 2001,
    "bos_token_id": 2002,
    "hidden_size": 256,
    "moe_intermediate_size": 128,
    "shared_expert_intermediate_size": 128,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "num_hidden_layers": 4,
    "full_attention_interval": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "attn_output_gate": True,
    "partial_rotary_factor": 0.25,
    "rope_theta": 10000.0,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "block_size": 32,
    "moe_block_coreset_top_p": 0.95,
    "denoising_config": {"algorithm": "low_confidence", "threshold": 0.95},
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": False,
    "max_position_embeddings": 4096,
    "torch_dtype": "bfloat16",
}

TINY_GENERATION_CONFIG = {
    "eos_token_id": [2001, 2003],
    "pad_token_id": 2001,
    "dllm_length_penalty": 2.0,
    "dllm_length_penalty_start": 8,
    "dllm_length_penalty_window": 16,
    "dllm_think_end_bias": 2.0,
    "dllm_think_end_start": 4,
    "dllm_think_end_window": 16,
    "dllm_think_end_token_id": 2004,
}

_WORKER_SCRIPT = textwrap.dedent(
    """
    import os
    import sys

    os.environ["SGLANG_TPU_CHECK_RECOMPILATION"] = "1"

    import sglang as sgl
    from sglang.test.recompilation_gate import extract_recompilation_states

    model_dir = sys.argv[1]
    vocab_size = 2048
    mask_token_id = 2000
    eos_token_ids = {2001, 2003}

    engine = sgl.Engine(
        model_path=model_dir,
        device="tpu",
        dtype="bfloat16",
        load_format="dummy",
        dllm_algorithm="CloverLowConfidence",
        enable_torch_compile=True,
        torch_compile_max_bs=4,
        tp_size=1,
        ep_size=1,
        skip_tokenizer_init=True,
        mem_fraction_static=0.25,
        max_running_requests=4,
        context_length=512,
    )
    try:
        prompt_ids = [11, 23, 37, 41, 53, 67, 79, 83, 97]

        # 1. Multi-block greedy generation (bs=1, 2 full 32-token blocks)
        out_full = engine.generate(
            input_ids=[prompt_ids],
            sampling_params={
                "temperature": 0.0,
                "max_new_tokens": 64,
                "ignore_eos": True,
            },
        )
        res_full = out_full[0] if isinstance(out_full, list) else out_full
        ids_full = res_full.get("output_ids") or res_full["token_ids"]
        assert len(ids_full) == 64, f"Expected 64 tokens, got {len(ids_full)}"
        assert mask_token_id not in ids_full, "Unresolved mask token in output!"
        assert all(0 <= t < vocab_size for t in ids_full), "Out-of-range token ID!"
        # Greedy must not depend on the request ID, even across exact logit ties.
        out_again = engine.generate(
            input_ids=[prompt_ids],
            sampling_params={
                "temperature": 0.0,
                "max_new_tokens": 64,
                "ignore_eos": True,
            },
        )
        res_again = out_again[0] if isinstance(out_again, list) else out_again
        ids_again = res_again.get("output_ids") or res_again["token_ids"]
        assert ids_again == ids_full, "Greedy output changed between requests"

        # 2. Mid-block max_new_tokens truncation + Clover penalties + multi-unmask threshold
        out_pen = engine.generate(
            input_ids=[prompt_ids],
            sampling_params={
                "temperature": 0.0,
                "max_new_tokens": 45,
                "ignore_eos": True,
                "presence_penalty": 0.9,
                "frequency_penalty": 0.2,
                "repetition_penalty": 1.05,
                "custom_params": {
                    "threshold": 0.5,
                    "dllm_length_penalty": 2.0,
                    "dllm_length_penalty_start": 8,
                    "dllm_length_penalty_window": 16,
                    "dllm_think_end_bias": 2.0,
                    "dllm_think_end_start": 4,
                    "dllm_think_end_window": 16,
                    "dllm_think_end_token_id": 2004,
                },
            },
        )
        res_pen = out_pen[0] if isinstance(out_pen, list) else out_pen
        ids_pen = res_pen.get("output_ids") or res_pen["token_ids"]
        assert len(ids_pen) == 45, f"Expected 45 tokens, got {len(ids_pen)}"
        assert mask_token_id not in ids_pen, "Unresolved mask token in output!"
        assert all(0 <= t < vocab_size for t in ids_pen), "Out-of-range token ID!"

        # 3. EOS lands mid-block: positions 6 and later get a large EOS boost.
        out_eos = engine.generate(
            input_ids=[prompt_ids],
            sampling_params={
                "temperature": 0.0,
                "max_new_tokens": 64,
                "custom_params": {
                    "dllm_length_penalty": 100.0,
                    "dllm_length_penalty_start": 5,
                    "dllm_length_penalty_window": 1,
                },
            },
        )
        res_eos = out_eos[0] if isinstance(out_eos, list) else out_eos
        ids_eos = res_eos.get("output_ids", res_eos.get("token_ids"))
        finish = res_eos["meta_info"]["finish_reason"]
        assert finish["type"] == "stop", f"Expected an EOS stop, got {finish}"
        assert finish["matched"] in eos_token_ids, f"Expected an EOS stop, got {finish}"
        assert len(ids_eos) <= 6, f"Expected EOS by position 6, got {ids_eos}"
        assert mask_token_id not in ids_eos, "Unresolved mask token in output!"

        # 4. bs=3 pads to bucket bs=4 (pad_t=128, real_q=96) and matches bs=1.
        out_bs3 = engine.generate(
            input_ids=[prompt_ids, prompt_ids[:6], prompt_ids[2:]],
            sampling_params={
                "temperature": 0.0,
                "max_new_tokens": 64,
                "ignore_eos": True,
            },
        )
        assert isinstance(out_bs3, list) and len(out_bs3) == 3
        for idx, res in enumerate(out_bs3):
            ids = res.get("output_ids") or res["token_ids"]
            assert len(ids) == 64, f"Req {idx}: expected 64 tokens, got {len(ids)}"
            assert mask_token_id not in ids, f"Req {idx}: unresolved mask token!"
            assert all(0 <= t < vocab_size for t in ids), f"Req {idx}: invalid token!"
        ids_bs3_0 = out_bs3[0].get("output_ids") or out_bs3[0]["token_ids"]
        assert ids_bs3_0 == ids_full, (
            f"Batched bs=3 diverged from solo bs=1:\\nbs=3: {ids_bs3_0}\\nbs=1: {ids_full}"
        )

        # 5. New prompt lengths and batch sizes neither compile nor load a
        # program at serving time.
        recomp_states = extract_recompilation_states(
            engine.get_server_info()["internal_states"]
        )
        for rank_idx, state in enumerate(recomp_states):
            assert state["tpu_serving_compiles"] == 0, (
                f"Rank {rank_idx} compiled at serving time: {state}"
            )
            assert state["tpu_serving_cache_loads"] == 0, (
                f"Rank {rank_idx} loaded a program at serving time: {state}"
            )
        print("CLOVER DUMMY TPU SMOKE PASS", flush=True)
    finally:
        engine.shutdown()
    """
)


class TestCloverMoeDllmDummyTpu(CustomTestCase):
    def test_clover_moe_dllm_dummy_e2e(self):
        with tempfile.TemporaryDirectory() as model_dir:
            root = Path(model_dir)
            (root / "config.json").write_text(json.dumps(TINY_CLOVER_CONFIG, indent=2))
            (root / "generation_config.json").write_text(
                json.dumps(TINY_GENERATION_CONFIG, indent=2)
            )
            env = dict(os.environ)
            env.setdefault("SGLANG_PLATFORM", "tpu")
            env["SGLANG_TPU_CHECK_RECOMPILATION"] = "1"
            for k in (
                "TORCH_TPU_TOPOLOGY",
                "TORCH_TPU_SLICEBUILDER_ADDRESSES",
                "WORLD_SIZE",
            ):
                env.pop(k, None)
            proc = subprocess.run(
                [sys.executable, "-c", _WORKER_SCRIPT, model_dir],
                env=env,
                capture_output=True,
                text=True,
                timeout=480,
            )
            if proc.returncode != 0:
                self.fail(
                    f"Clover dummy TPU smoke failed (rc={proc.returncode}):\n"
                    f"STDOUT:\n{proc.stdout[-4000:]}\n"
                    f"STDERR:\n{proc.stderr[-4000:]}"
                )
            self.assertIn("CLOVER DUMMY TPU SMOKE PASS", proc.stdout)


if __name__ == "__main__":
    unittest.main()
