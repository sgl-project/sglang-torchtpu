# SPDX-License-Identifier: Apache-2.0
"""End-to-end TPU smoke test for LLaDA2MoeModelLM (JointThreshold & LowConfidence, dummy weights)."""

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

register_tpu_ci(est_time=240, suite="stage-a-test-tpu-unit", chips=1)


TINY_LLADA2_CONFIG_PY = textwrap.dedent(
    '''\
    """Minimal LLaDA2MoeConfig for offline dummy-weight TPU E2E tests."""

    from transformers.configuration_utils import PretrainedConfig


    class LLaDA2MoeConfig(PretrainedConfig):
        model_type = "llada2_moe"

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
    '''
)

TINY_LLADA2_CONFIG = {
    "architectures": ["LLaDA2MoeModelLM"],
    "auto_map": {
        "AutoConfig": "configuration_llada2_moe.LLaDA2MoeConfig",
    },
    "model_type": "llada2_moe",
    "vocab_size": 157184,
    "pad_token_id": 156892,
    "eos_token_id": 156892,
    "hidden_size": 512,
    "intermediate_size": 1024,
    "moe_intermediate_size": 256,
    "num_hidden_layers": 4,
    "first_k_dense_replace": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 128,
    "partial_rotary_factor": 0.5,
    "rotary_dim": 64,
    "rope_theta": 600000.0,
    "rope_scaling": None,
    "num_experts": 16,
    "num_experts_per_tok": 4,
    "num_shared_experts": 1,
    "n_group": 4,
    "topk_group": 2,
    "routed_scaling_factor": 2.5,
    "norm_topk_prob": True,
    "score_function": "sigmoid",
    "moe_router_enable_expert_bias": True,
    "router_dtype": "fp32",
    "hidden_act": "silu",
    "use_bias": False,
    "use_qkv_bias": False,
    "use_qk_norm": True,
    "rms_norm_eps": 1e-6,
    "embedding_dropout": 0.0,
    "attention_dropout": 0.0,
    "output_dropout": 0.0,
    "tie_word_embeddings": False,
    "max_position_embeddings": 2048,
    "torch_dtype": "bfloat16",
}

_WORKER_SCRIPT = textwrap.dedent(
    """
    import os
    import sys

    os.environ["SGLANG_TPU_CHECK_RECOMPILATION"] = "1"
    os.environ["SGLANG_IS_IN_CI"] = "true"

    import sglang as sgl
    from sglang.test.recompilation_gate import extract_recompilation_states

    model_dir = sys.argv[1]
    algo = sys.argv[2]
    use_fdfo = sys.argv[3] == "1"
    vocab_size = 157184
    mask_token_id = 156895

    engine = sgl.Engine(
        model_path=model_dir,
        device="tpu",
        dtype="bfloat16",
        load_format="dummy",
        trust_remote_code=True,
        dllm_algorithm=algo,
        dllm_fdfo=use_fdfo,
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
        prompt_short = [11, 23, 37, 41, 53, 67, 79, 83, 97]
        # >32 tokens so it spans a full prefill block + partial denoising block.
        prompt_long = [100 + i for i in range(40)]
        # Contains a literal mask token in the committed prompt.
        prompt_literal_mask = [15, 25, mask_token_id, 35, 45, 55]

        sp = {"temperature": 0.0, "max_new_tokens": 64, "ignore_eos": True}

        # 1. Solo greedy runs + determinism check.
        solo_outputs = []
        for p in (prompt_short, prompt_long, prompt_literal_mask):
            out = engine.generate(input_ids=[p], sampling_params=sp)
            res = out[0] if isinstance(out, list) else out
            ids = res.get("output_ids") or res["token_ids"]
            assert len(ids) == 64, f"Expected 64 tokens, got {len(ids)}"
            assert mask_token_id not in ids, "Unresolved mask token in output!"
            assert all(0 <= t < vocab_size for t in ids), "Out-of-range token ID!"
            solo_outputs.append(ids)

        out_repeat = engine.generate(input_ids=[prompt_short], sampling_params=sp)
        res_repeat = out_repeat[0] if isinstance(out_repeat, list) else out_repeat
        ids_repeat = res_repeat.get("output_ids") or res_repeat["token_ids"]
        assert ids_repeat == solo_outputs[0], "Greedy output is not deterministic!"

        # 2. Mixed-length bs=3 batch (pads to bucket bs=4) must match bs=1 solo.
        out_batch = engine.generate(
            input_ids=[prompt_short, prompt_long, prompt_literal_mask],
            sampling_params=sp,
        )
        assert len(out_batch) == 3
        for idx, res in enumerate(out_batch):
            ids = res.get("output_ids") or res["token_ids"]
            assert ids == solo_outputs[idx], (
                f"Batch invariance mismatch on req {idx} (algo={algo}, fdfo={use_fdfo})"
            )

        states = extract_recompilation_states(engine.get_server_info())
        assert states, "Expected recompilation states from get_server_info()"
        for st in states:
            compiles = st.get("tpu_serving_compiles", 0)
            loads = st.get("tpu_serving_cache_loads", 0)
            assert compiles == 0 and loads == 0, (
                f"Unexpected serving recompilation (algo={algo}, fdfo={use_fdfo}): {st}"
            )
        print(
            f"PASS algo={algo} fdfo={use_fdfo} states={states}",
            flush=True,
        )
    finally:
        engine.shutdown()
    """
)


def _write_dummy_model_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "configuration_llada2_moe.py").write_text(TINY_LLADA2_CONFIG_PY)
    (root / "config.json").write_text(json.dumps(TINY_LLADA2_CONFIG, indent=2))
    return root


class TestTpuLLaDA2DllmDummy(CustomTestCase):
    def _run_case(self, model_dir: Path, algo: str, use_fdfo: bool) -> None:
        env = os.environ.copy()
        # Under the chip-pinned suite runner these leak from the parent and make
        # the worker open chips the parent already holds (/dev/vfio busy).
        for key in (
            "TORCH_TPU_TOPOLOGY",
            "TORCH_TPU_SLICEBUILDER_ADDRESSES",
            "WORLD_SIZE",
        ):
            env.pop(key, None)
        res = subprocess.run(
            [
                sys.executable,
                "-c",
                _WORKER_SCRIPT,
                str(model_dir),
                algo,
                "1" if use_fdfo else "0",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=480,
        )
        if res.returncode != 0:
            self.fail(
                f"Worker failed (algo={algo}, fdfo={use_fdfo}, rc={res.returncode}):\n"
                f"STDOUT:\n{res.stdout[-4000:]}\nSTDERR:\n{res.stderr[-4000:]}"
            )

    def test_joint_threshold_and_low_confidence_zero_recompile(self):
        with tempfile.TemporaryDirectory(prefix="llada2_dummy_") as tmp:
            model_dir = _write_dummy_model_dir(Path(tmp))
            for algo, use_fdfo in (
                ("JointThreshold", False),
                ("JointThreshold", True),
                ("LowConfidence", False),
            ):
                with self.subTest(algo=algo, fdfo=use_fdfo):
                    self._run_case(model_dir, algo, use_fdfo)


if __name__ == "__main__":
    unittest.main()
