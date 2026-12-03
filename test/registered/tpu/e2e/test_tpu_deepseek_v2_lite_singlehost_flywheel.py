"""--attention-backend flywheel serves DeepSeek-V2-Lite (MLA) as pallas_tpu_mla
does.

Serves the same greedy requests with pallas_tpu_mla and then with flywheel's
MLA kernels, on a bf16 latent cache and again on an fp8 one. Flywheel's tokens
must match up to the first position where pallas_tpu_mla's top-2 logprobs are
nearly tied. The prompts run prefill in one chunk, prefill over several chunks
(extend over a cached prefix), a radix-cache prefix hit, and decode.
"""

import os
import unittest

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_tpu_ci(
    est_time=900,
    suite="stage-b-test-tpu-4-v7",
    labels=["singlehost", "deepseek-v2-lite", "accuracy", "flywheel"],
)

MODEL = "deepseek-ai/DeepSeek-V2-Lite"
MAX_NEW_TOKENS = 32
# Largest top-2 logprob gap of pallas_tpu_mla at which flywheel may pick a
# different token; set from v7x runs.
TIE_GAP = 0.25

PROMPTS = [
    "The capital of France is",
    "Write a haiku about the ocean.",
    "List the first ten prime numbers:",
    "def fibonacci(n):",
    # About 1300 tokens: three 512-token chunks.
    "Summarize the following text.\n"
    + "The quick brown fox jumps over the lazy dog. " * 130,
    # Shares the previous prompt's first pages: a radix-cache prefix hit.
    "Summarize the following text.\n"
    + "The quick brown fox jumps over the lazy dog. " * 130
    + "\nNow count the animals in it.",
]


def _skip_if_no_tpu():
    import importlib.util

    return importlib.util.find_spec("torch_tpu") is None


def _serve(attention_backend, kv_cache_dtype):
    """Greedy (output ids, top-2 logprob gaps) per prompt."""
    process = popen_launch_server(
        MODEL,
        DEFAULT_URL_FOR_TEST,
        timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
        other_args=[
            "--dtype",
            "bfloat16",
            "--device",
            "tpu",
            "--grammar-backend",
            "none",
            "--enable-torch-compile",
            "--tp-size",
            "1",
            "--attention-backend",
            attention_backend,
            "--kv-cache-dtype",
            kv_cache_dtype,
            "--trust-remote-code",
            "--page-size",
            "128",
            "--chunked-prefill-size",
            "512",
            "--context-length",
            "2048",
            "--max-running-requests",
            "4",
            # Requests run one at a time, so one batch size covers them.
            "--torch-compile-max-bs",
            "1",
            "--tpu-compile-bs",
            "1",
            "--tpu-compile-tokens",
            "64",
            "512",
        ],
    )
    try:
        return [_generate(p) for p in PROMPTS]
    finally:
        kill_process_tree(process.pid)


def _generate(prompt):
    resp = requests.post(
        f"{DEFAULT_URL_FOR_TEST}/generate",
        json={
            "text": prompt,
            "sampling_params": {"max_new_tokens": MAX_NEW_TOKENS, "temperature": 0},
            "return_logprob": True,
            "top_logprobs_num": 2,
        },
        timeout=300,
    )
    resp.raise_for_status()
    meta = resp.json()["meta_info"]
    ids = [token_id for _, token_id, _ in meta["output_token_logprobs"]]
    gaps = [top[0][0] - top[1][0] for top in meta["output_top_logprobs"]]
    return ids, gaps


@unittest.skipIf(_skip_if_no_tpu(), "torch_tpu not available")
class TestTpuDeepseekV2LiteSinglehostFlywheel(CustomTestCase):
    KV_CACHE_DTYPE = "bfloat16"

    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("SGLANG_PLATFORM", "tpu")
        cls.default = _serve("pallas_tpu_mla", cls.KV_CACHE_DTYPE)
        cls.flywheel = _serve("flywheel", cls.KV_CACHE_DTYPE)

    def test_greedy_tokens_match_default_up_to_a_tie(self):
        for i, ((want_ids, want_gaps), (got_ids, _)) in enumerate(
            zip(self.default, self.flywheel)
        ):
            with self.subTest(request=i):
                self.assertEqual(len(got_ids), len(want_ids))
                diverged = next(
                    (j for j, (a, b) in enumerate(zip(want_ids, got_ids)) if a != b),
                    None,
                )
                if diverged is not None:
                    self.assertLess(
                        want_gaps[diverged],
                        TIE_GAP,
                        f"token {diverged} differs where the default is not near a tie",
                    )


class TestTpuDeepseekV2LiteSinglehostFlywheelFp8(
    TestTpuDeepseekV2LiteSinglehostFlywheel
):
    KV_CACHE_DTYPE = "fp8_e4m3"


if __name__ == "__main__":
    unittest.main()
