"""--attention-backend flywheel serves Qwen3.5-0.8B (hybrid GDN) as the default
backends do.

Serves the same greedy requests with RPA v3 + the in-tree GDN kernel and then
with flywheel, which runs both the softmax and the GDN layers, on a bf16 KV
cache and again on an fp8 one. Flywheel's tokens must match up to the first
position where the default's top-2 logprobs are nearly tied. Radix cache is off
on both sides: flywheel's GDN kernel writes no radix snapshots. Both compile
with the direct tracer, as the hybrid-model recipes do; the Qwen3-0.6B test
covers Dynamo.
The prompts run prefill in one chunk, prefill over several chunks (extend from
cached GDN state) and decode.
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
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "qwen3.5-0.8b", "accuracy", "flywheel"],
)

MODEL = "Qwen/Qwen3.5-0.8B"
MAX_NEW_TOKENS = 32
# Largest top-2 logprob gap of the default backends at which flywheel may pick
# a different token; set from v6e runs.
TIE_GAP = 0.25

PROMPTS = [
    "The capital of France is",
    "Write a haiku about the ocean.",
    "List the first ten prime numbers:",
    "def fibonacci(n):",
    # About 1300 tokens: three 512-token chunks.
    "Summarize the following text.\n"
    + "The quick brown fox jumps over the lazy dog. " * 130,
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
            "--disable-radix-cache",
            "--language-only",
            "--tpu-compile-tracer",
            "direct",
            "--max-mamba-cache-size",
            "4",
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
class TestTpuQwen35_0_8bSinglehostFlywheel(CustomTestCase):
    KV_CACHE_DTYPE = "bfloat16"

    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("SGLANG_PLATFORM", "tpu_oot")
        cls.default = _serve("pallas_tpu_rpa_v3", cls.KV_CACHE_DTYPE)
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


class TestTpuQwen35_0_8bSinglehostFlywheelFp8(TestTpuQwen35_0_8bSinglehostFlywheel):
    KV_CACHE_DTYPE = "fp8_e4m3"


if __name__ == "__main__":
    unittest.main()
