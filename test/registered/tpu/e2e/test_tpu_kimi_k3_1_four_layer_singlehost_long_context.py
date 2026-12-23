"""Kimi-K3.1 up to its 1M-token context on TPU, on its real weights cut to four layers.

Serves kimi_k3_1/four_layer_long.py (four_layer.py's path at a 1,048,576-token
context) with input logprobs on, and for prompts of 128K, 512K and 1M tokens:

* the prompt prefills in 4096-token chunks and decodes 32 greedy tokens;
* a next turn (the prompt, the 32 tokens and 64 more) reuses the cached
  conversation and prefills only its tail;
* scoring the prompt and the 32 tokens as input gives each of the 32 tokens the
  logprob its decode step gave it, and the same top token wherever the decode's
  top-2 margin is not a near-tie. The prefill and the decode reach the context by
  different kernels (chunked sparse-MLA prefill with the DSA indexer token split,
  and the single-token decode with its own indexer top-k), so their agreement
  checks the MLA pages, index keys and KDA state at every length.

The two paths round differently (chunked and single-token kernels, keys read back
from the fp8 cache), so on this model a token's two logprobs differ by 0.15 nats
on average (up to 0.79) at short contexts too, and greedy tokens flip at top-2
margins up to 0.25.
A corrupted DSA top-k (libtpu 0.0.50's SparseCore fault) moved them by 1.10-1.65
nats on average and 4.4-5.9 at the worst token.
"""

import os
import random
import unittest

import requests

from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.testing.utils.launcher_test_case import TPULauncherTestCase

register_tpu_ci(
    est_time=2400,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "kimi-k3.1", "long-context"],
)

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:30000")
TIMEOUT = 3600
NEW_TOKENS = 32
NEAR_TIE_NATS = 0.3
MEAN_NATS = 0.3
MAX_NATS = 1.5
# Ordinary text tokens: below the tokenizer's special tokens.
TOKEN_RANGE = (1000, 160000)


def generate(body: dict) -> dict:
    response = requests.post(BASE_URL + "/generate", json=body, timeout=TIMEOUT)
    assert response.status_code == 200, f"HTTP {response.status_code}: {response.text}"
    return response.json()


def prompt_ids(num_tokens: int) -> list[int]:
    rng = random.Random(num_tokens)
    return [rng.randrange(*TOKEN_RANGE) for _ in range(num_tokens)]


class TestKimiK31FourLayerLongContext(TPULauncherTestCase):
    config_module = "recipe/configs/kimi_k3_1/four_layer_long.py"
    base_url = BASE_URL
    runtime_envs = {"SGLANG_TPU_ENABLE_PROMPT_LOGPROB": "1"}
    near_tie_nats = NEAR_TIE_NATS

    def check_context(self, num_tokens: int) -> None:
        prompt = prompt_ids(num_tokens)
        decoded = generate(
            {
                "input_ids": prompt,
                "sampling_params": {
                    "max_new_tokens": NEW_TOKENS,
                    "temperature": 0,
                    "ignore_eos": True,
                },
                "return_logprob": True,
                "top_logprobs_num": 2,
            }
        )["meta_info"]
        self.assertEqual(decoded["prompt_tokens"], num_tokens)
        outputs = decoded["output_token_logprobs"]
        self.assertEqual(len(outputs), NEW_TOKENS)
        output_ids = [entry[1] for entry in outputs]

        turn = generate(
            {
                "input_ids": prompt + output_ids + prompt_ids(64),
                "sampling_params": {"max_new_tokens": 1, "temperature": 0},
            }
        )["meta_info"]
        print(f"[{num_tokens} tokens] next turn cached {turn['cached_tokens']}")
        self.assertGreaterEqual(turn["cached_tokens"], num_tokens - 4096)

        # Input logprobs from the last prompt token on; the first entry, that
        # token's own, is None.
        scored = generate(
            {
                "input_ids": prompt + output_ids,
                "sampling_params": {"max_new_tokens": 1, "temperature": 0},
                "return_logprob": True,
                "logprob_start_len": num_tokens - 1,
                "top_logprobs_num": 2,
            }
        )["meta_info"]
        prefill = scored["input_token_logprobs"][1:]
        prefill_tops = scored["input_top_logprobs"][1:]
        self.assertEqual([entry[1] for entry in prefill], output_ids)

        worst, total, flips = 0.0, 0.0, []
        for step, (want, got, want_top, got_top) in enumerate(
            zip(outputs, prefill, decoded["output_top_logprobs"], prefill_tops)
        ):
            delta = abs(want[0] - got[0])
            worst, total = max(worst, delta), total + delta
            margin = want_top[0][0] - want_top[1][0]
            if got_top[0][1] != want[1] and margin >= self.near_tie_nats:
                flips.append((step, round(margin, 3)))
        mean = total / NEW_TOKENS
        print(
            f"[{num_tokens} tokens] scored with {scored['cached_tokens']} cached, "
            f"prefill vs decode: mean |d| {mean:.4f}, max {worst:.4f}, "
            f"flips {flips}",
            flush=True,
        )
        self.assertEqual(flips, [])
        self.assertLess(mean, MEAN_NATS)
        self.assertLess(worst, MAX_NATS)

    def test_a_128k(self):
        self.check_context(131072 - 77)

    def test_b_512k(self):
        self.check_context(524288 - 77)

    def test_c_1m(self):
        self.check_context(1048576 - NEW_TOKENS - 77)


if __name__ == "__main__":
    unittest.main()
