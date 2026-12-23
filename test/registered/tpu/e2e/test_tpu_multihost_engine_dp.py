"""Multi-host engine-level DP serving test (live-server mode, 2x2x2).

Exercises two independent TP=8 engine replicas (--dp-size 2 without
--enable-dp-attention) across 2 hosts with TPU node normalization enabled,
verifying startup / leader forwarding and concurrent greedy determinism.
"""

import os
import unittest
from concurrent.futures import ThreadPoolExecutor

import requests

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST

register_tpu_ci(
    est_time=600,
    suite="nightly-tpu-multihost",
    nightly=True,
    labels=["multihost", "engine-dp"],
)

MULTIHOST_LAUNCH = {
    "hosts": 2,
    "launch_script": "recipe/multihost_engine_dp.sh",
    "weights_pvc": "model-weights",
}

BASE_URL = os.environ.get("BASE_URL", DEFAULT_URL_FOR_TEST).rstrip("/")


def _count_prompt(start: int, n: int = 24) -> str:
    # Wide greedy margin: counting continues the same way whichever requests share a
    # prefill batch, which varies between the two waves.
    return (
        "Continue this integer sequence, comma separated:\n"
        + ", ".join(str(i) for i in range(start, start + n))
        + ","
    )


PROMPTS = tuple(_count_prompt(start) for start in (1, 101, 201, 301, 401, 501))


def _generate(prompt: str) -> str:
    resp = requests.post(
        f"{BASE_URL}/generate",
        json={
            "text": prompt,
            "sampling_params": {"temperature": 0.0, "max_new_tokens": 32},
        },
        timeout=180,
    )
    resp.raise_for_status()
    return resp.json().get("text", "")


@unittest.skipUnless(
    os.environ.get("SGLANG_TPU_USE_LIVE_SERVER") == "1",
    "Requires a live multi-host server (set SGLANG_TPU_USE_LIVE_SERVER=1).",
)
class TestTpuMultihostEngineDp(unittest.TestCase):
    def test_multihost_engine_dp_serving(self):
        info = requests.get(f"{BASE_URL}/get_server_info", timeout=30).json()
        self.assertEqual(info.get("dp_size"), 2, info)
        self.assertEqual(info.get("tp_size"), 8, info)
        self.assertFalse(info.get("enable_dp_attention"), info)

        # Two concurrent waves exercise both DP replicas and verify greedy determinism.
        with ThreadPoolExecutor(max_workers=len(PROMPTS)) as pool:
            wave1 = list(pool.map(_generate, PROMPTS))
            wave2 = list(pool.map(_generate, PROMPTS))

        for idx, (t1, t2) in enumerate(zip(wave1, wave2)):
            self.assertTrue(t1.strip(), f"empty output for prompt {idx}")
            self.assertEqual(
                t1, t2, f"greedy mismatch for prompt {idx}: {t1!r} != {t2!r}"
            )


if __name__ == "__main__":
    unittest.main()
