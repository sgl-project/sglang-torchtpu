"""Kimi-K3.1 DFlash at batch on TPU, on its real weights cut to four layers.

kimi_k3_1/dflash.py's flags (8-token verify unless DFLASH_BLOCK is set) serve
batches of 1, 4 and 8 greedy requests, with prompts past the DSA top-k (2048) and
over several 4096-token prefill chunks, and a toy draft proposing only T
(sglang_tpu.testing.dflash_toy_draft). kimi_k3_1/four_layer.py then generates the
batches without speculation and scores both outputs as prompts: the gap from the
model's top logprob to the token taken at each position. Its own outputs measure
how far its prefill and decode differ; the DFlash gaps must stay within that: the
mean gap, the share of positions on the top token and the share of gaps past 1
nat. The worst single gap of the DFlash outputs ranged from 0.94 to 2.19 nats
across runs on the same weights, so it is printed, not bounded. The target must
accept proposals, and a request asking for logprobs, a grammar, a penalty or
logit_bias gets a 400 while the server keeps serving.
"""

import json
import os
import random
import shutil
import sys
import tempfile
import unittest

import requests
from huggingface_hub import snapshot_download

from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.testing.dflash_toy_draft import write_draft
from sglang_tpu.testing.evals.eval_support import wait_for_health
from sglang_tpu.testing.utils.launcher_test_case import TPULauncherTestCase

register_tpu_ci(
    est_time=2400,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "kimi-k3.1", "spec", "dflash"],
)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from benchmark.tpu.recipe.configs.kimi_k3_1 import dflash, four_layer  # noqa: E402

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:30000")
BLOCK = int(os.environ.get("DFLASH_BLOCK", "8"))
PLAIN_CONFIG = "recipe/configs/kimi_k3_1/four_layer.py"
# The token the model's greedy outputs on these prompts emit most (100 times).
DRAFT_TOKEN = 103175
# Gaps past TAIL_NATS may exceed the plain outputs' share by TAIL_SLACK.
TAIL_NATS = 1.0
TAIL_SLACK = 0.005
# Prompt lengths per batch size; equal lengths are equal prompts (radix hits).
BATCHES = {
    1: [9000],
    4: [40, 2600, 700, 9000],
    8: [17, 300, 1200, 2100, 2600, 4500, 9000, 13000],
}
REFUSED = (
    ("logprobs", None, {"return_logprob": True}),
    ("json_schema", {"json_schema": json.dumps({"type": "object"})}, {}),
    ("regex", {"regex": "[0-9]+"}, {}),
    ("frequency_penalty", {"frequency_penalty": 0.5}, {}),
    ("logit_bias", {"logit_bias": {"1000": 5.0}}, {}),
)


def prompt(length: int) -> list[int]:
    rng = random.Random(length)
    return [rng.randrange(1000, 150000) for _ in range(length)]


def post(input_ids, sampling=None, **body) -> requests.Response:
    sampling = {"temperature": 0, "max_new_tokens": 128, "ignore_eos": True} | (
        sampling or {}
    )
    body |= {"input_ids": input_ids, "sampling_params": sampling}
    return requests.post(BASE_URL + "/generate", json=body, timeout=900)


def ok(response: requests.Response):
    assert response.status_code == 200, f"{response.status_code}: {response.text}"
    return response.json()


def run_batches() -> dict:
    """One /generate per batch size, all its prompts in one request."""
    return {n: ok(post([prompt(m) for m in BATCHES[n]])) for n in BATCHES}


def gaps(outputs: dict) -> dict:
    """Per batch size and request, the model's top logprob minus the logprob of
    the output token at each position, scoring prompt + output as a prompt."""
    result = {}
    for size, lengths in BATCHES.items():
        prompts = [prompt(n) for n in lengths]
        inputs = [p + o["output_ids"] for p, o in zip(prompts, outputs[size])]
        # The entry at the start token is None: score from the last prompt token.
        starts = [len(p) - 1 for p in prompts]
        body = dict(return_logprob=True, logprob_start_len=starts, top_logprobs_num=1)
        metas = [
            s["meta_info"] for s in ok(post(inputs, {"max_new_tokens": 1}, **body))
        ]
        result[size] = [
            [
                top[0][0] - lp[0]
                for lp, top in zip(
                    m["input_token_logprobs"][1:],
                    m["input_top_logprobs"][1:],
                    strict=True,
                )
            ]
            for m in metas
        ]
    return result


def summary(gaps_by_size: dict) -> tuple[float, float, float, float]:
    """Worst gap, mean gap, the share of positions on the top token, and the share
    of gaps past TAIL_NATS."""
    flat = [g for rows in gaps_by_size.values() for row in rows for g in row]
    return (
        max(flat),
        sum(flat) / len(flat),
        sum(g <= 0 for g in flat) / len(flat),
        sum(g > TAIL_NATS for g in flat) / len(flat),
    )


class TestKimiK31FourLayerDflash(TPULauncherTestCase):
    base_url = BASE_URL

    @classmethod
    def _serve(cls, config: str, envs=None) -> None:
        cls._launcher = cls._start_launcher(config, envs or {})
        try:
            wait_for_health(BASE_URL, 3600, process=cls._launcher.process)
        except BaseException:
            cls._stop_launcher()
            raise

    @classmethod
    def setUpClass(cls):
        # Two servers in turn, so not TPULauncherTestCase's one.
        super(TPULauncherTestCase, cls).setUpClass()
        target = snapshot_download(
            four_layer.MODEL_PATH,
            revision=four_layer.MODEL_REVISION,
            allow_patterns=["*.json", "model-00001-*"],
        )
        draft = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, draft)
        lead = write_draft(target, draft, constant_token=DRAFT_TOKEN)
        print(f"draft proposes {DRAFT_TOKEN}, logit lead {lead:.3f}")
        config = dflash.with_dflash(
            four_layer.CONFIG, four_layer.CONCURRENCY, draft=draft, block=BLOCK
        )
        cls._serve(json.dumps(config))
        cls.outputs = run_batches()
        plain = ok(post(prompt(64)))["output_ids"]
        cls.refusals = []
        for name, sampling, body in REFUSED:
            status = post(prompt(64), sampling, **body).status_code
            again = post(prompt(64))
            same = again.status_code == 200 and again.json()["output_ids"] == plain
            cls.refusals.append((name, status, again.status_code, same))
        cls._stop_launcher()

        cls._serve(PLAIN_CONFIG, {"SGLANG_TPU_ENABLE_PROMPT_LOGPROB": "1"})
        cls.plain = run_batches()
        cls.gaps = {"plain": gaps(cls.plain), "dflash": gaps(cls.outputs)}

    def test_dflash_tokens_are_the_model_picks(self):
        plain, spec = (summary(self.gaps[k]) for k in ("plain", "dflash"))
        print(f"gaps (worst, mean, top share, tail): plain {plain}, dflash {spec}")
        for size, requests_ in self.gaps["dflash"].items():
            for i, row in enumerate(requests_):
                print(f"[batch {size} request {i}] worst {max(row):.3f} nats")
        self.assertLessEqual(spec[1], plain[1] + 0.05)
        self.assertGreaterEqual(spec[2], plain[2] - 0.05)
        self.assertLessEqual(spec[3], plain[3] + TAIL_SLACK)

    def test_target_accepts_proposals(self):
        metas = [o["meta_info"] for batch in self.outputs.values() for o in batch]
        accepted = sum(meta.get("spec_num_correct_drafts", 0) for meta in metas)
        verifies = sum(meta.get("spec_verify_ct", 0) for meta in metas)
        print(f"accepted {accepted} proposals of {DRAFT_TOKEN} in {verifies} verifies")
        self.assertGreater(accepted, 0)

    def test_unsupported_requests_get_400_and_serving_continues(self):
        for name, status, again, same in self.refusals:
            with self.subTest(name):
                self.assertEqual(status, 400)
                self.assertEqual(again, 200)
                self.assertTrue(same)


if __name__ == "__main__":
    unittest.main()
