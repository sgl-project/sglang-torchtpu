"""Kimi-K3.1 DFlash at batch on TPU, on its real weights cut to four layers.

kimi_k3_1/four_layer.py serves greedy references, then serves DFlash with
kimi_k3_1/dflash.py's flags (8-token verify unless DFLASH_BLOCK is set, up to 8
requests) and a toy draft proposing only T, a token the references emit most
(sglang_tpu.testing.dflash_toy_draft). Batches of 1, 4 and 8 requests, with
prompts past the DSA top-k (2048) and over several 4096-token prefill chunks,
must return the reference tokens, except where the reference rated the DFlash
token within MARGIN nats of its own pick (a near tie). The target must accept
proposals, and a request asking for logprobs, a grammar, a penalty or
logit_bias gets a 400 while the server keeps serving.
"""

import json
import os
import random
import shutil
import sys
import tempfile
import unittest
from collections import Counter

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
MARGIN = 0.5
# Prompt lengths per batch size; equal lengths are equal prompts (radix hits).
BATCHES = {
    1: [9000],
    4: [40, 2600, 700, 9000],
    8: [17, 300, 1200, 2100, 2600, 4500, 9000, 13000],
}


def prompt(length: int) -> list[int]:
    rng = random.Random(length)
    return [rng.randrange(1000, 150000) for _ in range(length)]


def post(input_ids, sampling=None, **body) -> requests.Response:
    sampling = {"temperature": 0, "max_new_tokens": 128, "ignore_eos": True} | (
        sampling or {}
    )
    body |= {"input_ids": input_ids, "sampling_params": sampling}
    return requests.post(BASE_URL + "/generate", json=body, timeout=900)


def run_batches(**body) -> dict:
    """One /generate per batch size, all its prompts in one request."""
    results = {}
    for size, lengths in BATCHES.items():
        response = post([prompt(n) for n in lengths], **body)
        assert response.status_code == 200, f"{response.status_code}: {response.text}"
        results[size] = response.json()
    return results


def divergence(reference: dict, output_ids: list):
    """(position, gap) where output_ids first leaves the reference tokens: gap is
    how far below its own pick the reference rated the token taken there, in nats
    (inf outside its top 5). None if they agree."""
    for position, (want, got) in enumerate(zip(reference["output_ids"], output_ids)):
        if want != got:
            top = reference["meta_info"]["output_top_logprobs"][position]
            logprobs = {entry[1]: entry[0] for entry in top}
            return position, logprobs[want] - logprobs.get(got, -float("inf"))
    return None


class TestKimiK31FourLayerDflash(TPULauncherTestCase):
    base_url = BASE_URL

    @classmethod
    def _serve(cls, config: str) -> None:
        cls._launcher = cls._start_launcher(config, {})
        try:
            wait_for_health(BASE_URL, 3600, process=cls._launcher.process)
        except BaseException:
            cls._stop_launcher()
            raise

    @classmethod
    def setUpClass(cls):
        # Two servers in turn, so not TPULauncherTestCase's one.
        super(TPULauncherTestCase, cls).setUpClass()
        cls._serve("recipe/configs/kimi_k3_1/four_layer.py")
        cls.references = run_batches(return_logprob=True, top_logprobs_num=5)
        cls._stop_launcher()

        outputs = [r["output_ids"] for b in cls.references.values() for r in b]
        emitted = Counter(token for ids in outputs for token in ids[1:])
        target = snapshot_download(
            four_layer.MODEL_PATH,
            revision=four_layer.MODEL_REVISION,
            allow_patterns=["*.json", "model-00001-*"],
        )
        draft = os.environ.get("DFLASH_DRAFT_DIR")
        if not draft:
            draft = tempfile.mkdtemp()
            cls.addClassCleanup(shutil.rmtree, draft)
        for cls.token, count in emitted.most_common(5):
            try:  # The first whose LM head row can lead from the mask embedding.
                lead = write_draft(target, draft, constant_token=cls.token)
                break
            except ValueError as error:
                print(error)
        print(f"draft proposes {cls.token} ({count}x), logit lead {lead:.3f}")
        config = dflash.with_dflash(
            four_layer.CONFIG, four_layer.CONCURRENCY, draft=draft, block=BLOCK
        )
        cls._serve(json.dumps(config))
        cls.outputs = run_batches()

    def test_batches_return_the_reference_tokens(self):
        for size, references in self.references.items():
            for i, (reference, output) in enumerate(
                zip(references, self.outputs[size])
            ):
                with self.subTest(batch=size, request=i):
                    ids = output["output_ids"]
                    self.assertEqual(len(ids), len(reference["output_ids"]))
                    diverged = divergence(reference, ids)
                    if diverged is not None:
                        print(
                            f"[batch {size} request {i}] differs at {diverged[0]}, "
                            f"{diverged[1]:.3f} nats below the reference's pick"
                        )
                        self.assertLess(diverged[1], MARGIN)

    def test_target_accepts_proposals(self):
        metas = [o["meta_info"] for batch in self.outputs.values() for o in batch]
        accepted = sum(meta.get("spec_num_correct_drafts", 0) for meta in metas)
        verifies = sum(meta.get("spec_verify_ct", 0) for meta in metas)
        print(f"accepted {accepted} proposals of {self.token} in {verifies} verifies")
        self.assertGreater(accepted, 0)

    def test_unsupported_requests_get_400_and_serving_continues(self):
        post(prompt(64))  # Cached, as the prompt is below.
        plain = post(prompt(64)).json()["output_ids"]
        for name, sampling, body in (
            ("logprobs", None, {"return_logprob": True}),
            ("json_schema", {"json_schema": json.dumps({"type": "object"})}, {}),
            ("regex", {"regex": "[0-9]+"}, {}),
            ("frequency_penalty", {"frequency_penalty": 0.5}, {}),
            ("logit_bias", {"logit_bias": {"1000": 5.0}}, {}),
        ):
            with self.subTest(name):
                self.assertEqual(post(prompt(64), sampling, **body).status_code, 400)
                again = post(prompt(64))
                self.assertEqual(again.status_code, 200, again.text)
                self.assertEqual(again.json()["output_ids"], plain)


if __name__ == "__main__":
    unittest.main()
