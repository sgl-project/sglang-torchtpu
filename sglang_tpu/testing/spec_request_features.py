"""Requests for every request feature the TPU spec workers serve, beside plain traffic.

Serving freezes compilation after warmup (fail_on_recompile), so a verify program
the worker's warmup missed fails the request that reaches it. Each feature runs
next to plain requests, so its verify joins a running batch.
"""

from __future__ import annotations

import math
import re
from concurrent.futures import ThreadPoolExecutor

import requests

from sglang.srt.sampling.custom_logit_processor import DisallowedTokensLogitsProcessor

PROMPT = "List the numbers from 1 to 40, one per line:"
PHONE_REGEX = r"[0-9]{3}-[0-9]{3}-[0-9]{4}"
TOP_LOGPROBS = 3


def check_spec_request_features(base_url: str, *, timeout: float = 600) -> list[str]:
    """Failures; empty when every feature request is served as asked.

    The server needs a grammar backend and --enable-custom-logit-processor.
    """
    base_url = base_url.rstrip("/")
    banned = _first_greedy_token(base_url, timeout=timeout)
    features = _feature_requests(banned)
    with ThreadPoolExecutor(len(features) + 4) as pool:
        plain = [
            pool.submit(_post, base_url, _plain(index), timeout) for index in range(4)
        ]
        served = {
            name: pool.submit(_post, base_url, body, timeout)
            for name, body in features.items()
        }
        responses = {name: future.result() for name, future in served.items()}
        responses.update(
            {f"plain_{i}": future.result() for i, future in enumerate(plain)}
        )
    failures = [
        f"{name}: HTTP {response.status_code}: {response.text[:200]}"
        for name, response in responses.items()
        if response.status_code != 200
    ]
    if failures:
        return failures
    results = {name: response.json() for name, response in responses.items()}
    failures += _check_features(results, banned=banned)
    if sum(r["meta_info"].get("spec_verify_ct", 0) for r in results.values()) <= 0:
        failures.append("speculative verification never ran")
    # A request after the features: the server is still serving.
    after = _post(base_url, _plain(9), timeout)
    if after.status_code != 200:
        failures.append(f"plain request after the features: HTTP {after.status_code}")
    return failures


def _feature_requests(banned: int) -> dict[str, dict]:
    greedy = {"temperature": 0.0, "max_new_tokens": 48}
    with_ids = {"return_logprob": True, "logprob_start_len": -1}
    return {
        "frequency_penalty": {
            "text": PROMPT,
            "sampling_params": {**greedy, "frequency_penalty": 1.5},
        },
        "repetition_penalty": {
            "text": PROMPT,
            "sampling_params": {**greedy, "repetition_penalty": 1.3},
        },
        "sampled_presence_penalty": {
            "text": PROMPT,
            # Temperature only: a top-k/p filter needs the sort-free sampler flag.
            "sampling_params": {
                "temperature": 0.7,
                "max_new_tokens": 48,
                "presence_penalty": 1.0,
            },
        },
        "logit_bias": {
            "text": PROMPT,
            "sampling_params": {**greedy, "logit_bias": {str(banned): -100.0}},
            **with_ids,
        },
        "regex": {
            "text": "My phone number is",
            "sampling_params": {**greedy, "max_new_tokens": 16, "regex": PHONE_REGEX},
        },
        "logprobs": {
            "text": PROMPT,
            "sampling_params": {**greedy, "max_new_tokens": 32},
            "top_logprobs_num": TOP_LOGPROBS,
            **with_ids,
        },
        "custom_logit_processor": {
            "text": PROMPT,
            "custom_logit_processor": DisallowedTokensLogitsProcessor().to_str(),
            "sampling_params": {**greedy, "custom_params": {"token_ids": [banned]}},
            **with_ids,
        },
    }


def _check_features(results: dict[str, dict], *, banned: int) -> list[str]:
    failures = []
    text = results["regex"]["text"].strip()
    if not re.fullmatch(PHONE_REGEX, text):
        failures.append(f"regex: {text!r} does not match {PHONE_REGEX}")
    meta = results["logprobs"]["meta_info"]
    logprobs = meta["output_token_logprobs"]
    if len(logprobs) != meta["completion_tokens"]:
        failures.append(
            f"logprobs: {len(logprobs)} entries for {meta['completion_tokens']} tokens"
        )
    for position, (logprob, token, *_), top in zip(
        range(len(logprobs)), logprobs, meta["output_top_logprobs"]
    ):
        if not (math.isfinite(logprob) and logprob <= 0):
            failures.append(f"logprobs: position {position} logprob {logprob}")
        # The eager top-k and the compiled token gather may round differently.
        best = max(entry[0] for entry in top)
        if len(top) != TOP_LOGPROBS or abs(best - logprob) > 1e-3:
            failures.append(f"logprobs: position {position} top {top} vs {token}")
    for name in ("logit_bias", "custom_logit_processor"):
        tokens = [
            entry[1] for entry in results[name]["meta_info"]["output_token_logprobs"]
        ]
        if banned in tokens:
            failures.append(f"{name}: emitted the banned token {banned}")
    return failures


def _first_greedy_token(base_url: str, *, timeout: float) -> int:
    body = {
        "text": PROMPT,
        "sampling_params": {"temperature": 0.0, "max_new_tokens": 1},
        "return_logprob": True,
        "logprob_start_len": -1,
    }
    response = _post(base_url, body, timeout)
    response.raise_for_status()
    return response.json()["meta_info"]["output_token_logprobs"][0][1]


def _plain(index: int) -> dict:
    return {
        "text": f"Request {index}: count upward from {index * 7} in words.",
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": 96,
            "ignore_eos": True,
        },
    }


def _post(base_url: str, body: dict, timeout: float) -> requests.Response:
    return requests.post(f"{base_url}/generate", json=body, timeout=timeout)
