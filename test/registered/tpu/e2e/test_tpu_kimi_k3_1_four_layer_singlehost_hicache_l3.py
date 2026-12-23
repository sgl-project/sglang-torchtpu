"""Kimi-K3.1 HiCache L3 file storage on TPU across a restart, on its real weights cut to four layers.

Serves kimi_k3_1/four_layer_hicache_l3.py (four_layer_kv_offload.py plus the
file storage backend) twice on one storage directory. The prompts are a long
single read, two reads forking off a shared prefix, and three turns of a
conversation, each turn extending the last with its answer.

The first server reads every prompt cold, each in a cache namespace of its own,
then twice in the shared namespace: the first pass writes their sparse-MLA
pages, DSA index keys and KDA state through host to the files, the second reads
them from its cache.

The second server starts on the same directory and makes the same two passes in
a namespace of its own, so each prompt's prefix is cached on its device. After a
flush it reads each prompt in the shared namespace from an empty device and host
cache, so the prefix can only come from the files. Each read must report as many
storage tokens as the device read of its prompt hit and decode as that read did,
token for token, and as the first server's cached read did where that hit as
many. Against the cold read it may differ only as a prefill differs from a
decode of the same context.

Neither server may compile a heavy program for requests whose shapes it has
served: the first server repeats its two passes in a fresh namespace, and the
second reads from the files only after its device passes.
"""

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=1800,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "kimi-k3.1", "prefix-cache", "kv-offload", "l3-file"],
)

import json
import os
import random
import tempfile
import unittest

import requests

from sglang.test.recompilation_gate import (
    check_no_serving_recompilation,
    diff_recompilation_snapshots,
    fetch_recompilation_snapshot,
)
from sglang_tpu.testing.evals.eval_support import wait_for_health
from sglang_tpu.testing.utils.launcher_test_case import TPULauncherTestCase

BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:30000")
CONFIG_MODULE = "recipe/configs/kimi_k3_1/four_layer_hicache_l3.py"
MAX_NEW_TOKENS = 16
# Measured on this model: a token's logprob from a prefill and from a decode of
# the same context differ by up to 0.79 nats, and greedy decoding flips between
# them only where the top two logprobs are within 0.25.
PREFILL_DECODE_FLOOR = 0.79
TIE_MARGIN = 0.25
_REQUEST_TIMEOUT = 900


def _tokens(seed: int, n: int) -> list[int]:
    """``n`` deterministic token ids from the ordinary vocabulary."""
    rng = random.Random(seed)
    return [rng.randrange(1000, 150000) for _ in range(n)]


def generate(input_ids: list[int], extra_key: str | None = None) -> dict:
    """Greedy read with its token logprobs, top-2 margins and cache tiers."""
    payload = {
        "input_ids": input_ids,
        "sampling_params": {
            "max_new_tokens": MAX_NEW_TOKENS,
            "temperature": 0.0,
            "ignore_eos": True,
        },
        "return_logprob": True,
        "top_logprobs_num": 2,
    }
    if extra_key is not None:
        payload["extra_key"] = extra_key
    response = requests.post(
        f"{BASE_URL}/generate", json=payload, timeout=_REQUEST_TIMEOUT
    )
    response.raise_for_status()
    meta = response.json()["meta_info"]
    tiers = meta.get("cached_tokens_details") or {}
    return {
        "ids": [entry[1] for entry in meta["output_token_logprobs"]],
        "logprobs": [entry[0] for entry in meta["output_token_logprobs"]],
        "margins": [top[0][0] - top[1][0] for top in meta["output_top_logprobs"]],
        "cached": meta["cached_tokens"],
        "device": tiers.get("device", 0),
        "host": tiers.get("host", 0),
        "storage": tiers.get("storage", 0),
    }


def flush_cache() -> None:
    # Deferred until the scheduler is fully idle, storage backups included.
    response = requests.post(
        f"{BASE_URL}/flush_cache", params={"timeout": 60}, timeout=120
    )
    response.raise_for_status()


def two_passes(prompts: dict, extra_key: str | None = None) -> dict:
    """Reads every prompt, then reads each again from the cache the first
    pass filled, and returns the second reads."""
    for ids in prompts.values():
        generate(ids, extra_key)
    return {name: generate(ids, extra_key) for name, ids in prompts.items()}


def compile_counts(baseline: dict) -> dict:
    """Serving compiles and compile cache loads since ``baseline``, over ranks."""
    deltas = diff_recompilation_snapshots(
        baseline[BASE_URL], fetch_recompilation_snapshot(BASE_URL)
    )
    keys = (
        "tpu_heavy_serving_compiles",
        "tpu_eager_serving_compiles",
        "tpu_serving_compiles",
        "tpu_serving_cache_loads",
    )
    return {key: sum(rank[key] for rank in deltas) for key in keys}


def metric(name: str, label: str = "") -> float:
    text = requests.get(f"{BASE_URL}/metrics", timeout=30).text
    return sum(
        float(line.rsplit(" ", 1)[1])
        for line in text.splitlines()
        if line.startswith(name) and label in line
    )


def read_failures(name: str, reference: dict, read: dict, *, exact: bool) -> list:
    """How ``read`` departs from ``reference``: at all when ``exact``, else past
    the prefill-vs-decode floor or by a flip off a near-tie."""
    floor = 0.0 if exact else PREFILL_DECODE_FLOOR
    for pos, (want, got) in enumerate(zip(reference["ids"], read["ids"])):
        if want != got:
            margin = reference["margins"][pos]
            if exact or margin > TIE_MARGIN:
                return [
                    f"{name}: token {pos} is {got}, the reference read {want} "
                    f"at a top-2 margin of {margin:.3f}"
                ]
            # A flip at a near-tie; the two reads part from here on.
            return []
        delta = abs(read["logprobs"][pos] - reference["logprobs"][pos])
        if delta > floor:
            return [
                f"{name}: token {pos} logprob {read['logprobs'][pos]:.4f} against "
                f"{reference['logprobs'][pos]:.4f} (|delta| {delta:.4f} > {floor})"
            ]
    return []


def restore_failures(reads: dict, restored: dict) -> list:
    """Every way the reads from storage fall short of the device reads."""
    failures = []
    for name, read in restored.items():
        device, cached = reads["device"][name], reads["cached"][name]
        if read["device"] or read["host"]:
            failures.append(
                f"{name}: {read['device']} device and {read['host']} host "
                "tokens after a flush, so the read did not come from storage"
            )
        if not read["storage"] or read["storage"] != device["cached"]:
            failures.append(
                f"{name}: {read['storage']} storage tokens against the "
                f"{device['cached']} the device read of the prompt hit"
            )
        else:
            failures += read_failures(name, device, read, exact=True)
        if read["storage"] == cached["cached"]:
            failures += read_failures(
                f"{name} (first server)", cached, read, exact=True
            )
        failures += read_failures(name, reads["cold"][name], read, exact=False)
    return failures


def summarize(reads: dict, restored: dict) -> None:
    for name, read in restored.items():
        cold = reads["cold"][name]
        flip = next(
            (pos for pos, (a, b) in enumerate(zip(cold["ids"], read["ids"])) if a != b),
            None,
        )
        agree = len(cold["ids"]) if flip is None else flip
        delta = max(
            (
                abs(a - b)
                for a, b in zip(cold["logprobs"][:agree], read["logprobs"][:agree])
            ),
            default=0.0,
        )
        print(
            f"[l3] {name}: prompt {len(reads['prompts'][name])}, storage "
            f"{read['storage']} (device read {reads['device'][name]['cached']}, "
            f"first server {reads['cached'][name]['cached']}); tokens "
            f"{'=' if read['ids'] == reads['device'][name]['ids'] else '!='} device "
            f"read, {'=' if read['ids'] == reads['cached'][name]['ids'] else '!='} "
            "first server; vs cold: "
            + (
                "identical"
                if flip is None
                else f"flip at {flip}, cold margin {cold['margins'][flip]:.3f}"
            )
            + f", max |dlogprob| {delta:.4f}",
            flush=True,
        )


class TestKimiK31FourLayerHiCacheL3(TPULauncherTestCase):
    config_module = CONFIG_MODULE
    base_url = BASE_URL

    @classmethod
    def setUpClass(cls):
        # No class-wide server: the test starts two in turn.
        unittest.TestCase.setUpClass()

    def serve(self, storage_dir: str) -> None:
        cls = type(self)
        cls._launcher = self._start_launcher(
            self.config_module,
            {
                "SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR": storage_dir,
                "SGLANG_TPU_CHECK_RECOMPILATION": "1",
            },
        )
        try:
            wait_for_health(
                self.base_url,
                self.health_timeout,
                process=cls._launcher.process,
                endpoint=self.health_endpoint,
                tag=self.tag,
            )
        except BaseException:
            self._stop_launcher()
            raise

    def first_server_reads(self) -> dict:
        shared = _tokens(2, 2000)
        prompts = {
            "long": _tokens(1, 3000),
            "fork-a": shared + _tokens(3, 300),
            "fork-b": shared + _tokens(4, 300),
            "turn-1": _tokens(5, 1500),
        }
        cold = {name: generate(ids, f"cold-{name}") for name, ids in prompts.items()}
        for turn, seed in ((2, 6), (3, 7)):
            previous = f"turn-{turn - 1}"
            name = f"turn-{turn}"
            prompts[name] = (
                prompts[previous] + cold[previous]["ids"] + _tokens(seed, 400)
            )
            cold[name] = generate(prompts[name], f"cold-{name}")
        for name, read in cold.items():
            self.assertEqual(read["cached"], 0, f"cold {name} read hit the cache")
        # The shared namespace: writes every prefix through to the files.
        cached = two_passes(prompts)
        return {"prompts": prompts, "cold": cold, "cached": cached}

    def test_prefixes_restore_from_storage_after_a_restart(self):
        scratch = os.environ.get("K31_L3_SCRATCH") or tempfile.mkdtemp(prefix="k31-l3-")
        storage = os.path.join(scratch, "storage")
        os.makedirs(storage, exist_ok=True)

        self.serve(storage)
        reads = self.first_server_reads()
        baseline = {BASE_URL: fetch_recompilation_snapshot(BASE_URL)}
        two_passes(reads["prompts"], "repeat")
        flush_cache()
        counts = {"first": compile_counts(baseline)}
        compiles = check_no_serving_recompilation(
            BASE_URL, baseline=baseline, only_heavy=True, fail_on_cache_load=False
        )
        backed_up = metric("sglang:backuped_tokens_total")
        self._stop_launcher()
        files = [f for f in os.listdir(storage) if f.endswith(".bin")]
        print(
            f"[l3] first server backed up {backed_up:.0f} tokens to {len(files)} files"
        )
        self.assertTrue(files)

        self.serve(storage)
        reads["device"] = two_passes(reads["prompts"], "device")
        flush_cache()
        baseline = {BASE_URL: fetch_recompilation_snapshot(BASE_URL)}
        restored = {}
        for name, ids in reads["prompts"].items():
            flush_cache()
            restored[name] = generate(ids)
        counts["second"] = compile_counts(baseline)
        compiles += check_no_serving_recompilation(
            BASE_URL, baseline=baseline, only_heavy=True, fail_on_cache_load=False
        )
        storage_hits = metric("sglang:cached_tokens_total", 'cache_source="storage"')
        queried = metric("sglang:storage_prefetch_hit_tokens_total")
        prefetched = metric("sglang:prefetched_tokens_total")
        print(
            f"[l3] second server: {storage_hits:.0f} storage-hit tokens, "
            f"{queried:.0f} queried hits, {prefetched:.0f} prefetched tokens"
        )
        with open(os.path.join(scratch, "reads.json"), "w") as f:
            json.dump({**reads, "restored": restored}, f)
        print(f"[l3] compiles: {counts}")
        summarize(reads, restored)
        self.assertEqual(restore_failures(reads, restored), [])
        self.assertEqual(compiles, [])


if __name__ == "__main__":
    unittest.main()
