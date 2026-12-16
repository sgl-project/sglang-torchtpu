# SPDX-License-Identifier: Apache-2.0
"""Gate 1 real-checkpoint parity test for the Muse Spark DFlash2 step kernels."""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import requests
from parameterized import parameterized

from benchmark.tpu.recipe.configs.muse_spark.agentx import config_for
from benchmark.tpu.recipe.configs.muse_spark.windowed_draft import (
    DRAFT_MODEL,
    default_dir,
    resolve_snapshot,
    write_windowed_draft,
)
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.tpu import RecipeLauncher, wait_for_health
from sglang.test.tpu.utils.kv_offload_probe import kv_offload_runner

register_tpu_ci(
    est_time=3600,
    suite="external-nightly-1host",
    nightly=True,
    labels=[
        "singlehost",
        "muse-spark-open-816b-a42b",
        "spec",
        "dflash",
        "prefix-cache",
        "kv-offload",
    ],
)

# Ratified Gate 1 parity bars for Muse Spark DFlash2 step kernels.
GREEDY_TOKEN_MATCH_MIN = 0.95
GREEDY_SLOT0_MATCH_MIN = 0.98
CANDIDATES_SHARED_MIN = 0.95

MIN_PROBED_STEPS = 200
# Health checks and the offload probe's traffic draw from the same budget.
PARITY_PROBE_STEPS = 1000
TP_WORLD_SIZE = 8
REPO_ROOT = Path(__file__).absolute().parents[3]
BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:30000")
HEALTH_TIMEOUT = float(os.environ.get("HEALTH_TIMEOUT", "5400"))

_FIXED_PROMPTS = (
    "Explain in step-by-step detail how a sliding-window attention cache maps logical "
    "token positions into physical 256-token pages on TPUv7x.",
    "Derive the closed-form solution for a linear-feedback recurrence and verify the "
    "first twelve terms numerically with full intermediate arithmetic.",
    "Write a thorough technical walkthrough of speculative decoding verification over "
    "candidate lattices, including greedy and top-k sampled acceptance rules.",
    "Trace the execution of a multi-rank tensor-parallel transformer block and explain "
    "why deterministic RNG seeds keep speculative proposals synchronized across ranks.",
)

_PARITY_LINE_RE = re.compile(
    r"\[dflash draft parity\] "
    r"rank=(?P<rank>\d+) "
    r"step=(?P<step>\d+) "
    r"live_rows=(?P<live_rows>\d+) "
    r"greedy=(?P<greedy>\d+) "
    r"token_matches=(?P<token_matches>-?\d+) "
    r"tokens=(?P<tokens>\d+) "
    r"candidates_shared=(?P<candidates_shared>\d+) "
    r"candidates=(?P<candidates>\d+) "
    r"digest=(?P<digest>-?\d+) "
    r"slot0_matches=(?P<slot0_matches>-?\d+) "
    r"slot0=(?P<slot0>\d+) "
    r"slot0_outside=(?P<slot0_outside>\d+) "
    r"slot0_gap_milli_max=(?P<slot0_gap_milli_max>\d+) "
    r"seq_len_min=(?P<seq_len_min>\d+) "
    r"seq_len_max=(?P<seq_len_max>\d+)"
)


class _ParityLine(NamedTuple):
    rank: int
    step: int
    live_rows: int
    greedy: int
    token_matches: int
    tokens: int
    candidates_shared: int
    candidates: int
    digest: int
    slot0_matches: int
    slot0: int
    slot0_outside: int
    slot0_gap_milli_max: int
    seq_len_min: int
    seq_len_max: int


def _ensure_windowed_draft() -> str:
    draft_dir = default_dir()
    if not (Path(draft_dir) / "config.json").is_file():
        write_windowed_draft(resolve_snapshot(DRAFT_MODEL), draft_dir)
    return draft_dir


def _build_config(*, simulate_acceptance: bool, hicache_reload: bool) -> dict:
    config = config_for(
        8,
        draft_model_path=_ensure_windowed_draft(),
        simulate_acceptance=simulate_acceptance,
        draft_mk=True,
    )
    config["runtime_env"]["SGLANG_TPU_DFLASH_DRAFT_PARITY_STEPS"] = str(
        PARITY_PROBE_STEPS
    )
    if hicache_reload:
        # Bound the device pool so kv_offload_runner's fillers evict the 2K probe.
        config["server_args"].update(
            {
                "context_length": 8192,
                "max_total_tokens": 8192,
                "swa_full_tokens_ratio": 1.0,
                "hicache_ratio": 3.0,
                "hicache_write_policy": "write_through",
                "enable_cache_report": True,
            }
        )
    return config


def _send_prompt(prompt: str, *, greedy: bool) -> dict:
    sampling_params: dict[str, object] = {
        "temperature": 0.0 if greedy else 0.7,
        "max_new_tokens": 450,
        "ignore_eos": True,
    }
    if not greedy:
        sampling_params["top_k"] = 64
    response = requests.post(
        f"{BASE_URL.rstrip('/')}/generate",
        json={"text": prompt, "sampling_params": sampling_params},
        timeout=900,
    )
    response.raise_for_status()
    return response.json()["meta_info"]


def _parse_parity_log(
    log_path: Path, *, offset: int
) -> dict[int, dict[int, _ParityLine]]:
    by_step: dict[int, dict[int, _ParityLine]] = {}
    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        f.seek(offset)
        for line in f:
            match = _PARITY_LINE_RE.search(line)
            if match is None:
                continue
            entry = _ParityLine(
                rank=int(match.group("rank")),
                step=int(match.group("step")),
                live_rows=int(match.group("live_rows")),
                greedy=int(match.group("greedy")),
                token_matches=int(match.group("token_matches")),
                tokens=int(match.group("tokens")),
                candidates_shared=int(match.group("candidates_shared")),
                candidates=int(match.group("candidates")),
                digest=int(match.group("digest")),
                slot0_matches=int(match.group("slot0_matches")),
                slot0=int(match.group("slot0")),
                slot0_outside=int(match.group("slot0_outside")),
                slot0_gap_milli_max=int(match.group("slot0_gap_milli_max")),
                seq_len_min=int(match.group("seq_len_min")),
                seq_len_max=int(match.group("seq_len_max")),
            )
            if entry.live_rows == 0:
                continue
            by_step.setdefault(entry.step, {})[entry.rank] = entry
    return by_step


class TestDflashPallasParity(CustomTestCase):
    """Gate 1 parity of the Muse Spark DFlash2 step kernels against draft forward."""

    def _assert_parity(
        self, by_step: dict[int, dict[int, _ParityLine]], *, greedy: bool
    ) -> None:
        self.assertGreaterEqual(
            len(by_step),
            MIN_PROBED_STEPS,
            f"expected at least {MIN_PROBED_STEPS} probed live steps, got {len(by_step)}",
        )
        expected_ranks = set(range(TP_WORLD_SIZE))
        sampled_steps = 0
        total_token_matches = 0
        total_tokens = 0
        total_slot0_matches = 0
        total_slot0 = 0
        total_slot0_outside = 0
        total_candidates_shared = 0
        total_candidates = 0

        for step, by_rank in sorted(by_step.items()):
            self.assertEqual(
                set(by_rank),
                expected_ranks,
                f"step {step} missing ranks: got {sorted(by_rank)}",
            )
            digests = {obs.digest for obs in by_rank.values()}
            self.assertEqual(
                len(digests),
                1,
                f"step {step} cross-rank digest divergence: {by_rank}",
            )
            ref = by_rank[0]
            # Drafts compare token by token only where both paths walk the argmax;
            # helper traffic (the offload probe) may use another sampling mode.
            if ref.greedy:
                total_token_matches += ref.token_matches
                total_tokens += ref.tokens
                total_slot0_matches += ref.slot0_matches
                total_slot0 += ref.slot0
                total_slot0_outside += ref.slot0_outside
            else:
                sampled_steps += 1
            total_candidates_shared += ref.candidates_shared
            total_candidates += ref.candidates

        self.assertGreater(total_candidates, 0)
        cand_overlap = total_candidates_shared / total_candidates
        self.assertGreaterEqual(
            cand_overlap,
            CANDIDATES_SHARED_MIN,
            f"candidate overlap {cand_overlap:.4f} < {CANDIDATES_SHARED_MIN}",
        )
        if greedy:
            self.assertGreater(total_tokens, 0)
            token_match = total_token_matches / total_tokens
            self.assertGreaterEqual(
                token_match,
                GREEDY_TOKEN_MATCH_MIN,
                f"greedy token match {token_match:.4f} < {GREEDY_TOKEN_MATCH_MIN}",
            )
            self.assertGreater(total_slot0, 0)
            slot0_match = total_slot0_matches / total_slot0
            self.assertGreaterEqual(
                slot0_match,
                GREEDY_SLOT0_MATCH_MIN,
                f"greedy slot-0 match {slot0_match:.4f} < {GREEDY_SLOT0_MATCH_MIN}",
            )
            self.assertEqual(
                total_slot0_outside,
                0,
                f"greedy slot-0 picks outside ref top-K: {total_slot0_outside}",
            )
        else:
            self.assertGreater(sampled_steps, 0, "no sampled draft step was probed")

    @parameterized.expand(
        [
            ("real_al_greedy", False, True, False),
            ("real_al_sampled", False, False, False),
            ("sim_al_greedy", True, True, False),
            ("sim_al_sampled", True, False, False),
            ("hicache_reload_greedy", False, True, True),
        ]
    )
    def test_gate1_parity(
        self,
        case_name: str,
        simulate_acceptance: bool,
        greedy: bool,
        hicache_reload: bool,
    ) -> None:
        config = _build_config(
            simulate_acceptance=simulate_acceptance, hicache_reload=hicache_reload
        )
        with tempfile.TemporaryDirectory(prefix=f"dflash-parity-{case_name}-") as tmp:
            tmp_dir = Path(tmp)
            cfg_path = tmp_dir / "config.json"
            log_path = tmp_dir / "server.log"
            cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

            launcher = RecipeLauncher(
                command=[
                    sys.executable,
                    "-u",
                    "-m",
                    "benchmark.tpu.launch_server",
                    "--config",
                    f"@{cfg_path}",
                    "--working-directory",
                    str(REPO_ROOT / "benchmark" / "tpu"),
                ],
                env={"PYTHONUNBUFFERED": "1"},
                cwd=str(REPO_ROOT),
                log_path=str(log_path),
                health_timeout=HEALTH_TIMEOUT,
                start_new_session=True,
                terminate_timeout=60,
                tag=f"dflash-pallas-parity-{case_name}",
            )
            try:
                launcher.start()
                wait_for_health(
                    BASE_URL,
                    timeout=HEALTH_TIMEOUT,
                    process=launcher.process,
                    endpoint="/health_generate",
                    tag=launcher.tag,
                )
                served_from = log_path.stat().st_size

                if hicache_reload:
                    runner = kv_offload_runner(
                        test_name=f"dflash-pallas-parity-{case_name}",
                        device_pool_tokens=8192,
                        page_size=256,
                        probe_tokens=2048,
                        hicache_ratio=3,
                        spec_decoding=True,
                    )
                    probe_result = runner(BASE_URL)
                    self.assertTrue(
                        probe_result["_passed"],
                        f"HiCache offload probe failed: {probe_result['_failures']}",
                    )

                with ThreadPoolExecutor(max_workers=2) as pool:
                    metas = list(
                        pool.map(
                            lambda prompt: _send_prompt(prompt, greedy=greedy),
                            _FIXED_PROMPTS,
                        )
                    )
                self.assertGreater(
                    sum(meta.get("spec_verify_ct", 0) for meta in metas), 0
                )
            finally:
                launcher.shutdown()

            by_step = _parse_parity_log(log_path, offset=served_from)
            self._assert_parity(by_step, greedy=greedy)


if __name__ == "__main__":
    unittest.main()
