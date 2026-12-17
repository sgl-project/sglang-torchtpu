# SPDX-License-Identifier: Apache-2.0
"""Generalized VERIFY_TOP1 / HEAD_TOP1_PALLAS / HEAD_TOP1_LOCAL_ROWS tests.

Covers real production greedy (SGLANG_SIMULATE_ACC_LEN == 0, temperature == 0),
strict non-greedy (temp > 0) fallback under BOTH real serving and simulation,
mixed greedy + non-greedy batches, logprobs / penalties / grammar exclusions,
and compile-cache / specialization-key & warmup invariance.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardMode,
    LogitsOutputMode,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


def _make_req(
    *,
    temperature: float = 0.0,
    top_k: int = -1,
    top_p: float = 1.0,
    min_p: float = 0.0,
    min_new_tokens: int = 0,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    logit_bias: dict | None = None,
    json_schema: str | None = None,
    regex: str | None = None,
    ebnf: str | None = None,
    structural_tag: str | None = None,
    return_logprob: bool = False,
    top_logprobs_num: int = 0,
    token_ids_logprob: list[int] | None = None,
    grammar: object | None = None,
    custom_logit_processor: str | None = None,
):
    sp = SamplingParams(
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        min_new_tokens=min_new_tokens,
        repetition_penalty=repetition_penalty,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
        logit_bias=logit_bias,
        json_schema=json_schema,
        regex=regex,
        ebnf=ebnf,
        structural_tag=structural_tag,
    )
    return SimpleNamespace(
        sampling_params=sp,
        return_logprob=return_logprob,
        top_logprobs_num=top_logprobs_num,
        token_ids_logprob=token_ids_logprob,
        grammar=grammar,
        custom_logit_processor=custom_logit_processor,
    )


def _make_batch(
    reqs,
    *,
    return_logprob: bool = False,
    top_logprobs_nums: list[int] | None = None,
    token_ids_logprobs: list | None = None,
    has_grammar: bool = False,
    grammars: list | None = None,
    logit_bias: torch.Tensor | None = None,
    acc_additive_penalties: torch.Tensor | None = None,
    acc_scaling_penalties: torch.Tensor | None = None,
    penalizer_required: bool = False,
    has_custom_logit_processor: bool = False,
    sampling_mask_batch_indices: torch.Tensor | None = None,
    has_watermark_candidates: bool = False,
    is_tpu_sampled_in_batch: bool | None = None,
):
    top_ks = [r.sampling_params.top_k for r in reqs]
    temps = [r.sampling_params.temperature for r in reqs]
    info = SimpleNamespace(
        is_all_greedy=all(k <= 1 for k in top_ks),
        is_any_greedy=any(k <= 1 for k in top_ks),
        top_ks=torch.tensor(top_ks, dtype=torch.int32),
        temperatures=torch.tensor(temps, dtype=torch.float32).view(-1, 1),
        real_batch_size=len(reqs),
        logit_bias=logit_bias,
        acc_additive_penalties=acc_additive_penalties,
        acc_scaling_penalties=acc_scaling_penalties,
        penalizer_orchestrator=(
            SimpleNamespace(is_required=penalizer_required)
            if penalizer_required
            else None
        ),
        has_custom_logit_processor=has_custom_logit_processor,
        custom_logit_processor=None,
        grammars=grammars,
        sampling_mask_batch_indices=sampling_mask_batch_indices,
        has_watermark_candidates=has_watermark_candidates,
        watermark_enabled=None,
    )
    batch = SimpleNamespace(
        reqs=reqs,
        sampling_info=info,
        return_logprob=return_logprob,
        top_logprobs_nums=top_logprobs_nums,
        token_ids_logprobs=token_ids_logprobs,
        has_grammar=has_grammar,
    )
    if is_tpu_sampled_in_batch is not None:
        batch.is_tpu_sampled_in_batch = is_tpu_sampled_in_batch
    return batch


def _make_worker(*, width: int | None = 1, simulate_acc_len: float = 0.0, dp: bool = False):
    from sglang_tpu.experimental.speculative.block_spec_worker import (
        TpuBlockSpecWorker,
    )

    worker = TpuBlockSpecWorker.__new__(TpuBlockSpecWorker)
    worker._verify_top_k_width = width
    worker._simulate_acc_len = simulate_acc_len
    worker._simulate_real_tokens = simulate_acc_len > 0
    worker._sim_accept_on_device = False
    worker._dp_attention = dp
    worker._dp_step_sampled = False
    worker._accept_in_writer = True
    worker._target_has_linear_attn = False
    worker._sim_accept_compiled = lambda pbs: True
    worker._b_bucketer = lambda: SimpleNamespace(buckets=[1, 2, 4])
    worker.num_verify_rows = 6
    worker.num_drafts = 5
    worker.device = torch.device("cpu")
    worker._rng_step = torch.zeros((1,), dtype=torch.int64)
    worker._block_verification = False
    return worker


def _bucket_from_batch(batch, *, pbs: int = 2):
    from sglang_tpu.experimental.speculative.spec_types import BucketState, SpecState
    from sglang_tpu.sampler import can_use_greedy_top1

    sampled = not batch.sampling_info.is_all_greedy
    eligible = False if sampled else can_use_greedy_top1(batch, batch.sampling_info)
    state = SpecState(
        bonus_tokens=torch.zeros((pbs,), dtype=torch.int64),
        seq_lens=torch.full((pbs,), 10, dtype=torch.int64),
        req_pool_indices=torch.arange(1, pbs + 1, dtype=torch.int64),
    )
    return BucketState(
        key=state.req_pool_indices,
        state=state,
        live_mask=torch.ones((pbs,), dtype=torch.bool),
        temperatures=torch.ones((pbs,), dtype=torch.float32) if sampled else None,
        top_ks=torch.full((pbs,), 1 << 30, dtype=torch.int32) if sampled else None,
        greedy_top1_eligible=eligible,
    )


_REAL_GREEDY_PALLAS_PARITY = textwrap.dedent(
    """
    import os
    os.environ["JAX_PLATFORMS"] = "cpu"
    _flags = os.environ.get("XLA_FLAGS", "").split()
    os.environ["XLA_FLAGS"] = " ".join(
        [f for f in _flags if not f.startswith("--xla_force_host_platform_device_count")]
        + ["--xla_force_host_platform_device_count=8"]
    )
    import jax
    import jax.numpy as jnp
    import numpy as np
    import torch
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.models.deepseek_v41 import vocab_parallel_head as vph
    from sglang_tpu.models.deepseek_v41.kernels import fp8_lmhead_top1 as phead
    from sglang_tpu.experimental.speculative import spec_ops

    world = 8
    vocab = world * 512  # 4096 vocab, 512 per rank (exact tile_n=512)
    width = 256
    bs, n_drafts = 2, 5
    rows = bs * (n_drafts + 1)  # 12 verify rows

    rng = np.random.default_rng(42)
    w = rng.standard_normal((vocab, width)).astype(np.float32) * 0.05
    # Cross-shard tie: lowest global ID must win identically on full logits & Pallas top-1.
    shard = vocab // world
    lo, hi = shard + 17, 6 * shard + 9
    w[hi] = w[lo]
    w8, scale = vph.quantize_slice_fp8(torch.from_numpy(w).bfloat16())

    # Pack per-rank FP8 slices for the Pallas kernel.
    w8_shards = w8.view(world, shard, width)
    sc_shards = scale.view(world, shard)
    w_packed_list, ws_packed_list = [], []
    for r in range(world):
        wp, wsp = phead.pack_fp8_head_slice_torch(
            w8_shards[r], sc_shards[r], tile_n=512, k_major_tiled=True
        )
        w_packed_list.append(wp)
        ws_packed_list.append(wsp)
    w_packed = torch.cat(w_packed_list, dim=0)
    ws_packed = torch.cat(ws_packed_list, dim=0)

    mesh = Mesh(np.array(jax.devices()[:world]), (vph._AXIS,))
    put = lambda a, *s: jax.device_put(a, NamedSharding(mesh, P(*s)))
    ws = put(jnp.asarray(w8.float().numpy()).astype(jnp.float8_e4m3fn), vph._AXIS, None)
    ss = put(jnp.asarray(scale.numpy()), vph._AXIS)
    wp_j = put(
        jnp.asarray(w_packed.float().numpy()).astype(jnp.float8_e4m3fn),
        vph._AXIS,
        None,
        None,
    )
    wsp_j = put(jnp.asarray(ws_packed.numpy()), vph._AXIS)

    x_local = rng.standard_normal((rows, width)).astype(np.float32)
    x_local[2] = w[lo] * 40.0  # force exact cross-shard tie on verify row 2
    x_rep = np.tile(x_local, (world, 1))
    xs = put(jnp.asarray(x_rep, jnp.bfloat16), vph._AXIS, None)

    full_logits = np.asarray(
        jax.jit(vph.make_head_fp8(mesh, world, vocab, tp=world))(xs, ws, ss),
        np.float32,
    )[:rows]
    pallas_vals, pallas_ids = jax.jit(
        phead.make_pallas_head_fp8_top1(
            mesh, world, vocab, width, tile_n=512, k_major_tiled=True, interpret=True
        )
    )(xs, wp_j, wsp_j)
    pallas_ids = np.asarray(pallas_ids)[:rows]
    pallas_vals = np.asarray(pallas_vals)[:rows]

    # Exact argmax + max parity between Pallas top-1 and full FP8 logits.
    np.testing.assert_array_equal(pallas_ids[:, 0], full_logits.argmax(-1))
    np.testing.assert_array_equal(pallas_vals[:, 0], full_logits.max(-1))
    assert pallas_ids[2, 0] == lo, (pallas_ids[2, 0], lo)

    # Feed BOTH into real target-verify greedy acceptance (SGLANG_SIMULATE_ACC_LEN=0):
    # req 0 matches first 3 drafts then diverges; req 1 matches all 5 drafts.
    argmax_2d = torch.from_numpy(pallas_ids[:, 0]).view(bs, n_drafts + 1)
    draft_tokens = argmax_2d[:, :n_drafts].clone().to(spec_ops.spec_int_dtype())
    draft_tokens[0, 3] = (draft_tokens[0, 3] + 1) % vocab  # mismatch at position 3
    num_verify_drafts = torch.tensor([n_drafts, n_drafts], dtype=torch.int32)
    seq_lens = torch.tensor([100, 200], dtype=spec_ops.spec_int_dtype())
    live_mask = torch.tensor([True, True], dtype=torch.bool)

    acc_full = spec_ops._accept_greedy_body(
        torch.from_numpy(full_logits), draft_tokens, num_verify_drafts, seq_lens, live_mask
    )
    acc_top1 = spec_ops._accept_greedy_top_k_body(
        torch.from_numpy(pallas_ids).to(torch.int32),
        draft_tokens,
        num_verify_drafts,
        seq_lens,
        live_mask,
    )
    for field in acc_full._fields:
        a, b = getattr(acc_full, field), getattr(acc_top1, field)
        assert torch.equal(a, b), (field, a, b)
    assert acc_top1.num_correct_drafts.tolist() == [3, 5]
    assert acc_top1.bonus_tokens[0].item() == int(argmax_2d[0, 3].item())
    assert acc_top1.bonus_tokens[1].item() == int(argmax_2d[1, 5].item())
    print("REAL_GREEDY_PALLAS_PARITY_OK")
    """
)


class TestGeneralizedHeadTop1(CustomTestCase):
    # Test 1: Real greedy (SGLANG_SIMULATE_ACC_LEN=0, temp=0, no logprobs/penalties/grammar)
    # engages HEAD_TOP1_PALLAS / HEAD_TOP1_LOCAL_ROWS and matches full-logits argmax 100%,
    # including verify accept & bonus-token parity.
    def test_1_real_greedy_engages_top1_and_matches_full_logits_accept(self):
        from sglang.srt.environ import envs as core_envs
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import vocab_parallel_head as vph
        from sglang_tpu.sampler import can_use_greedy_top1

        with (
            core_envs.SGLANG_SIMULATE_ACC_LEN.override(0.0),
            tpu_envs.SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8.override(True),
            tpu_envs.SGLANG_TPU_DSV41_VERIFY_TOP1.override(True),
            tpu_envs.SGLANG_TPU_DSV41_HEAD_TOP1_LOCAL_ROWS.override(True),
            tpu_envs.SGLANG_TPU_DSV41_HEAD_TOP1_PALLAS.override(True),
        ):
            self.assertTrue(vph.verify_top1_wanted())
            local_rows = vph._top1_local_rows(world=8, tp=8)
            self.assertTrue(local_rows)
            self.assertTrue(vph._top1_pallas(world=8, tp=8, local_rows=local_rows))

        batch = _make_batch([_make_req(temperature=0.0), _make_req(temperature=0.0)])
        self.assertTrue(can_use_greedy_top1(batch))
        self.assertTrue(vph.can_use_greedy_top1(batch))

        worker = _make_worker(width=1, simulate_acc_len=0.0)
        bucket = _bucket_from_batch(batch, pbs=2)
        draft_result = SimpleNamespace(
            draft_tokens=torch.tensor(
                [[10, 20, 30, 40, 50], [1, 2, 3, 4, 5]], dtype=torch.int64
            ),
            num_verify_drafts=torch.tensor([5, 5], dtype=torch.int32),
            draft_candidates=None,
            draft_logits=None,
        )
        self.assertIs(
            worker._verify_logits_output_mode(bucket, draft_result),
            LogitsOutputMode.DISTRIBUTED_TOP_K,
        )

        # Verify TpuSpecWorker._accept handles width-1 top_ids directly in real greedy serving!
        full_logits = torch.full((12, 64), -10.0, dtype=torch.float32)
        targets = [10, 20, 99, 40, 50, 60, 1, 2, 3, 4, 5, 6]
        for row_idx, tok in enumerate(targets):
            full_logits[row_idx, tok % 64] = 5.0
        top1_ids = torch.argmax(full_logits, dim=-1, keepdim=True).to(torch.int32)
        self.assertEqual(tuple(top1_ids.shape), (12, 1))

        logits_full = SimpleNamespace(
            has_next_token_global_top_k=False,
            next_token_logits=full_logits,
        )
        logits_top1 = SimpleNamespace(
            has_next_token_global_top_k=True,
            next_token_global_top_k_logits=torch.full((12, 1), 5.0),
            next_token_global_top_k_token_ids=top1_ids,
        )
        acc_full = worker._accept(bucket, draft_result, logits_full)
        acc_top1 = worker._accept(bucket, draft_result, logits_top1)
        for field in acc_full._fields:
            self.assertTrue(
                torch.equal(getattr(acc_full, field), getattr(acc_top1, field)),
                field,
            )

        # Subprocess parity: real Pallas FP8 LM head top-1 kernel vs full FP8 head + accept.
        proc = subprocess.run(
            [sys.executable, "-c", _REAL_GREEDY_PALLAS_PARITY],
            capture_output=True,
            text=True,
            timeout=900,
            stdin=subprocess.DEVNULL,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        self.assertIn("REAL_GREEDY_PALLAS_PARITY_OK", proc.stdout, proc.stderr[-3000:])

    # Test 2: Non-greedy (temp > 0) falls back to full logits BOTH with
    # SGLANG_SIMULATE_ACC_LEN=0 AND SGLANG_SIMULATE_ACC_LEN=3.5.
    def test_2_non_greedy_falls_back_to_full_logits_real_and_simulated(self):
        from sglang.srt.environ import envs as core_envs
        from sglang_tpu.sampler import can_use_greedy_top1

        no_cands = SimpleNamespace(draft_candidates=None)
        with_cands = SimpleNamespace(draft_candidates=(object(), object()))

        for temp in (0.01, 0.6, 1.0):
            batch = _make_batch([_make_req(temperature=temp)])
            self.assertFalse(can_use_greedy_top1(batch), f"temp={temp}")
            bucket = _bucket_from_batch(batch, pbs=1)
            self.assertFalse(bucket.greedy_top1_eligible)

            for acc_len in (0.0, 3.5):
                with (
                    core_envs.SGLANG_SIMULATE_ACC_LEN.override(acc_len),
                    core_envs.SGLANG_SIMULATE_ACC_TOKEN_MODE.override(
                        "real-draft-token"
                    ),
                ):
                    worker = _make_worker(width=1, simulate_acc_len=acc_len)
                    self.assertIs(
                        worker._verify_logits_output_mode(bucket, no_cands),
                        LogitsOutputMode.FULL_VOCAB,
                        (temp, acc_len),
                    )
                    self.assertIs(
                        worker._verify_logits_output_mode(bucket, with_cands),
                        LogitsOutputMode.FULL_VOCAB,
                        (temp, acc_len),
                    )
                    self.assertFalse(
                        worker._verify_reads_top_k(greedy=False, candidates=False)
                    )
                    self.assertFalse(
                        worker._verify_reads_top_k(greedy=False, candidates=True)
                    )

        # Unnormalized mock request with temp > 0 and top_k=-1 is also rejected.
        unnorm_req = SimpleNamespace(
            sampling_params=SimpleNamespace(temperature=0.7, top_k=-1)
        )
        unnorm_batch = SimpleNamespace(
            reqs=[unnorm_req],
            sampling_info=SimpleNamespace(is_all_greedy=True),
            return_logprob=False,
            has_grammar=False,
        )
        self.assertFalse(can_use_greedy_top1(unnorm_batch))

    # Test 3: Mixed batch (req0 temp=0, req1 temp=0.6) falls back to full logits.
    def test_3_mixed_batch_falls_back_to_full_logits(self):
        from sglang_tpu.sampler import can_use_greedy_top1

        mixed = _make_batch(
            [_make_req(temperature=0.0), _make_req(temperature=0.6)]
        )
        self.assertFalse(mixed.sampling_info.is_all_greedy)
        self.assertTrue(mixed.sampling_info.is_any_greedy)
        self.assertFalse(can_use_greedy_top1(mixed))

        bucket = _bucket_from_batch(mixed, pbs=2)
        no_cands = SimpleNamespace(draft_candidates=None)
        for acc_len in (0.0, 3.5):
            worker = _make_worker(width=1, simulate_acc_len=acc_len)
            self.assertIs(
                worker._verify_logits_output_mode(bucket, no_cands),
                LogitsOutputMode.FULL_VOCAB,
                acc_len,
            )

        # Also check DP8 mixed ranks: local rank greedy, peer rank sampled -> FULL_VOCAB.
        greedy_local = _make_batch(
            [_make_req(temperature=0.0)], is_tpu_sampled_in_batch=True
        )
        dp_worker = _make_worker(width=1, simulate_acc_len=0.0, dp=True)
        dp_worker._dp_step_sampled = True
        self.assertIs(
            dp_worker._verify_logits_output_mode(
                _bucket_from_batch(greedy_local, pbs=1), no_cands
            ),
            LogitsOutputMode.FULL_VOCAB,
        )

    # Test 4: temp=0 with return_logprob, top_logprobs_num, penalties, min_new_tokens,
    # logit_bias, custom_logit_processor, or grammar forces full logits.
    def test_4_greedy_with_logprobs_penalties_or_grammar_forces_full_logits(self):
        from sglang_tpu.sampler import can_use_greedy_top1

        ineligible_cases = {
            "batch_return_logprob": _make_batch(
                [_make_req(temperature=0.0)], return_logprob=True
            ),
            "req_return_logprob": _make_batch(
                [_make_req(temperature=0.0, return_logprob=True)]
            ),
            "batch_top_logprobs_nums": _make_batch(
                [_make_req(temperature=0.0)], top_logprobs_nums=[5]
            ),
            "req_top_logprobs_num": _make_batch(
                [_make_req(temperature=0.0, top_logprobs_num=5)]
            ),
            "token_ids_logprob": _make_batch(
                [_make_req(temperature=0.0, token_ids_logprob=[42])]
            ),
            "repetition_penalty": _make_batch(
                [_make_req(temperature=0.0, repetition_penalty=1.1)]
            ),
            "presence_penalty": _make_batch(
                [_make_req(temperature=0.0, presence_penalty=0.5)]
            ),
            "frequency_penalty": _make_batch(
                [_make_req(temperature=0.0, frequency_penalty=0.2)]
            ),
            "min_new_tokens": _make_batch(
                [_make_req(temperature=0.0, min_new_tokens=8)]
            ),
            "penalizer_orchestrator_required": _make_batch(
                [_make_req(temperature=0.0)], penalizer_required=True
            ),
            "acc_additive_penalties": _make_batch(
                [_make_req(temperature=0.0)],
                acc_additive_penalties=torch.zeros((1, 16)),
            ),
            "acc_scaling_penalties": _make_batch(
                [_make_req(temperature=0.0)],
                acc_scaling_penalties=torch.ones((1, 16)),
            ),
            "batch_logit_bias": _make_batch(
                [_make_req(temperature=0.0)], logit_bias=torch.zeros((1, 16))
            ),
            "req_logit_bias": _make_batch(
                [_make_req(temperature=0.0, logit_bias={7: -10.0})]
            ),
            "custom_logit_processor_flag": _make_batch(
                [_make_req(temperature=0.0)], has_custom_logit_processor=True
            ),
            "req_custom_logit_processor": _make_batch(
                [_make_req(temperature=0.0, custom_logit_processor="my_proc")]
            ),
            "batch_has_grammar": _make_batch(
                [_make_req(temperature=0.0)], has_grammar=True
            ),
            "info_grammars": _make_batch(
                [_make_req(temperature=0.0)], grammars=[object()]
            ),
            "req_grammar": _make_batch(
                [_make_req(temperature=0.0, grammar=object())]
            ),
            "req_json_schema": _make_batch(
                [_make_req(temperature=0.0, json_schema='{"type":"object"}')]
            ),
            "req_regex": _make_batch(
                [_make_req(temperature=0.0, regex="[0-9]+")]
            ),
            "req_ebnf": _make_batch(
                [_make_req(temperature=0.0, ebnf='root ::= "a"')]
            ),
            "sampling_mask": _make_batch(
                [_make_req(temperature=0.0)],
                sampling_mask_batch_indices=torch.tensor([0]),
            ),
            "watermark": _make_batch(
                [_make_req(temperature=0.0)], has_watermark_candidates=True
            ),
        }
        no_cands = SimpleNamespace(draft_candidates=None)
        worker_real = _make_worker(width=1, simulate_acc_len=0.0)
        worker_sim = _make_worker(width=1, simulate_acc_len=3.5)

        for name, batch in ineligible_cases.items():
            with self.subTest(case=name):
                self.assertFalse(can_use_greedy_top1(batch), name)
                bucket = _bucket_from_batch(batch, pbs=1)
                self.assertFalse(bucket.greedy_top1_eligible, name)
                self.assertIs(
                    worker_real._verify_logits_output_mode(bucket, no_cands),
                    LogitsOutputMode.FULL_VOCAB,
                    name,
                )
                self.assertIs(
                    worker_sim._verify_logits_output_mode(bucket, no_cands),
                    LogitsOutputMode.FULL_VOCAB,
                    name,
                )

    # Test 5: Compile-cache key & warmup invariance (greedy vs full-logits modes have
    # distinct specialization keys, warmups cover both modes + width-1 greedy accept,
    # and VERIFY_TOP1 toggles the kernel compile-cache digest).
    def test_5_compile_cache_key_and_warmup_invariance(self):
        from sglang_tpu import compile_cache
        from sglang_tpu.compilation.decoder_compile_policy import (
            DecoderTpuCompilePolicy,
        )
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.experimental.compilation.block_compile_policy import (
            TpuBlockSpecDecodeCompilePolicyMixin,
        )
        from sglang_tpu.experimental.speculative import base_spec_worker as bsw_base

        # 5a. Distinct direct-compile specialization keys for greedy top-1 vs full logits.
        policy = SimpleNamespace(_compiles_logits_processor=lambda: True)
        input_ids = torch.zeros((12,), dtype=torch.int32)
        fb_full = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            batch_size=2,
            logits_output_mode=LogitsOutputMode.FULL_VOCAB,
        )
        fb_top1 = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            batch_size=2,
            logits_output_mode=LogitsOutputMode.DISTRIBUTED_TOP_K,
        )
        k_full = DecoderTpuCompilePolicy._direct_compile_specialization_key(
            policy, None, input_ids, None, fb_full
        )
        k_top1 = DecoderTpuCompilePolicy._direct_compile_specialization_key(
            policy, None, input_ids, None, fb_top1
        )
        self.assertNotEqual(k_full, k_top1)
        self.assertEqual(k_full[-1], LogitsOutputMode.FULL_VOCAB)
        self.assertEqual(k_top1[-1], LogitsOutputMode.DISTRIBUTED_TOP_K)

        # 5b. Target verify warmup modes: BOTH modes warmed at width=1; FULL_VOCAB only at None.
        target_policy_on = SimpleNamespace(
            is_draft_worker=False, _distributed_top_k_width=lambda: 1
        )
        target_policy_off = SimpleNamespace(
            is_draft_worker=False, _distributed_top_k_width=lambda: None
        )
        self.assertEqual(
            TpuBlockSpecDecodeCompilePolicyMixin.target_verify_logits_output_modes(
                target_policy_on
            ),
            (LogitsOutputMode.FULL_VOCAB, LogitsOutputMode.DISTRIBUTED_TOP_K),
        )
        self.assertEqual(
            TpuBlockSpecDecodeCompilePolicyMixin.target_verify_logits_output_modes(
                target_policy_off
            ),
            (LogitsOutputMode.FULL_VOCAB,),
        )

        # 5c. _one_launch_modes warms both FULL_VOCAB and DISTRIBUTED_TOP_K at width=1.
        worker_real = _make_worker(width=1, simulate_acc_len=0.0)
        worker_sim = _make_worker(width=1, simulate_acc_len=3.5)
        tp = SimpleNamespace(
            target_verify_logits_output_modes=lambda: (
                LogitsOutputMode.FULL_VOCAB,
                LogitsOutputMode.DISTRIBUTED_TOP_K,
            )
        )
        self.assertEqual(
            worker_real._one_launch_modes(tp),
            [LogitsOutputMode.FULL_VOCAB, LogitsOutputMode.DISTRIBUTED_TOP_K],
        )
        self.assertEqual(
            worker_sim._one_launch_modes(tp),
            [LogitsOutputMode.FULL_VOCAB, LogitsOutputMode.DISTRIBUTED_TOP_K],
        )

        # 5d. _fused_accept_warm_set covers greedy_top_k (real) and both sim_top_k + sim_logits (sim).
        self.assertEqual(
            {v for v, _ in worker_real._fused_accept_warm_set()},
            {"greedy_top_k"},
        )
        self.assertEqual(
            {v for v, _ in worker_sim._fused_accept_warm_set()},
            {"sim_top_k", "sim_logits"},
        )

        # 5e. _warmup_greedy_top1_accept warms accept_greedy_top_k_step with width=1 for every bucket.
        worker_real.verify_widths = lambda: (6,)
        worker_real._device_int_zeros = lambda n: torch.zeros((n,), dtype=torch.int64)
        warmed_shapes = []
        with mock.patch.object(
            bsw_base,
            "warmup_compiled_op",
            side_effect=lambda op, top_ids, *rest: warmed_shapes.append(
                (op, tuple(top_ids.shape), top_ids.dtype)
            ),
        ):
            worker_real._warmup_greedy_top1_accept()
        self.assertEqual(
            warmed_shapes,
            [
                (bsw_base.accept_greedy_top_k_step, (6, 1), torch.int32),
                (bsw_base.accept_greedy_top_k_step, (12, 1), torch.int32),
                (bsw_base.accept_greedy_top_k_step, (24, 1), torch.int32),
            ],
        )

        # 5f. Kernel compile-cache digest isolates SGLANG_TPU_DSV41_VERIFY_TOP1.
        self.assertNotIn(
            "SGLANG_TPU_DSV41_VERIFY_TOP1", compile_cache._ENV_FIELDS_NOT_KEYED
        )
        with tpu_envs.SGLANG_TPU_DSV41_VERIFY_TOP1.override(True):
            d_on = compile_cache.tpu_kernel_inputs_digest()
        with tpu_envs.SGLANG_TPU_DSV41_VERIFY_TOP1.override(False):
            d_off = compile_cache.tpu_kernel_inputs_digest()
        self.assertNotEqual(d_on, d_off)

    # Test 6: Audit Finding #4 (dspark.py BF16 draft head fallback guard) &
    # Audit Finding #5 (dspark_main_proj_tp8.py docstring hygiene).
    def test_6_dspark_bf16_draft_guard_and_docstring_hygiene(self):
        from pathlib import Path

        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import (
            dspark,
            dspark_main_proj_tp8,
            vocab_parallel_head as vph,
        )

        head = vph.VocabParallelLMHead.__new__(vph.VocabParallelLMHead)
        torch.nn.Module.__init__(head)
        head.weight = torch.nn.Parameter(torch.zeros((8, 4), dtype=torch.bfloat16))
        head.weight_fp8 = torch.zeros((8, 4), dtype=torch.float8_e4m3fn)
        head.weight_fp8_scale = torch.ones((8,), dtype=torch.float32)

        calls = []
        head.head_op = lambda x, w: calls.append("bf16") or torch.zeros(
            (x.shape[0], 8), dtype=torch.bfloat16
        )
        head.head_op_fp8 = lambda x, w, s: calls.append("fp8") or torch.zeros(
            (x.shape[0], 8), dtype=torch.bfloat16
        )

        draft = SimpleNamespace(
            lm_head=head,
            collapse_hc_head=lambda x: x,
            stages=[SimpleNamespace(norm=lambda x: x)],
            _use_fp32_lm_head=False,
        )
        hidden = torch.zeros((2, 4), dtype=torch.bfloat16)

        cases = [
            # (MARKOV_FP8_HEAD, DRAFT_BF16_LOGITS) -> expected head path
            ((False, False), "bf16"),  # Finding #4: MARKOV_FP8_HEAD=0 forces BF16
            ((False, True), "bf16"),
            ((True, True), "bf16"),
            ((True, False), "fp8"),
        ]
        for (markov_fp8, draft_bf16), want in cases:
            calls.clear()
            with (
                tpu_envs.SGLANG_TPU_DSV41_MARKOV_FP8_HEAD.override(markov_fp8),
                tpu_envs.SGLANG_TPU_DSV41_DRAFT_BF16_LOGITS.override(draft_bf16),
            ):
                dspark.tpu_compute_base_logits(draft, hidden)
            self.assertEqual(calls, [want], (markov_fp8, draft_bf16))

        # Finding #5: zero stray XLA CLI flag references in dspark_main_proj_tp8.py.
        src = Path(dspark_main_proj_tp8.__file__).read_text()
        self.assertNotRegex(src, r"--xla_[a-z0-9_]+")


if __name__ == "__main__":
    unittest.main()
