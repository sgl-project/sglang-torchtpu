# SPDX-License-Identifier: Apache-2.0
"""The simulated top-1 verify: under real-draft-token simulation with the FP8 head,
the verify reads only each row's top-1.

- make_head_fp8_top1 over 8 and 16 ranks, attention TP 1 and 2 (subprocess with 16
  host devices): ids equal the argmax of make_head_fp8's [T, V] logits on the same
  mesh, values equal their max, bit for bit, including rows whose max is tied across
  shards and inside one shard (the lowest id wins, as torch.argmax);
- HEAD_TOP1_LOCAL_ROWS at tp == world: bitwise the exchange path when every rank
  holds the same rows (6/12/24 rows, 8 and 16 ranks), one all-to-all instead of
  three; refused or ignored when the TP group is not the world;
- the gate: on only with the FP8 head under simulated real-draft-token acceptance;
- the negotiated width (1 for a head with the top-1 op; unchanged otherwise) and the
  modes a non-speculative batch can still select (never DISTRIBUTED_TOP_K at width 1);
- the logits hook: a split head goes to its top-1 op, other heads to core;
- the worker: every simulated verify (busy or idle rank) asks for
  DISTRIBUTED_TOP_K; the simulated top-k accept
  and the fused writer's warm args take width 1."""

import subprocess
import sys
import textwrap
import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


# These tests cover the production-greedy top-1 verify, which
# SGLANG_TPU_DSV41_VERIFY_TOP1_PRODUCTION turns on (default off: simulated
# acceptance only; test_dsv41_verify_top1_production covers that default).
_PRODUCTION_TOP1 = []


def setUpModule():
    from sglang_tpu.envs import envs as tpu_envs

    cm = tpu_envs.SGLANG_TPU_DSV41_VERIFY_TOP1_PRODUCTION.override(True)
    cm.__enter__()
    _PRODUCTION_TOP1.append(cm)


def tearDownModule():
    while _PRODUCTION_TOP1:
        _PRODUCTION_TOP1.pop().__exit__(None, None, None)


_WORLD_CHECK = textwrap.dedent(
    """
    import os
    os.environ["JAX_PLATFORMS"] = "cpu"
    _flags = os.environ.get("XLA_FLAGS", "").split()
    os.environ["XLA_FLAGS"] = " ".join(
        [f for f in _flags if not f.startswith("--xla_force_host_platform_device_count")]
        + ["--xla_force_host_platform_device_count=16"]
    )
    import jax, jax.numpy as jnp, numpy as np, torch
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.models.deepseek_v41 import vocab_parallel_head as vph

    width, t = 128, 6
    rng = np.random.default_rng(5)
    for world in (8, 16):
        vocab = world * 32
        shard = vocab // world
        w = rng.standard_normal((vocab, width)).astype(np.float32) * 0.05
        # Ties: rows 1 and 2 of the head equal a row in a later shard (cross-shard)
        # and the next row of the same shard (in-shard); the head rows below make them
        # the max of rows 0 and 1.
        w[shard * (world - 1) + 3] = w[1]
        w[1 + 1] = w[1]
        # A tie between two non-zero shards where the lower shard has the larger local
        # column (2*shard+20 vs (world-1)*shard+7): only "lowest global id" picks the
        # first, not "lowest local column" nor "rank 0 by default".
        lo, hi = 2 * shard + 20, (world - 1) * shard + 7
        w[hi] = w[lo]
        w8, scale = vph.quantize_slice_fp8(torch.from_numpy(w).bfloat16())
        w8 = jnp.asarray(w8.float().numpy()).astype(jnp.float8_e4m3fn)
        scale = jnp.asarray(scale.numpy())
        mesh = Mesh(np.array(jax.devices()[:world]), (vph._AXIS,))
        put = lambda a, *s: jax.device_put(a, NamedSharding(mesh, P(*s)))
        x = rng.standard_normal((world * t, width)).astype(np.float32)
        x[0] = w[1] * 40.0  # row 0's max: vocab rows 1, 2 and the cross-shard copy
        x[t + 1] = w[1] * 40.0  # rank 1's second row: the same tie
        x[3] = w[lo] * 40.0  # row 3's max: vocab rows lo and hi only
        xs = put(jnp.asarray(x, jnp.bfloat16), vph._AXIS, None)
        ws, ss = put(w8, vph._AXIS, None), put(scale, vph._AXIS)
        for tp in (1, 2):
            logits = np.asarray(
                jax.jit(vph.make_head_fp8(mesh, world, vocab, tp))(xs, ws, ss),
                np.float32,
            )
            values, ids = jax.jit(vph.make_head_fp8_top1(mesh, world, vocab, tp))(
                xs, ws, ss
            )
            values, ids = np.asarray(values), np.asarray(ids)
            assert ids.shape == (world * t, 1) and ids.dtype == np.int32, ids.dtype
            assert values.shape == (world * t, 1), values.shape
            np.testing.assert_array_equal(ids[:, 0], logits.argmax(-1))
            np.testing.assert_array_equal(values[:, 0], logits.max(-1))
            maxima = np.flatnonzero(logits[3] == logits[3].max())
            assert list(maxima) == [lo, hi], (world, tp, maxima)
            assert ids[3, 0] == lo, (world, tp, ids[3, 0], lo, hi)
            for row in (0, t + 1) if tp == 1 else (0,):
                maxima = np.flatnonzero(logits[row] == logits[row].max())
                assert len(maxima) >= 2, (world, tp, row, maxima)
                assert ids[row, 0] == maxima[0] == 1, (world, tp, row, maxima)
        # Attention TP over the whole mesh (the TP8 layout at world 8) and exceptional
        # rows (-inf everywhere, an +inf tie across shards) through a NumPy copy of the
        # op's merge rule (exceptional logits cannot be fed through the scoring).
        tp = world // 2 if world == 16 else world
        logits = np.asarray(
            jax.jit(vph.make_head_fp8(mesh, world, vocab, tp))(xs, ws, ss), np.float32
        )
        values, ids = jax.jit(vph.make_head_fp8_top1(mesh, world, vocab, tp))(xs, ws, ss)
        np.testing.assert_array_equal(np.asarray(ids)[:, 0], logits.argmax(-1))
        part = np.random.default_rng(1).standard_normal((t, vocab)).astype(np.float32)
        part[0] = -np.inf
        part[1, [5, shard + 7]] = np.inf
        merged = []
        for r in range(world):  # the op's merge, block by block, on these rows
            block = part[:, r * shard : (r + 1) * shard]
            merged.append((block.max(-1), block.argmax(-1) + r * shard))
        vals = np.stack([m[0] for m in merged])
        pick = vals.argmax(0)
        got = np.stack([m[1] for m in merged])[pick, np.arange(t)]
        np.testing.assert_array_equal(got, part.argmax(-1))
    print("TOP1_WORLDS_OK")
    """
)


# SGLANG_TPU_DSV41_HEAD_TOP1_LOCAL_ROWS at tp == world: with the same head rows on
# every rank (the TP8 residual), scoring the local rows is bit for bit the exchange
# of rank 0's rows, with only the pair all-to-all left; with one rank's rows
# different it is not (the flag relies on the replication).
_LOCAL_ROWS_CHECK = textwrap.dedent(
    """
    import os
    os.environ["JAX_PLATFORMS"] = "cpu"
    _flags = os.environ.get("XLA_FLAGS", "").split()
    os.environ["XLA_FLAGS"] = " ".join(
        [f for f in _flags if not f.startswith("--xla_force_host_platform_device_count")]
        + ["--xla_force_host_platform_device_count=16"]
    )
    import jax, jax.numpy as jnp, numpy as np, torch
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.models.deepseek_v41 import vocab_parallel_head as vph

    width = 256
    rng = np.random.default_rng(11)
    for world in (8, 16):
        vocab = world * 64
        shard = vocab // world
        w = rng.standard_normal((vocab, width)).astype(np.float32) * 0.05
        lo, hi = 2 * shard + 20, (world - 1) * shard + 7
        w[hi] = w[lo]  # a cross-shard tie: the lowest id must win on both paths
        w8, scale = vph.quantize_slice_fp8(torch.from_numpy(w).bfloat16())
        w8 = jnp.asarray(w8.float().numpy()).astype(jnp.float8_e4m3fn)
        scale = jnp.asarray(scale.numpy())
        mesh = Mesh(np.array(jax.devices()[:world]), (vph._AXIS,))
        put = lambda a, *s: jax.device_put(a, NamedSharding(mesh, P(*s)))
        ws, ss = put(w8, vph._AXIS, None), put(scale, vph._AXIS)
        old = jax.jit(vph.make_head_fp8_top1(mesh, world, vocab, world))
        new = jax.jit(vph.make_head_fp8_top1(mesh, world, vocab, world, True))
        for t in (6, 12, 24):
            rows = rng.standard_normal((t, width)).astype(np.float32)
            rows[1] = w[lo] * 40.0
            x = np.tile(rows, (world, 1))
            xs = put(jnp.asarray(x, jnp.bfloat16), vph._AXIS, None)
            v0, i0 = (np.asarray(a) for a in old(xs, ws, ss))
            v1, i1 = (np.asarray(a) for a in new(xs, ws, ss))
            np.testing.assert_array_equal(i1, i0)
            np.testing.assert_array_equal(v1.view(np.uint32), v0.view(np.uint32))
            assert (i1[1::t] == lo).all(), (world, t, i1[1::t, 0])
            hlo = new.lower(xs, ws, ss).as_text()
            assert hlo.count("all_to_all") == 1, (world, t, hlo.count("all_to_all"))
            assert old.lower(xs, ws, ss).as_text().count("all_to_all") == 3
            # Rank 3's rows alone point at a row of rank 3's vocab slice: only the
            # local path scores that slice on them, for every rank.
            x[3 * t : 4 * t] = w[3 * shard + 5] * 40.0
            xs = put(jnp.asarray(x, jnp.bfloat16), vph._AXIS, None)
            i0 = np.asarray(old(xs, ws, ss)[1])
            i1 = np.asarray(new(xs, ws, ss)[1])
            assert (i1 == 3 * shard + 5).all() and (i0 != 3 * shard + 5).all()
    print("LOCAL_ROWS_OK")
    """
)


def _run_check(script: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=900,
        stdin=subprocess.DEVNULL,
    )


class TestVerifyTop1Head(CustomTestCase):
    def test_top1_equals_full_head_argmax_over_ranks(self):
        proc = _run_check(_WORLD_CHECK)
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        self.assertIn("TOP1_WORLDS_OK", proc.stdout, proc.stderr[-3000:])

    def test_local_rows_equal_the_exchange_of_replicated_rows(self):
        proc = _run_check(_LOCAL_ROWS_CHECK)
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        self.assertIn("LOCAL_ROWS_OK", proc.stdout, proc.stderr[-3000:])

    def test_local_rows_only_over_one_group_spanning_the_world(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import vocab_parallel_head as vph

        for flag, world, tp, want in (
            (True, 8, 8, True),
            (True, 8, 1, False),  # attention DP: every rank's own rows are scored
            (True, 16, 8, False),  # two TP groups: rank 8's rows differ from rank 0's
            (False, 8, 8, False),
        ):
            with tpu_envs.SGLANG_TPU_DSV41_HEAD_TOP1_LOCAL_ROWS.override(flag):
                self.assertEqual(
                    vph._top1_local_rows(world=world, tp=tp), want, (flag, world, tp)
                )
        with self.assertRaises(AssertionError):
            vph.make_head_fp8_top1(None, 16, 16 * 64, 8, True)

    def test_gate(self):
        from sglang.srt.environ import envs as core_envs
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import vocab_parallel_head as vph

        self.assertTrue(tpu_envs.SGLANG_TPU_DSV41_VERIFY_TOP1.get())  # default on
        cases = [
            # (fp8 head, switch, acc_len, token mode) -> wanted
            # Generalized: top-1 op is built whenever VOCAB_PARALLEL_FP8 and
            # VERIFY_TOP1 are enabled — in real serving AND under simulation.
            ((True, True, 3.5, "real-draft-token"), True),
            ((True, False, 3.5, "real-draft-token"), False),  # switched off
            ((False, True, 3.5, "real-draft-token"), False),  # BF16 head
            ((True, True, -1.0, "real-draft-token"), True),  # real serving
            ((True, True, 0.0, "real-draft-token"), True),  # real serving (0)
            ((True, True, 3.5, "fixed"), True),
            ((True, False, -1.0, "real-draft-token"), False),  # switched off in real
        ]
        for (fp8, on, acc_len, mode), want in cases:
            with (
                tpu_envs.SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8.override(fp8),
                tpu_envs.SGLANG_TPU_DSV41_VERIFY_TOP1.override(on),
                core_envs.SGLANG_SIMULATE_ACC_LEN.override(acc_len),
                core_envs.SGLANG_SIMULATE_ACC_TOKEN_MODE.override(mode),
            ):
                self.assertEqual(
                    vph.verify_top1_wanted(), want, (fp8, on, acc_len, mode)
                )

    def test_dispatch_and_missing_op(self):
        from sglang_tpu.models.deepseek_v41 import vocab_parallel_head as vph

        calls = []
        head = SimpleNamespace(
            head_op_fp8_top1=lambda x, w, s: calls.append((x.dtype, x.shape)) or "top1",
            weight_fp8=torch.zeros(2, 4),
            weight_fp8_scale=torch.ones(2),
        )
        self.assertEqual(vph.vocab_parallel_top1(head, torch.zeros(3, 4)), "top1")
        self.assertEqual(calls, [(torch.bfloat16, (3, 4))])
        head.head_op_fp8_top1 = None
        with self.assertRaisesRegex(RuntimeError, "no top-1 op"):
            vph.vocab_parallel_top1(head, torch.zeros(3, 4))


class TestVerifyTop1Width(CustomTestCase):
    def test_width_is_one_only_with_the_op(self):
        from sglang_tpu import sampler

        processor = SimpleNamespace(use_tpu_distributed_top_k=False)
        head = SimpleNamespace(head_op_fp8_top1=object())
        self.assertEqual(sampler.distributed_top_k_candidate_width(processor, head), 1)
        head.head_op_fp8_top1 = None
        self.assertIsNone(sampler.distributed_top_k_candidate_width(processor, head))
        self.assertIsNone(
            sampler.distributed_top_k_candidate_width(processor, SimpleNamespace())
        )

    def test_top_k_one_batch_takes_no_distributed_top_k(self):
        # The real guard (distributed_top_k_for_batch: top-k > 1) on a decode batch
        # every other condition admits.
        from sglang_tpu import sampler

        def batch(top_k):
            info = SimpleNamespace(
                uniform_top_k=top_k,
                is_any_greedy=False,
                sampling_seed=None,
                need_top_k_sampling=True,
                need_top_p_sampling=False,
                need_min_p_sampling=False,
                has_custom_logit_processor=False,
                logit_bias=None,
                grammars=None,
                sampling_mask_batch_indices=None,
                acc_additive_penalties=None,
                acc_scaling_penalties=None,
                penalizer_orchestrator=None,
            )
            return SimpleNamespace(
                spec_info=None,
                spec_algorithm=None,
                sampling_info=info,
                batch_size=sampler.distributed_top_k_min_batch_size(),
                return_logprob=False,
                forward_mode=SimpleNamespace(
                    is_decode=lambda: True,
                    is_extend_without_speculative=lambda: False,
                ),
            )

        self.assertIsNone(
            sampler.distributed_top_k_for_batch(batch(1), sampling_backend="tpu")
        )
        self.assertEqual(
            sampler.distributed_top_k_for_batch(batch(2), sampling_backend="tpu"), 2
        )

    def test_block_worker_accepts_widths_1_and_64_only(self):
        from sglang_tpu.experimental.speculative import block_spec_worker as bsw

        worker = bsw.TpuBlockSpecWorker.__new__(bsw.TpuBlockSpecWorker)
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(model=object())
        )
        orig = bsw.distributed_top_k_candidate_width_for_model
        try:
            for width in (None, 1, bsw.TARGET_CANDIDATES):
                bsw.distributed_top_k_candidate_width_for_model = lambda m, w=width: w
                self.assertEqual(worker.verify_top_k_width(), width)
            bsw.distributed_top_k_candidate_width_for_model = lambda m: 32
            with self.assertRaisesRegex(ValueError, "TARGET_CANDIDATES"):
                worker.verify_top_k_width()
        finally:
            bsw.distributed_top_k_candidate_width_for_model = orig

    def test_warm_modes(self):
        from sglang.srt.model_executor.forward_batch_info import LogitsOutputMode
        from sglang_tpu.compilation.decoder_compile_policy import (
            DecoderTpuCompilePolicy,
        )
        from sglang_tpu.experimental.compilation.block_compile_policy import (
            TpuBlockSpecDecodeCompilePolicyMixin,
        )

        both = (LogitsOutputMode.FULL_VOCAB, LogitsOutputMode.DISTRIBUTED_TOP_K)
        for draft, width, want in (
            (False, 1, both),
            (True, 1, both[:1]),
            (False, None, both[:1]),
        ):
            policy = SimpleNamespace(
                is_draft_worker=draft, _distributed_top_k_width=lambda w=width: w
            )
            self.assertEqual(
                TpuBlockSpecDecodeCompilePolicyMixin.target_verify_logits_output_modes(
                    policy
                ),
                want,
            )
        # Non-speculative decode never warms DISTRIBUTED_TOP_K at width 1.
        policy = SimpleNamespace(
            _distributed_top_k_width=lambda: 1,
            model_runner=SimpleNamespace(spec_algorithm=None),
        )
        self.assertEqual(
            DecoderTpuCompilePolicy._warmup_logits_output_modes(policy, 4096),
            (LogitsOutputMode.FULL_VOCAB,),
        )

    def test_sampling_batches_never_select_width_one(self):
        from sglang.srt.model_executor.forward_batch_info import LogitsOutputMode
        from sglang_tpu import sampler

        model = SimpleNamespace(
            get_output_embeddings=lambda: SimpleNamespace(head_op_fp8_top1=object()),
            logits_processor=SimpleNamespace(),
        )
        batch = SimpleNamespace(spec_info=None, spec_algorithm=None)
        for top_k in (None, 2, 64):
            orig = sampler.distributed_top_k_for_batch
            sampler.distributed_top_k_for_batch = lambda fb, sampling_backend: top_k
            try:
                mode = sampler.select_logits_output_mode(batch, model)
            finally:
                sampler.distributed_top_k_for_batch = orig
            self.assertIs(mode, LogitsOutputMode.FULL_VOCAB, top_k)


class TestVerifyTop1Hook(CustomTestCase):
    def test_split_head_takes_the_top1_op(self):
        from sglang_tpu.models.deepseek_v41 import hooks
        from sglang_tpu.models.deepseek_v41 import vocab_parallel_head as vph

        processor = SimpleNamespace(logit_scale=None, final_logit_softcapping=None)
        head = vph.VocabParallelLMHead.__new__(vph.VocabParallelLMHead)
        torch.nn.Module.__init__(head)
        seen = []
        orig = vph.vocab_parallel_top1
        vph.vocab_parallel_top1 = lambda lm_head, hidden: (
            seen.append(hidden.shape)
            or (
                "values",
                "ids",
            )
        )
        try:
            out = hooks.tpu_dsv41_vocab_parallel_top1(
                lambda *a: "core", processor, torch.zeros(5, 4), head, 1
            )
            self.assertEqual(out, ("values", "ids"))
            self.assertEqual(seen, [(5, 4)])
            with self.assertRaisesRegex(RuntimeError, "not 64"):
                hooks.tpu_dsv41_vocab_parallel_top1(
                    lambda *a: "core", processor, torch.zeros(5, 4), head, 64
                )
            processor.logit_scale = 0.5
            with self.assertRaisesRegex(RuntimeError, "logit scale"):
                hooks.tpu_dsv41_vocab_parallel_top1(
                    lambda *a: "core", processor, torch.zeros(5, 4), head, 1
                )
            processor.logit_scale = None
            processor.final_logit_softcapping = 30.0
            with self.assertRaisesRegex(RuntimeError, "softcapping"):
                hooks.tpu_dsv41_vocab_parallel_top1(
                    lambda *a: "core", processor, torch.zeros(5, 4), head, 1
                )
        finally:
            vph.vocab_parallel_top1 = orig
        other = torch.nn.Linear(4, 4)
        self.assertEqual(
            hooks.tpu_dsv41_vocab_parallel_top1(
                lambda *a: "core", processor, torch.zeros(5, 4), other, 1
            ),
            "core",
        )

    def test_hook_is_registered(self):
        from sglang.srt.plugins.hook_registry import HookType
        from sglang_tpu.models.deepseek_v41 import hooks

        self.assertIn(
            (
                "sglang.srt.layers.logits_processor.LogitsProcessor._get_distributed_top_k",
                hooks.tpu_dsv41_vocab_parallel_top1,
                HookType.AROUND,
            ),
            list(hooks.hook_specs()),
        )


class TestVerifyTop1Worker(CustomTestCase):
    def _worker(self, width, *, dp_attention=False, simulate_acc_len=0.0):
        # The DSpark / DFlash worker the DSV4.1 recipes serve with (its verify
        # rules are TpuSpecWorker's).
        from sglang_tpu.experimental.speculative.block_spec_worker import (
            TpuBlockSpecWorker,
        )

        worker = TpuBlockSpecWorker.__new__(TpuBlockSpecWorker)
        worker._verify_top_k_width = width
        worker._dp_attention = dp_attention
        worker._simulate_acc_len = simulate_acc_len
        worker._simulate_real_tokens = simulate_acc_len > 0
        return worker

    def test_verify_modes(self):
        from sglang.srt.model_executor.forward_batch_info import LogitsOutputMode

        sampled = SimpleNamespace(temperatures=torch.ones(2, 1))
        greedy = SimpleNamespace(temperatures=None, greedy_top1_eligible=True)
        ineligible_greedy = SimpleNamespace(
            temperatures=None, greedy_top1_eligible=False
        )
        no_cands = SimpleNamespace(draft_candidates=None)
        with_cands = SimpleNamespace(draft_candidates=(object(), object()))
        # Width 1: ONLY eligible greedy batches use DISTRIBUTED_TOP_K; sampled,
        # ineligible greedy, and candidate batches keep FULL_VOCAB.
        self.assertIs(
            self._worker(1)._verify_logits_output_mode(greedy, no_cands),
            LogitsOutputMode.DISTRIBUTED_TOP_K,
        )
        self.assertIs(
            self._worker(1)._verify_logits_output_mode(sampled, no_cands),
            LogitsOutputMode.FULL_VOCAB,
        )
        self.assertIs(
            self._worker(1)._verify_logits_output_mode(sampled, with_cands),
            LogitsOutputMode.FULL_VOCAB,
        )
        self.assertIs(
            self._worker(1)._verify_logits_output_mode(ineligible_greedy, no_cands),
            LogitsOutputMode.FULL_VOCAB,
        )
        for bucket in (sampled, greedy):
            self.assertIs(
                self._worker(None)._verify_logits_output_mode(bucket, no_cands),
                LogitsOutputMode.FULL_VOCAB,
            )
        # The 64-wide rule is unchanged: eligible greedy or candidates only.
        self.assertIs(
            self._worker(64)._verify_logits_output_mode(sampled, no_cands),
            LogitsOutputMode.FULL_VOCAB,
        )
        self.assertIs(
            self._worker(64)._verify_logits_output_mode(sampled, with_cands),
            LogitsOutputMode.DISTRIBUTED_TOP_K,
        )
        self.assertIs(
            self._worker(64)._verify_logits_output_mode(greedy, no_cands),
            LogitsOutputMode.DISTRIBUTED_TOP_K,
        )

    def test_verify_top1_refuses_logprobs_grammar_penalties_and_logit_processors(self):
        from sglang.srt.model_executor.forward_batch_info import LogitsOutputMode

        worker = self._worker(1)
        greedy = SimpleNamespace(temperatures=None, top_ks=None)
        no_cands = SimpleNamespace(draft_candidates=None)

        def clean_info(**overrides):
            fields = dict(
                is_all_greedy=True,
                has_custom_logit_processor=False,
                logit_bias=None,
                grammars=None,
                sampling_mask_batch_indices=None,
                acc_additive_penalties=None,
                acc_scaling_penalties=None,
                penalizer_orchestrator=SimpleNamespace(is_required=False),
            )
            fields.update(overrides)
            return SimpleNamespace(**fields)

        clean_batch = SimpleNamespace(
            return_logprob=False,
            has_grammar=False,
            sampling_info=clean_info(),
        )
        self.assertIs(
            worker._verify_logits_output_mode(greedy, no_cands, clean_batch),
            LogitsOutputMode.DISTRIBUTED_TOP_K,
        )
        blocked_batches = {
            "return_logprob": SimpleNamespace(
                return_logprob=True, has_grammar=False, sampling_info=clean_info()
            ),
            "has_grammar": SimpleNamespace(
                return_logprob=False, has_grammar=True, sampling_info=clean_info()
            ),
            "not_all_greedy": SimpleNamespace(
                return_logprob=False,
                has_grammar=False,
                sampling_info=clean_info(is_all_greedy=False),
            ),
            "custom_logit_processor": SimpleNamespace(
                return_logprob=False,
                has_grammar=False,
                sampling_info=clean_info(has_custom_logit_processor=True),
            ),
            "logit_bias": SimpleNamespace(
                return_logprob=False,
                has_grammar=False,
                sampling_info=clean_info(logit_bias=object()),
            ),
            "grammars": SimpleNamespace(
                return_logprob=False,
                has_grammar=False,
                sampling_info=clean_info(grammars=[object()]),
            ),
            "sampling_mask": SimpleNamespace(
                return_logprob=False,
                has_grammar=False,
                sampling_info=clean_info(sampling_mask_batch_indices=object()),
            ),
            "additive_penalties": SimpleNamespace(
                return_logprob=False,
                has_grammar=False,
                sampling_info=clean_info(acc_additive_penalties=object()),
            ),
            "scaling_penalties": SimpleNamespace(
                return_logprob=False,
                has_grammar=False,
                sampling_info=clean_info(acc_scaling_penalties=object()),
            ),
            "penalizer_orchestrator": SimpleNamespace(
                return_logprob=False,
                has_grammar=False,
                sampling_info=clean_info(
                    penalizer_orchestrator=SimpleNamespace(is_required=True)
                ),
            ),
        }
        for name, batch in blocked_batches.items():
            self.assertIs(
                worker._verify_logits_output_mode(greedy, no_cands, batch),
                LogitsOutputMode.FULL_VOCAB,
                name,
            )

    def test_dp_attention_cross_rank_agreement(self):
        from sglang.srt.model_executor.forward_batch_info import LogitsOutputMode

        worker = self._worker(1, dp_attention=True)
        greedy = SimpleNamespace(temperatures=None, top_ks=None)
        no_cands = SimpleNamespace(draft_candidates=None)
        # All DP ranks greedy -> DISTRIBUTED_TOP_K.
        all_greedy_batch = SimpleNamespace(
            return_logprob=False,
            has_grammar=False,
            sampling_info=SimpleNamespace(is_all_greedy=True),
            is_tpu_sampled_in_batch=False,
        )
        self.assertIs(
            worker._verify_logits_output_mode(greedy, no_cands, all_greedy_batch),
            LogitsOutputMode.DISTRIBUTED_TOP_K,
        )
        # Any peer DP rank sampling -> FULL_VOCAB (prevents collective mismatch).
        peer_sampled_batch = SimpleNamespace(
            return_logprob=False,
            has_grammar=False,
            sampling_info=SimpleNamespace(is_all_greedy=True),
            is_tpu_sampled_in_batch=True,
        )
        self.assertIs(
            worker._verify_logits_output_mode(greedy, no_cands, peer_sampled_batch),
            LogitsOutputMode.FULL_VOCAB,
        )
        # Missing DP vote -> fail safe to FULL_VOCAB.
        unsynced_batch = SimpleNamespace(
            return_logprob=False,
            has_grammar=False,
            sampling_info=SimpleNamespace(is_all_greedy=True),
        )
        self.assertIs(
            worker._verify_logits_output_mode(greedy, no_cands, unsynced_batch),
            LogitsOutputMode.FULL_VOCAB,
        )
        self.assertIs(
            worker._verify_logits_output_mode(greedy, no_cands, None),
            LogitsOutputMode.FULL_VOCAB,
        )

    def test_idle_rank_asks_for_the_busy_ranks_form(self):
        from sglang.srt.model_executor.forward_batch_info import LogitsOutputMode

        all_greedy_batch = SimpleNamespace(is_tpu_sampled_in_batch=False)
        sampled_batch = SimpleNamespace(is_tpu_sampled_in_batch=True)
        unsynced_batch = SimpleNamespace()
        for width, batch, want in (
            (1, all_greedy_batch, LogitsOutputMode.DISTRIBUTED_TOP_K),
            (1, sampled_batch, LogitsOutputMode.FULL_VOCAB),
            (1, unsynced_batch, LogitsOutputMode.FULL_VOCAB),
            (None, all_greedy_batch, LogitsOutputMode.FULL_VOCAB),
        ):
            worker = self._worker(width)
            seen = {}
            worker._forward_target_verify = lambda **kw: seen.update(kw) or "out"
            worker.make_verify_input = lambda **kw: "spec_info"
            worker._step_host_rows = None
            out = worker._forward_idle_verify(
                batch=batch, state="s", rows="r", verify_input="v", verify_tokens="t"
            )
            self.assertEqual(out, "out")
            self.assertIs(seen["logits_output_mode"], want, (width, batch))
        with self.assertRaises(AssertionError):
            self._worker(64)._forward_idle_verify(
                batch=all_greedy_batch,
                state="s",
                rows="r",
                verify_input="v",
                verify_tokens="t",
            )

    def test_real_greedy_accept_width_one_bit_exact_parity(self):
        """Real greedy serving (SGLANG_SIMULATE_ACC_LEN=0) with width=1 top_ids
        is bit-exact with FULL_VOCAB accept_greedy_step across all AcceptResult fields."""
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang_tpu.experimental.speculative import spec_ops
        from sglang_tpu.experimental.speculative.spec_types import (
            BucketState,
            DraftResult,
            SpecState,
        )

        bs, n, vocab = 4, 5, 256
        rows = bs * (n + 1)
        g = torch.Generator().manual_seed(42)
        target_logits = torch.randn((rows, vocab), generator=g, dtype=torch.bfloat16).float()
        # Inject ties: lowest index must win on both paths.
        target_logits[0, 17] = target_logits[0, 99] = 10.0
        target_logits[7, 3] = target_logits[7, 200] = 10.0
        argmax = torch.argmax(target_logits, dim=-1).to(torch.int32)
        top_vals = target_logits.max(dim=-1, keepdim=True).values
        top1_ids = argmax[:, None]

        # Build draft tokens with varied acceptance lengths (0, partial, full, padded).
        int_dtype = spec_ops.spec_int_dtype()
        drafts = argmax.view(bs, n + 1)[:, :n].to(int_dtype).clone()
        drafts[0, 0] = (drafts[0, 0] + 1) % vocab  # reject at 0
        drafts[1, 2] = (drafts[1, 2] + 1) % vocab  # accept 2
        # row 2: accept all capped by num_verify_drafts=3
        # row 3: padded row (live_mask=False)
        num_verify = torch.tensor([n, n, 3, n], dtype=torch.int32)
        seq_lens = torch.tensor([10, 25, 40, 0], dtype=int_dtype)
        live_mask = torch.tensor([True, True, True, False], dtype=torch.bool)
        bucket = BucketState(
            key=torch.arange(bs),
            state=SpecState(
                bonus_tokens=torch.zeros(bs, dtype=int_dtype),
                seq_lens=seq_lens,
                req_pool_indices=torch.tensor([1, 2, 3, 0], dtype=torch.int64),
            ),
            live_mask=live_mask,
            temperatures=None,
            top_ks=None,
        )
        draft = DraftResult(
            draft_tokens=drafts, draft_logits=None, num_verify_drafts=num_verify
        )

        w_top1 = self._worker(1, simulate_acc_len=0.0)
        w_top1.num_verify_rows = n + 1
        out_top1 = LogitsProcessorOutput(
            next_token_logits=None,
            next_token_global_top_k_logits=top_vals,
            next_token_global_top_k_token_ids=top1_ids,
        )
        acc_top1 = w_top1._accept(bucket, draft, out_top1)

        w_full = self._worker(None, simulate_acc_len=0.0)
        w_full.num_verify_rows = n + 1
        out_full = LogitsProcessorOutput(next_token_logits=target_logits)
        acc_full = w_full._accept(bucket, draft, out_full)

        self.assertEqual(acc_top1.num_correct_drafts.tolist(), [0, 2, 3, 5])
        self.assertEqual(acc_top1.accept_lens.tolist(), [1, 3, 4, 0])
        self.assertEqual(acc_top1.bonus_tokens[0].item(), 17)  # lowest tie id
        for field in acc_top1._fields:
            a, b = getattr(acc_top1, field), getattr(acc_full, field)
            self.assertTrue(torch.equal(a, b), f"mismatch on AcceptResult.{field}")

    def test_lean_verify_greedy_non_greedy_switching(self):
        """LeanVerify keys on logits_output_mode, so alternating greedy (DISTRIBUTED_TOP_K)
        and non-greedy (FULL_VOCAB) verify steps on identical slots/rids never collide."""
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.model_executor.forward_batch_info import LogitsOutputMode
        from sglang_tpu.models.deepseek_v41 import lean_verify as lv

        class _FakeExec:
            def __init__(self, tag):
                self.tag = tag
                self.calls = 0

            def __call__(self, *inputs):
                self.calls += 1
                if self.tag == "top1":
                    return LogitsProcessorOutput(
                        next_token_logits=None,
                        next_token_global_top_k_logits=torch.full(
                            (6, 1), 9.0, dtype=torch.float32
                        ),
                        next_token_global_top_k_token_ids=torch.full(
                            (6, 1), 77, dtype=torch.int32
                        ),
                    )
                return LogitsProcessorOutput(
                    next_token_logits=torch.full((6, 32), 1.5, dtype=torch.float32)
                )

        execs = {
            LogitsOutputMode.DISTRIBUTED_TOP_K: _FakeExec("top1"),
            LogitsOutputMode.FULL_VOCAB: _FakeExec("full"),
        }
        runner = SimpleNamespace(
            attn_backend=SimpleNamespace(_slot_tables=None),
            compile_policy=SimpleNamespace(
                compiled_forward_shim=None, _engram_hasher=None
            ),
            model=SimpleNamespace(model=None),
            device=torch.device("cpu"),
        )
        lean = lv.LeanVerify(
            program=object(),
            memo=SimpleNamespace(),
            runner=runner,
            buckets=frozenset({1}),
            width=6,
            check=False,
            table_sources=False,
        )

        # Exercise LeanVerify.forward's real key derivation (memo_key, logits_output_mode)
        # while stubbing the backend-specific _full/_lean/_servable plumbing.
        def fake_full(key, memo_key, roots, chain, **kw):
            out = chain()
            mode = key[1]
            lean.records[key] = SimpleNamespace(
                confirmed=lv.CONFIRMATIONS,
                artifact=SimpleNamespace(executable=execs[mode]),
                bind=lambda r: (verify_tokens,),
            )
            return out

        def fake_lean(key, record, plan, inputs, *a, **kw):
            lean._count("lean")
            return record.artifact.executable(*inputs)

        lean._full = fake_full
        lean._lean = fake_lean
        lean._servable = lambda record, *a, **kw: (
            ("first", None) if record is None else (None, None)
        )
        seq_lens = torch.tensor([10], dtype=torch.int32)
        verify_tokens = torch.arange(6, dtype=torch.int32)
        bucket_state = SimpleNamespace(seq_lens=seq_lens)
        rows = SimpleNamespace(
            flat_positions=torch.arange(6), flat_cache_locs=torch.arange(6)
        )
        verify_input = SimpleNamespace(
            req_pool_indices_cpu=torch.tensor([1], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([10], dtype=torch.int64),
        )
        batch = SimpleNamespace(reqs=[SimpleNamespace(rid="req-1")])
        spec_info = SimpleNamespace()

        def step(mode):
            return lean.forward(
                batch=batch,
                bucket_state=bucket_state,
                verify_tokens=verify_tokens,
                rows=rows,
                verify_input=verify_input,
                spec_info=spec_info,
                logits_output_mode=mode,
                rows_in_trace=False,
                chain=lambda: execs[mode](verify_tokens),
            )

        # Interleave greedy top-1 and non-greedy full-vocab steps on the exact same
        # req_slots/rids/bucket: both capture cleanly and replay without collision.
        for _ in range(4):
            out_g = step(LogitsOutputMode.DISTRIBUTED_TOP_K)
            self.assertTrue(out_g.has_next_token_global_top_k)
            self.assertIsNone(out_g.next_token_logits)
            self.assertEqual(
                tuple(out_g.next_token_global_top_k_token_ids.shape), (6, 1)
            )
            out_s = step(LogitsOutputMode.FULL_VOCAB)
            self.assertFalse(out_s.has_next_token_global_top_k)
            self.assertIsNotNone(out_s.next_token_logits)
            self.assertEqual(tuple(out_s.next_token_logits.shape), (6, 32))
        self.assertEqual(len(lean.records), 2)
        self.assertEqual(lean.counts.get("lean", 0), 6)

    def test_sim_top_k_accept_reads_column_zero(self):
        from sglang_tpu.experimental.speculative import spec_ops

        bs, n = 3, 4
        g = torch.Generator().manual_seed(0)
        top1 = torch.randint(0, 100, (bs * (n + 1), 1), generator=g, dtype=torch.int32)
        wide = torch.cat(
            [top1, torch.randint(0, 100, (bs * (n + 1), 63), generator=g).int()], 1
        )
        drafts = top1.view(bs, n + 1)[:, :n].clone().to(spec_ops.spec_int_dtype())
        args = (
            drafts,
            torch.tensor([4, 1, 2], dtype=spec_ops.spec_int_dtype()),
            torch.tensor([4, 4, 3], dtype=torch.int32),
            torch.tensor([10, 20, 30], dtype=spec_ops.spec_int_dtype()),
            torch.ones(bs, dtype=torch.bool),
        )
        a = spec_ops._sim_accept_top_k_body(top1, *args)
        b = spec_ops._sim_accept_top_k_body(wide, *args)
        for x, y in zip(a, b):
            if isinstance(x, torch.Tensor):
                self.assertTrue(torch.equal(x, y))

    def test_fused_warm_args_width(self):
        from sglang_tpu.experimental.speculative import spec_ops

        forced = torch.zeros(2, dtype=spec_ops.spec_int_dtype())
        args = spec_ops.fused_accept_warm_args(
            "sim_top_k",
            pbs=2,
            width=5,
            vocab_size=1000,
            device="cpu",
            forced_correct=forced,
            top_k_width=1,
        )
        self.assertEqual(tuple(args[0].shape), (10, 1))
        args = spec_ops.fused_accept_warm_args(
            "sim_top_k",
            pbs=2,
            width=5,
            vocab_size=1000,
            device="cpu",
            forced_correct=forced,
        )
        self.assertEqual(tuple(args[0].shape), (10, spec_ops.TARGET_CANDIDATES))


if __name__ == "__main__":
    unittest.main()
