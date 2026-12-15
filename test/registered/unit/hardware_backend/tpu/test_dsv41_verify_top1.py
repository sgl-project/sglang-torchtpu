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
            ((True, True, 3.5, "real-draft-token"), True),
            ((True, False, 3.5, "real-draft-token"), False),  # switched off
            ((False, True, 3.5, "real-draft-token"), False),  # BF16 head
            ((True, True, -1.0, "real-draft-token"), False),  # real serving
            ((True, True, 3.5, "fixed"), False),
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
    def _worker(self, width):
        # The DSpark / DFlash worker the DSV4.1 recipes serve with (its verify
        # rules are TpuSpecWorker's).
        from sglang_tpu.experimental.speculative.block_spec_worker import (
            TpuBlockSpecWorker,
        )

        worker = TpuBlockSpecWorker.__new__(TpuBlockSpecWorker)
        worker._verify_top_k_width = width
        return worker

    def test_verify_modes(self):
        from sglang.srt.model_executor.forward_batch_info import LogitsOutputMode

        sampled = SimpleNamespace(temperatures=torch.ones(2, 1))
        greedy = SimpleNamespace(temperatures=None)
        no_cands = SimpleNamespace(draft_candidates=None)
        for bucket in (sampled, greedy):
            self.assertIs(
                self._worker(1)._verify_logits_output_mode(bucket, no_cands),
                LogitsOutputMode.DISTRIBUTED_TOP_K,
            )
            self.assertIs(
                self._worker(None)._verify_logits_output_mode(bucket, no_cands),
                LogitsOutputMode.FULL_VOCAB,
            )
        # The 64-wide rule is unchanged: greedy or candidates only.
        self.assertIs(
            self._worker(64)._verify_logits_output_mode(sampled, no_cands),
            LogitsOutputMode.FULL_VOCAB,
        )
        self.assertIs(
            self._worker(64)._verify_logits_output_mode(greedy, no_cands),
            LogitsOutputMode.DISTRIBUTED_TOP_K,
        )

    def test_idle_rank_asks_for_the_busy_ranks_form(self):
        from sglang.srt.model_executor.forward_batch_info import LogitsOutputMode

        for width, want in (
            (1, LogitsOutputMode.DISTRIBUTED_TOP_K),
            (None, LogitsOutputMode.FULL_VOCAB),
        ):
            worker = self._worker(width)
            seen = {}
            worker._forward_target_verify = lambda **kw: seen.update(kw) or "out"
            worker.make_verify_input = lambda **kw: "spec_info"
            worker._step_host_rows = None
            out = worker._forward_idle_verify(
                batch="b", state="s", rows="r", verify_input="v", verify_tokens="t"
            )
            self.assertEqual(out, "out")
            self.assertIs(seen["logits_output_mode"], want, width)
        with self.assertRaises(AssertionError):
            self._worker(64)._forward_idle_verify(
                batch="b", state="s", rows="r", verify_input="v", verify_tokens="t"
            )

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
