# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 vocab-parallel LM head: logits equal the plain matmul on CPU, each rank
keeps its own vocab slice, the target and DSpark draft heads route through it,
and setups it cannot serve keep the whole head.

The SPMD head needs 8 devices; without them the check reruns itself in a
subprocess on 8 forced CPU devices. Runs on the host; JAX comes with the TPU
stack.
"""

import os
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.models.deepseek_v41 import vocab_parallel_head as vph

register_tpu_ci(est_time=60, suite="stage-a-test-tpu-unit", chips=1)

WORLD, VOCAB, WIDTH = 8, 8 * 48, 64


def check_logits_equal_plain_matmul() -> None:
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    mesh = Mesh(np.array(jax.devices()[:WORLD]), ("model",))
    sharded = NamedSharding(mesh, P("model", None))
    head = jax.jit(vph.make_head(mesh, WORLD, VOCAB))
    rng = np.random.default_rng(0)
    # Rows per rank of the target verify (6 per request) and the draft (5).
    for rows in (48, 40, 8):
        x = jnp.asarray(rng.standard_normal((WORLD * rows, WIDTH)), jnp.bfloat16)
        w = jnp.asarray(rng.standard_normal((VOCAB, WIDTH)), jnp.bfloat16)
        want = jax.lax.dot_general(
            x, w, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        xs = jax.device_put(x, sharded)
        got = head(xs, jax.device_put(w, sharded))
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
        # Each rank must score its own vocab slice.
        shifted = jax.device_put(jnp.roll(w, VOCAB // WORLD, axis=0), sharded)
        assert not np.array_equal(np.asarray(head(xs, shifted)), np.asarray(want))


def check_tp8_head() -> None:
    """TP8 layout (one group of 8): rank 0's rows decide every rank's logits.
    All 8 ranks get byte-identical logits equal to the TP1 head on rank 0's
    rows, whatever ranks 1-7 hold (the in-graph rank-0 broadcast); vocab ties
    keep the lowest index."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    mesh = Mesh(np.array(jax.devices()[:WORLD]), ("model",))
    sharded = NamedSharding(mesh, P("model", None))
    tp1 = jax.jit(vph.make_head(mesh, WORLD, VOCAB))
    tp8 = jax.jit(vph.make_head(mesh, WORLD, VOCAB, tp=WORLD))
    rng = np.random.default_rng(2)
    for rows in (1, 2, 4, 6, 64):  # 1/2/4 live decode rows, a verify, a prefill chunk
        rank0 = rng.standard_normal((rows, WIDTH))
        same = np.tile(rank0, (WORLD, 1))
        w = rng.standard_normal((VOCAB, WIDTH))
        ws = jax.device_put(jnp.asarray(w, jnp.bfloat16), sharded)
        xs = jax.device_put(jnp.asarray(same, jnp.bfloat16), sharded)
        want = np.asarray(tp1(xs, ws)).reshape(WORLD, rows, VOCAB)[0]
        got = np.asarray(tp8(xs, ws)).reshape(WORLD, rows, VOCAB)
        for r in range(WORLD):
            assert got[r].tobytes() == want.tobytes(), (rows, r)
        # Ranks 1-7 drifted (as a non-bitwise reduction could make them): every
        # rank still gets rank 0's logits.
        bent = same.reshape(WORLD, rows, WIDTH).copy()
        bent[1:] += rng.standard_normal(bent[1:].shape)
        xb = jax.device_put(jnp.asarray(bent.reshape(-1, WIDTH), jnp.bfloat16), sharded)
        np.testing.assert_array_equal(
            np.asarray(tp8(xb, ws)).reshape(WORLD, rows, VOCAB), got
        )
        # Rank 0's rows do decide: changing them changes every rank's logits.
        moved = bent.copy()
        moved[0] += 1.0
        xm = jax.device_put(
            jnp.asarray(moved.reshape(-1, WIDTH), jnp.bfloat16), sharded
        )
        other = np.asarray(tp8(xm, ws)).reshape(WORLD, rows, VOCAB)
        assert all(not np.array_equal(other[r], got[r]) for r in range(WORLD))
    # Equal maxima in two vocab slices (rank 1's and rank 6's) -> the argmax of
    # the returned [T, V] is the lower vocab index on every rank.
    shard = VOCAB // WORLD
    w = np.zeros((VOCAB, WIDTH), np.float32)
    lo, hi = 1 * shard + 3, 6 * shard + 7
    w[lo, 0] = w[hi, 0] = 1.0
    x = np.zeros((WORLD * 2, WIDTH), np.float32)
    x[:, 0] = 1.0
    logits = tp8(
        jax.device_put(jnp.asarray(x, jnp.bfloat16), sharded),
        jax.device_put(jnp.asarray(w, jnp.bfloat16), sharded),
    )
    assert (np.asarray(jnp.argmax(logits, axis=-1)) == lo).all()


def check_fp8_tp_heads() -> None:
    """The FP8 head under attention TP (the TP8 layout: 1 group of 8):
    every rank of a group gets byte-identical logits equal to the TP1 FP8 head on
    the group's first rank's rows, whatever the other ranks hold."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    mesh = Mesh(np.array(jax.devices()[:WORLD]), ("model",))
    sharded = NamedSharding(mesh, P("model", None))
    flat = NamedSharding(mesh, P("model"))
    tp1 = jax.jit(vph.make_head_fp8(mesh, WORLD, VOCAB))
    rng = np.random.default_rng(3)
    w = torch.from_numpy(rng.standard_normal((VOCAB, WIDTH))).bfloat16()
    w8, scale = vph.quantize_slice_fp8(w)
    ws = jax.device_put(
        jnp.asarray(w8.float().numpy()).astype(jnp.float8_e4m3fn), sharded
    )
    ss = jax.device_put(jnp.asarray(scale.numpy()), flat)
    for tp in (WORLD,):
        head = jax.jit(vph.make_head_fp8(mesh, WORLD, VOCAB, tp=tp))
        for rows in (1, 5, 6, 24):
            leaders = rng.standard_normal((WORLD // tp, rows, WIDTH))
            x = np.repeat(leaders, tp, axis=0)
            xs = jax.device_put(
                jnp.asarray(x.reshape(-1, WIDTH), jnp.bfloat16), sharded
            )
            want = np.asarray(tp1(xs, ws, ss)).reshape(WORLD, rows, VOCAB)
            got = np.asarray(head(xs, ws, ss)).reshape(WORLD, rows, VOCAB)
            np.testing.assert_array_equal(got, want)
            for r in range(WORLD):
                lead = r - r % tp
                assert got[r].tobytes() == got[lead].tobytes(), (tp, rows, r)
            # The non-leading ranks' rows are not scored.
            bent = x.copy()
            for r in range(WORLD):
                if r % tp:
                    bent[r] += rng.standard_normal(bent[r].shape)
            xb = jax.device_put(
                jnp.asarray(bent.reshape(-1, WIDTH), jnp.bfloat16), sharded
            )
            np.testing.assert_array_equal(
                np.asarray(head(xb, ws, ss)).reshape(got.shape), got
            )
            # The leaders' rows do decide.
            moved = bent.copy()
            moved[0] += 1.0
            xm = jax.device_put(
                jnp.asarray(moved.reshape(-1, WIDTH), jnp.bfloat16), sharded
            )
            other = np.asarray(head(xm, ws, ss)).reshape(got.shape)
            assert not np.array_equal(other[0], got[0]), (tp, rows)


def _lm_head(vocab=VOCAB, width=WIDTH, dtype=torch.bfloat16) -> ParallelLMHead:
    """A whole ParallelLMHead as attention TP 1 builds it, without a TP group."""
    head = ParallelLMHead.__new__(ParallelLMHead)
    torch.nn.Module.__init__(head)
    head.weight = torch.nn.Parameter(
        torch.arange(vocab * width, dtype=torch.float32).view(vocab, width).to(dtype),
        requires_grad=False,
    )
    head.bias = None
    head.tp_size = 1
    head.org_vocab_size = vocab
    head.quant_method = UnquantizedEmbeddingMethod()
    return head


def _model(lm_head) -> SimpleNamespace:
    return SimpleNamespace(
        lm_head=lm_head,
        model=SimpleNamespace(embed_tokens=object()),
        logits_processor=SimpleNamespace(use_fp32_lm_head=False),
    )


def _parallel(**changes) -> SimpleNamespace:
    values = dict(attn_dp_size=WORLD, attn_tp_size=1, tp_size=WORLD, pp_size=1)
    values.update(changes)
    return SimpleNamespace(**values)


def _run_on_8_devices(test, check_name: str) -> None:
    import jax

    if len(jax.devices()) >= WORLD:
        globals()[check_name]()
        return
    code = (
        "import importlib.util;"
        f"spec = importlib.util.spec_from_file_location('t', {__file__!r});"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m);"
        f"m.{check_name}()"
    )
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        XLA_FLAGS=f"--xla_force_host_platform_device_count={WORLD}",
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=600,
    )
    test.assertEqual(
        result.returncode, 0, result.stdout[-4000:] + result.stderr[-4000:]
    )


class TestVocabParallelHeadLogits(CustomTestCase):
    def test_tp8_head(self):
        _run_on_8_devices(self, "check_tp8_head")

    def test_fp8_tp_heads(self):
        _run_on_8_devices(self, "check_fp8_tp_heads")

    def test_logits_equal_plain_matmul(self):
        import jax

        if len(jax.devices()) >= WORLD:
            check_logits_equal_plain_matmul()
            return
        code = (
            "import importlib.util;"
            f"spec = importlib.util.spec_from_file_location('t', {__file__!r});"
            "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m);"
            "m.check_logits_equal_plain_matmul()"
        )
        env = dict(
            os.environ,
            JAX_PLATFORMS="cpu",
            XLA_FLAGS=f"--xla_force_host_platform_device_count={WORLD}",
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=600,
        )
        self.assertEqual(
            result.returncode, 0, result.stdout[-4000:] + result.stderr[-4000:]
        )

    def test_op_function_annotations_are_types(self):
        """torch_tpu's jax_op rejects string annotations (``from __future__ import
        annotations`` in the module): the server died at load building the op."""
        import inspect

        import jax

        captured = {}

        def fake_export(name, function, **kwargs):
            captured["function"] = function

        stubs = {
            "torch_tpu._internal.pallas": mock.MagicMock(),
            "sglang_tpu.pallas_jax_op": SimpleNamespace(cpu_export_jax_op=fake_export),
        }
        with (
            mock.patch.dict(sys.modules, stubs),
            mock.patch.object(vph, "make_head"),
        ):
            vph._build_head_op.__wrapped__(WORLD, VOCAB, WIDTH, 1)
        signature = inspect.signature(captured["function"])
        for param in signature.parameters.values():
            self.assertIs(param.annotation, jax.Array)
        self.assertIs(signature.return_annotation, jax.Array)


class TestWholeHeadReason(CustomTestCase):
    def _reason(self, lm_head=None, parallel=None, model=None, world=WORLD):
        lm_head = lm_head if lm_head is not None else _lm_head()
        return vph.whole_head_reason(
            model=model if model is not None else _model(lm_head),
            lm_head=lm_head,
            parallel=parallel or _parallel(),
            world_size=world,
        )

    def test_recipe_setup_splits(self):
        self.assertIsNone(self._reason())

    def test_setups_that_keep_the_whole_head(self):
        tied = _lm_head()
        tied_model = _model(tied)
        tied_model.model.embed_tokens = tied
        fp32 = _lm_head()
        fp32_model = _model(fp32)
        fp32_model.logits_processor.use_fp32_lm_head = True
        biased = _lm_head()
        biased.bias = torch.nn.Parameter(torch.zeros(VOCAB))
        padded = _lm_head()
        padded.org_vocab_size = VOCAB - 8
        sharded = _lm_head()
        sharded.tp_size = 2
        quantized = _lm_head()
        quantized.quant_method = object()
        cases = {
            "no attention DP": dict(parallel=_parallel(attn_dp_size=1)),
            "attention TP 2": dict(parallel=_parallel(attn_tp_size=2)),
            "TP short of the world": dict(parallel=_parallel(tp_size=4)),
            "PP": dict(parallel=_parallel(pp_size=2)),
            "tied embedding": dict(lm_head=tied, model=tied_model),
            "FP32 head": dict(lm_head=fp32, model=fp32_model),
            "bias": dict(lm_head=biased),
            "padded vocab": dict(lm_head=padded),
            "sharded head": dict(lm_head=sharded),
            "quantized": dict(lm_head=quantized),
            "FP32 weight": dict(lm_head=_lm_head(dtype=torch.float32)),
            "indivisible vocab": dict(lm_head=_lm_head(vocab=VOCAB + 4)),
        }
        for name, kwargs in cases.items():
            with self.subTest(name):
                self.assertIsNotNone(self._reason(**kwargs))


class _FakeOp:
    """Stands in for the SPMD op on one host: records its inputs."""

    def __init__(self):
        self.calls = []

    def __call__(self, x, w):
        self.calls.append((x, w))
        return torch.zeros(x.shape[0], VOCAB, dtype=torch.bfloat16)


class TestShardAndRoute(CustomTestCase):
    def _shard(self, rank=3):
        lm_head = _lm_head()
        whole = lm_head.weight.detach().clone()
        model = _model(lm_head)
        op = _FakeOp()
        with (
            mock.patch("torch.distributed.get_world_size", return_value=WORLD),
            mock.patch("torch.distributed.get_rank", return_value=rank),
            mock.patch(
                "sglang.srt.runtime_context.get_parallel", return_value=_parallel()
            ),
            mock.patch.object(vph, "_build_head_op", return_value=op),
        ):
            self.assertTrue(vph.shard_lm_head(model))
        return model, whole, op

    def test_rank_keeps_its_vocab_slice(self):
        shard = VOCAB // WORLD
        for rank in (0, 3, WORLD - 1):
            with self.subTest(rank=rank):
                model, whole, _ = self._shard(rank)
                head = model.lm_head
                self.assertIsInstance(head, vph.VocabParallelLMHead)
                self.assertEqual(head.full_vocab, VOCAB)
                self.assertEqual(head.org_vocab_size, VOCAB)
                torch.testing.assert_close(
                    head.weight,
                    whole[rank * shard : (rank + 1) * shard],
                    rtol=0,
                    atol=0,
                )

    def test_target_logits_route_through_the_op(self):
        from sglang_tpu.models.deepseek_v41.hooks import (
            tpu_dsv41_vocab_parallel_lm_head,
        )

        model, _, op = self._shard()
        hidden = torch.randn(12, WIDTH, dtype=torch.float32)
        original = mock.Mock()
        logits = tpu_dsv41_vocab_parallel_lm_head(
            original, object(), hidden, model.lm_head
        )
        original.assert_not_called()
        self.assertEqual(tuple(logits.shape), (12, VOCAB))
        x, w = op.calls[-1]
        self.assertEqual(x.dtype, torch.bfloat16)
        self.assertIs(w, model.lm_head.weight)

    def test_whole_head_takes_the_original(self):
        from sglang_tpu.models.deepseek_v41.hooks import (
            tpu_dsv41_vocab_parallel_lm_head,
        )

        original = mock.Mock(return_value="whole")
        head = _lm_head()
        hidden = torch.zeros(2, WIDTH)
        self.assertEqual(
            tpu_dsv41_vocab_parallel_lm_head(original, "proc", hidden, head), "whole"
        )
        original.assert_called_once_with("proc", hidden, head, None, out=None)

    def test_draft_base_logits_route_through_the_op(self):
        from sglang_tpu.models.deepseek_v41.dspark import tpu_compute_base_logits

        model, _, op = self._shard()
        draft = SimpleNamespace(
            lm_head=model.lm_head,
            collapse_hc_head=lambda x: x,
            stages=[SimpleNamespace(norm=lambda x: x * 2)],
            _use_fp32_lm_head=False,
        )
        hidden = torch.randn(10, WIDTH, dtype=torch.bfloat16)
        logits, x_post_hc = tpu_compute_base_logits(draft, hidden)
        self.assertEqual(tuple(logits.shape), (10, VOCAB))
        self.assertIs(x_post_hc, hidden)
        torch.testing.assert_close(op.calls[-1][0], hidden * 2, rtol=0, atol=0)
        draft._use_fp32_lm_head = True
        with self.assertRaises(ValueError):
            tpu_compute_base_logits(draft, hidden)

    def test_draft_bf16_logits_switch(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41.dspark import tpu_compute_base_logits

        model, _, op = self._shard()
        head = model.lm_head
        fp8_calls = []
        head.head_op_fp8 = lambda x, w, s: (
            fp8_calls.append(x) or torch.zeros(x.shape[0], VOCAB, dtype=torch.bfloat16)
        )
        head.weight_fp8 = torch.zeros(1)
        head.weight_fp8_scale = torch.ones(1)
        draft = SimpleNamespace(
            lm_head=head,
            collapse_hc_head=lambda x: x,
            stages=[SimpleNamespace(norm=lambda x: x)],
            _use_fp32_lm_head=False,
        )
        hidden = torch.randn(4, WIDTH, dtype=torch.bfloat16)
        bf16_before = len(op.calls)
        # MARKOV_FP8_HEAD=False forces BF16 even when DRAFT_BF16_LOGITS=False.
        with (
            tpu_envs.SGLANG_TPU_DSV41_MARKOV_FP8_HEAD.override(False),
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_BF16_LOGITS.override(False),
        ):
            logits, _ = tpu_compute_base_logits(draft, hidden)
        self.assertEqual(len(fp8_calls), 0)
        self.assertEqual(len(op.calls), bf16_before + 1)
        self.assertIs(op.calls[-1][1], head.weight)
        self.assertEqual(tuple(logits.shape), (4, VOCAB))

        # FP8 copy is only taken when MARKOV_FP8_HEAD=True and DRAFT_BF16_LOGITS=False.
        with (
            tpu_envs.SGLANG_TPU_DSV41_MARKOV_FP8_HEAD.override(True),
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_BF16_LOGITS.override(False),
        ):
            tpu_compute_base_logits(draft, hidden)
        self.assertEqual(len(fp8_calls), 1)
        self.assertEqual(len(op.calls), bf16_before + 1)

        # DRAFT_BF16_LOGITS=True overrides MARKOV_FP8_HEAD=True back to BF16.
        with (
            tpu_envs.SGLANG_TPU_DSV41_MARKOV_FP8_HEAD.override(True),
            tpu_envs.SGLANG_TPU_DSV41_DRAFT_BF16_LOGITS.override(True),
        ):
            logits, _ = tpu_compute_base_logits(draft, hidden)
        self.assertEqual(len(fp8_calls), 1)  # never reached
        self.assertEqual(len(op.calls), bf16_before + 2)
        self.assertIs(op.calls[-1][1], head.weight)
        self.assertEqual(tuple(logits.shape), (4, VOCAB))

    def test_reload_is_refused(self):
        from sglang_tpu.models.deepseek_v41.hooks import (
            tpu_dsv41_vocab_parallel_load_weights,
        )

        model, _, _ = self._shard()
        original = mock.Mock()
        with self.assertRaises(RuntimeError):
            tpu_dsv41_vocab_parallel_load_weights(original, model, iter(()))
        original.assert_not_called()


def _tp_lm_head(rank=3, shard=VOCAB // WORLD, org=VOCAB) -> ParallelLMHead:
    """Core's head under the TP8 layout without --enable-dp-lm-head: split 8-way
    over the full TP group, rank ``rank`` holding vocab rows [rank*shard, ...)."""
    head = _lm_head(vocab=shard)
    head.weight.data += rank * shard * WIDTH  # rows of the global vocab slice
    head.tp_size = WORLD
    head.tp_rank = rank
    head.enable_tp = True
    head.use_attn_tp_group = False
    head.org_vocab_size = org
    return head


def _tp_model(lm_head) -> SimpleNamespace:
    model = _model(lm_head)
    model.logits_processor = SimpleNamespace(
        use_fp32_lm_head=False,
        do_tensor_parallel_all_gather=True,
        do_tensor_parallel_all_gather_dp_attn=True,
    )
    return model


def _tp8_parallel(**changes) -> SimpleNamespace:
    values = dict(attn_dp_size=1, attn_tp_size=WORLD, enable_dp_lm_head=False)
    values.update(changes)
    return _parallel(**values)


class TestTp8LayoutHead(CustomTestCase):
    """The TP8 layout takes the attention-TP head path with one group of 8."""

    def _reason(self, lm_head=None, parallel=None):
        lm_head = lm_head if lm_head is not None else _tp_lm_head()
        return vph.whole_head_reason(
            model=_tp_model(lm_head),
            lm_head=lm_head,
            parallel=parallel or _tp8_parallel(),
            world_size=WORLD,
            attn_tp=True,
        )

    def test_tp8_head_splits_and_others_refuse(self):
        self.assertIsNone(self._reason())
        pair_head = _tp_lm_head()
        pair_head.use_attn_tp_group = True
        pair_head.tp_size = 2
        cases = {
            "dp-lm-head on": dict(parallel=_tp8_parallel(enable_dp_lm_head=True)),
            "group short of the world": dict(parallel=_tp8_parallel(attn_tp_size=4)),
            "head split over the pair": dict(lm_head=pair_head),
            "padded vocab": dict(lm_head=_tp_lm_head(org=VOCAB - 8)),
            "head kept whole": dict(lm_head=_lm_head()),
        }
        for name, kwargs in cases.items():
            with self.subTest(name):
                self.assertIsNotNone(self._reason(**kwargs))
        from sglang_tpu.envs import envs as tpu_envs

        with tpu_envs.SGLANG_TPU_ENABLE_PROMPT_LOGPROB.override(True):
            self.assertIn("prompt logprobs", self._reason())

    def _shard(self, rank=3, tp_rank=None):
        lm_head = _tp_lm_head(rank=rank if tp_rank is None else tp_rank)
        slice_ = lm_head.weight.detach().clone()
        model = _tp_model(lm_head)
        op = _FakeOp()
        with (
            mock.patch("torch.distributed.get_world_size", return_value=WORLD),
            mock.patch("torch.distributed.get_rank", return_value=rank),
            mock.patch(
                "sglang.srt.runtime_context.get_parallel", return_value=_tp8_parallel()
            ),
            mock.patch(
                "sglang_tpu.attn_tp_runtime.dsv41_tp8_layout_enabled", return_value=True
            ),
            mock.patch.object(vph, "_build_head_op", return_value=op) as build,
        ):
            self.assertTrue(vph.shard_lm_head(model))
        return model, slice_, build

    def test_shard_keeps_core_slice_and_drops_the_gathers(self):
        model, slice_, build = self._shard()
        head = model.lm_head
        self.assertIsInstance(head, vph.VocabParallelLMHead)
        torch.testing.assert_close(head.weight, slice_, rtol=0, atol=0)
        self.assertEqual(head.full_vocab, VOCAB)
        build.assert_called_once_with(WORLD, VOCAB, WIDTH, WORLD)
        self.assertEqual((head.tp_size, head.tp_rank), (1, 0))
        self.assertIsNone(head.tp_group)
        self.assertEqual(head.num_embeddings_per_partition, VOCAB)
        self.assertFalse(head.enable_tp or head.use_attn_tp_group)
        self.assertFalse(model.logits_processor.do_tensor_parallel_all_gather)
        self.assertFalse(model.logits_processor.do_tensor_parallel_all_gather_dp_attn)

    def test_shard_refuses_a_tp_rank_off_the_mesh_rank(self):
        with self.assertRaises(RuntimeError):
            self._shard(rank=3, tp_rank=2)

    def test_shard_builds_one_group_of_eight(self):
        rank = 5
        lm_head = _tp_lm_head(rank=rank)
        model = _tp_model(lm_head)
        from sglang_tpu.envs import envs as tpu_envs

        with (
            mock.patch("torch.distributed.get_world_size", return_value=WORLD),
            mock.patch("torch.distributed.get_rank", return_value=rank),
            mock.patch(
                "sglang.srt.runtime_context.get_parallel", return_value=_tp8_parallel()
            ),
            mock.patch(
                "sglang_tpu.attn_tp_runtime.dsv41_tp8_layout_enabled", return_value=True
            ),
            tpu_envs.SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8.override(False),
            mock.patch.object(vph, "_build_head_op", return_value=_FakeOp()) as build,
        ):
            self.assertTrue(vph.shard_lm_head(model))
        build.assert_called_once_with(WORLD, VOCAB, WIDTH, WORLD)
        self.assertIsInstance(model.lm_head, vph.VocabParallelLMHead)
        self.assertFalse(model.logits_processor.do_tensor_parallel_all_gather)

    def test_post_load_splits_a_head_the_loader_left_whole(self):
        """The dummy loader skips load_weights (and its split hook): the post-load
        check splits the head itself, then passes; without the switch it raises."""

        class DeepseekV4ForCausalLM:  # the class name the check keys on
            pass

        from sglang_tpu.envs import envs as tpu_envs

        def run(split_on):
            target = DeepseekV4ForCausalLM()
            target.config = SimpleNamespace(model_type="deepseek_v41")
            target.lm_head = _tp_lm_head(rank=2)
            model = _tp_model(target.lm_head)
            target.model = model.model
            target.logits_processor = model.logits_processor
            with (
                mock.patch("torch.distributed.get_world_size", return_value=WORLD),
                mock.patch("torch.distributed.get_rank", return_value=2),
                mock.patch(
                    "sglang.srt.runtime_context.get_parallel",
                    return_value=_tp8_parallel(),
                ),
                mock.patch(
                    "sglang_tpu.attn_tp_runtime.dsv41_tp8_layout_enabled",
                    return_value=True,
                ),
                tpu_envs.SGLANG_TPU_ENABLE_DSV41_VOCAB_PARALLEL_HEAD.override(split_on),
                tpu_envs.SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8.override(False),
                mock.patch.object(vph, "_build_head_op", return_value=_FakeOp()),
            ):
                vph.check_attn_tp_head_split(target)
            return target

        self.assertIsInstance(run(True).lm_head, vph.VocabParallelLMHead)
        with self.assertRaises(RuntimeError):
            run(False)

    def test_fp8_head_under_attention_tp(self):
        """VOCAB_PARALLEL_FP8 under the TP8 layout: the head quantizes core's
        TP slice and builds the FP8 op with the group size; the DSpark Markov head
        then takes that FP8 slice (MARKOV_FP8_HEAD)."""
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import markov_shard

        for name, parallel, tp in (("TP8 layout", _tp8_parallel(), WORLD),):
            with self.subTest(name):
                rank = 5
                lm_head = _tp_lm_head(rank=rank)
                piece = lm_head.weight.detach().clone()
                model = _tp_model(lm_head)
                with (
                    mock.patch("torch.distributed.get_world_size", return_value=WORLD),
                    mock.patch("torch.distributed.get_rank", return_value=rank),
                    mock.patch(
                        "sglang.srt.runtime_context.get_parallel",
                        return_value=parallel,
                    ),
                    mock.patch(
                        "sglang_tpu.attn_tp_runtime.dsv41_tp8_layout_enabled",
                        return_value=True,
                    ),
                    tpu_envs.SGLANG_TPU_DSV41_VOCAB_PARALLEL_FP8.override(True),
                    tpu_envs.SGLANG_TPU_DSV41_MARKOV_FP8_HEAD.override(True),
                    mock.patch.object(vph, "_build_head_op", return_value=_FakeOp()),
                    mock.patch.object(
                        vph, "_build_head_op_fp8", return_value=_FakeOp()
                    ) as build_fp8,
                    mock.patch.object(
                        vph, "_build_head_op_fp8_top1", return_value=_FakeOp()
                    ),
                ):
                    self.assertTrue(vph.shard_lm_head(model))
                    self.assertTrue(markov_shard._fp8_head(model))
                build_fp8.assert_called_once_with(WORLD, VOCAB, WIDTH, tp)
                w8, scale = vph.quantize_slice_fp8(piece)
                head = model.lm_head
                self.assertTrue(torch.equal(head.weight_fp8.float(), w8.float()))
                self.assertTrue(torch.equal(head.weight_fp8_scale, scale))
                self.assertFalse(model.logits_processor.do_tensor_parallel_all_gather)

    def test_markov_fails_closed_without_the_split(self):
        from sglang_tpu.models.deepseek_v41.markov_shard import (
            tpu_dsv41_dspark_prepare_markov_after_load,
        )

        draft = SimpleNamespace(lm_head=_tp_lm_head())
        prepared = mock.patch(
            "sglang_tpu.models.deepseek_v41.markov_shard.prepare_markov_shard",
            return_value=True,
        )
        with (
            mock.patch(
                "sglang_tpu.attn_tp_runtime.dsv41_tp8_layout_enabled",
                return_value=True,
            ),
            prepared,
            self.assertRaises(RuntimeError),
        ):
            tpu_dsv41_dspark_prepare_markov_after_load(None, draft)
        # Off the layout it passes through unchanged.
        with (
            mock.patch(
                "sglang_tpu.attn_tp_runtime.dsv41_tp8_layout_enabled",
                return_value=False,
            ),
            prepared,
        ):
            self.assertEqual(
                tpu_dsv41_dspark_prepare_markov_after_load("r", draft), "r"
            )

    def test_load_fails_closed_when_the_split_is_off_or_rejected(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41.hooks import (
            tpu_dsv41_vocab_parallel_load_weights,
        )

        model = _tp_model(_tp_lm_head())
        model.config = SimpleNamespace(model_type="deepseek_v41")
        original = mock.Mock(return_value="loaded")
        with mock.patch(
            "sglang_tpu.attn_tp_runtime.dsv41_tp8_layout_enabled", return_value=True
        ):
            with tpu_envs.SGLANG_TPU_ENABLE_DSV41_VOCAB_PARALLEL_HEAD.override(False):
                with self.assertRaises(RuntimeError):
                    tpu_dsv41_vocab_parallel_load_weights(original, model, iter(()))
            with (
                tpu_envs.SGLANG_TPU_ENABLE_DSV41_VOCAB_PARALLEL_HEAD.override(True),
                mock.patch.object(vph, "shard_lm_head", return_value=False),
                self.assertRaises(RuntimeError),
            ):
                tpu_dsv41_vocab_parallel_load_weights(original, model, iter(()))
        # Off the policy a rejected split keeps the whole head, as before.
        with (
            mock.patch(
                "sglang_tpu.attn_tp_runtime.dsv41_tp8_layout_enabled",
                return_value=False,
            ),
            tpu_envs.SGLANG_TPU_ENABLE_DSV41_VOCAB_PARALLEL_HEAD.override(True),
            mock.patch.object(vph, "shard_lm_head", return_value=False),
        ):
            self.assertEqual(
                tpu_dsv41_vocab_parallel_load_weights(original, model, iter(())),
                "loaded",
            )


class TestPostLoadAndMarkovTiming(CustomTestCase):
    def test_post_load_requires_the_split_head_for_the_v41_target_only(self):
        class DeepseekV4ForCausalLM:  # the class name the check keys on
            pass

        target = DeepseekV4ForCausalLM()
        target.config = SimpleNamespace(model_type="deepseek_v41")
        target.lm_head = _tp_lm_head()
        on = mock.patch(
            "sglang_tpu.attn_tp_runtime.dsv41_tp8_layout_enabled", return_value=True
        )
        from sglang_tpu.envs import envs as tpu_envs

        with (
            on,
            tpu_envs.SGLANG_TPU_ENABLE_DSV41_VOCAB_PARALLEL_HEAD.override(False),
            self.assertRaises(RuntimeError),
        ):
            vph.check_attn_tp_head_split(target)
        model, _, _ = TestTp8LayoutHead._shard(TestTp8LayoutHead())
        target.lm_head = model.lm_head
        with on:
            vph.check_attn_tp_head_split(target)  # split: passes
            target.lm_head = _tp_lm_head()
            target.config.model_type = "deepseek_v4"  # V4.0: not checked
            vph.check_attn_tp_head_split(target)
            target.config.model_type = "deepseek_v41"
            draft = SimpleNamespace(config=target.config, lm_head=None)
            vph.check_attn_tp_head_split(
                draft
            )  # another class (the draft): not checked
        with mock.patch(
            "sglang_tpu.attn_tp_runtime.dsv41_tp8_layout_enabled", return_value=False
        ):
            vph.check_attn_tp_head_split(target)  # policy off

    def test_markov_after_load_waits_for_the_attached_head(self):
        from sglang_tpu.models.deepseek_v41 import markov_shard

        draft = SimpleNamespace(lm_head=None)
        with (
            mock.patch(
                "sglang_tpu.attn_tp_runtime.dsv41_tp8_layout_enabled", return_value=True
            ),
            mock.patch.object(markov_shard, "prepare_markov_shard", return_value=True),
        ):
            # The head is attached after the draft's own load: no raise here.
            self.assertEqual(
                markov_shard.tpu_dsv41_dspark_prepare_markov_after_load("r", draft), "r"
            )
            # At the first draft call an unsplit head with sharded tables raises.
            head = SimpleNamespace(**{markov_shard._W1: torch.zeros(1)})
            draft = SimpleNamespace(lm_head=_tp_lm_head(), markov_head=head)
            with self.assertRaises(RuntimeError):
                markov_shard.applies(draft, 1)


if __name__ == "__main__":
    unittest.main()
