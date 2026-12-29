"""GLM LoopLM sequence-parallel prefill (sglang_tpu/glm_loop_prefill_sp.py), host side.

Ranks run as threads over a TP group with XLA's tiled reduce-scatter and
all-gather semantics. A toy loop stack (a prelude slot, two loop cycles with
their damp blends, a coda) whose attention and FFN leave rank-partial sums
must give, under SP, the same final rows as the all-reduce path; which
forwards take SP; and the DSA indexer's keys and head weights gathered from
the shard.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import contextlib
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

import sglang_tpu.glm_loop_prefill_sp as sp
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.models import glm_loop
from sglang.srt.models.glm_loop import GlmLoopDecoderLayer, GlmLoopState
from sglang.srt.plugins.hook_registry import HookType
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import dsa_indexer_tpu
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.hooks import HOOKS

WORLD = 4
HIDDEN, LATENT, FFN = 16, 8, 12


class _Ranks:
    """``WORLD`` ranks as threads sharing one TP group's collectives."""

    def __init__(self, world=WORLD):
        self.world = world
        self.local = threading.local()
        self.barrier = threading.Barrier(world)
        self.sent = [None] * world
        self.collectives = 0

    def _exchange(self, x):
        me = self.local.rank
        self.sent[me] = x.clone()
        self.barrier.wait()
        blocks = list(self.sent)
        self.barrier.wait()
        self.collectives += me == 0
        return blocks

    def reduce_scatter(self, inp):
        """lax.psum_scatter(tiled=True): rank r gets rows [r * n, (r + 1) * n) of
        the rank-ordered sum."""
        me, n = self.local.rank, inp.shape[0] // self.world
        blocks = self._exchange(inp)
        total = blocks[0]
        for b in blocks[1:]:
            total = total + b
        return total[me * n : (me + 1) * n]

    def all_gather(self, inp):
        """lax.all_gather(tiled=True): every rank's block in rank order."""
        return torch.cat(self._exchange(inp), dim=0)

    def plan(self, rows):
        return sp.PrefillSpPlan(self.world, rows, self.all_gather, self.reduce_scatter)

    def parallel(self):
        return SimpleNamespace(tp_size=self.world)

    def run(self, fn):
        results, errors = [None] * self.world, []

        def worker(rank):
            self.local.rank = rank
            try:
                results[rank] = fn(rank)
            except BaseException as e:  # surface the first failure
                errors.append(e)
                self.barrier.abort()

        threads = [
            threading.Thread(target=worker, args=(r,)) for r in range(self.world)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]
        return results


class _AttnCtx:
    """get_attn_tp_context() per thread: holds the slot's attention inputs."""

    def __init__(self):
        self.inputs = None

    def set_attn_inputs(self, inputs):
        self.inputs = inputs

    def clear_attn_inputs(self):
        self.inputs = None

    def fetch_qkv_latent(self):
        return self.inputs.fetch_qkv_latent()


class _Norm(nn.Module):
    """RMSNorm with the fused-residual signature: norm(x) or norm(x, residual)."""

    def __init__(self, weight):
        super().__init__()
        self.weight = weight

    def forward(self, x, residual=None):
        if residual is not None:
            x = x + residual
            residual = x
        out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight
        return out if residual is None else (out, residual)


def _causal_mean(latent):
    """A token-mixing stand-in for attention: row t averages rows 0..t."""
    steps = torch.arange(1, latent.shape[0] + 1, dtype=latent.dtype).unsqueeze(1)
    return latent.cumsum(0) / steps


class _Attn:
    """Attention whose output is this rank's latent-column partial of the sum."""

    def __init__(self, w_qkv, w_out, rank, ctx, seen):
        self.w_qkv, self.w_out, self.rank, self.ctx, self.seen = (
            w_qkv,
            w_out,
            rank,
            ctx,
            seen,
        )

    def prepare_qkv_latent(self, hidden_states, forward_batch):
        return hidden_states @ self.w_qkv

    def __call__(
        self, positions, hidden_states, forward_batch, zero_allocator, prev_topk_indices
    ):
        latent = self.ctx.fetch_qkv_latent()
        self.seen.append((hidden_states.shape[0], latent.shape[0]))
        cols = LATENT // WORLD
        mine = slice(self.rank * cols, (self.rank + 1) * cols)
        return _causal_mean(latent)[:, mine] @ self.w_out[mine]


class _Mlp:
    """FFN whose output is this rank's intermediate-column partial of the sum."""

    def __init__(self, w1, w2, rank):
        self.w1, self.w2, self.rank = w1, w2, rank

    def __call__(self, x, forward_batch, gemm_output_zero_allocator):
        cols = FFN // WORLD
        mine = slice(self.rank * cols, (self.rank + 1) * cols)
        return torch.nn.functional.silu(x @ self.w1[:, mine]) @ self.w2[mine]


EXPERTS, TOP_K = WORLD, 2


def _route_rows(x, w_gate):
    """Per-row top-2 of 4 experts by sigmoid score, renormalized (f32 weights)."""
    scores = torch.sigmoid(x @ w_gate)
    weights, ids = scores.topk(TOP_K, dim=-1)
    return weights / weights.sum(-1, keepdim=True), ids


class _Moe:
    """A routed MoE: rank r holds expert r and adds its weighted output; every
    rank routes the rows it is given unless the caller passes the routes."""

    def __init__(self, w_gate, w_experts, rank, routed_by_caller):
        self.w_gate, self.w_experts, self.rank = w_gate, w_experts, rank
        self.routed_by_caller = routed_by_caller
        self.is_hash = False
        self.gate = SimpleNamespace(e_score_correction_bias_vl=None)

    def _expert_location_dispatch_info(self):
        return None

    def route(
        self,
        x,
        gemm,
        *,
        input_ids_global,
        num_token_non_padded,
        use_vision_topk,
        dispatch_info,
    ):
        weights, ids = _route_rows(x, self.w_gate)
        return SimpleNamespace(topk_weights=weights, topk_ids=ids)

    def __call__(self, x, forward_batch, gemm_output_zero_allocator, topk_output=None):
        self.routed_by_caller.append(topk_output is not None)
        if topk_output is None:
            weights, ids = _route_rows(x, self.w_gate)
        else:
            weights, ids = topk_output.topk_weights, topk_output.topk_ids
        mine = (weights * (ids == self.rank)).sum(-1, keepdim=True)
        return mine * torch.tanh(x @ self.w_experts[self.rank])


class _Slot:
    def before(self, prev):
        return prev

    def after(self, topk, forward_batch):
        return topk


class _Layer:
    open_region = GlmLoopDecoderLayer.open_region


# Slot 1 opens loop cycle 0, slot 2 commits it and opens cycle 1, slot 3 commits
# cycle 1 into the coda.
_LAYOUT = SimpleNamespace(
    first_cycle_start=1,
    first_coda_slot=3,
    loop_layers=1,
    cycle_index=lambda slot: slot - 1,
)
_REGION_ENTRIES = {1, 2, 3}
_NUM_SLOTS = 5


def _weights(seed=0):
    g = torch.Generator().manual_seed(seed)

    def rand(*shape, scale=0.3):
        return torch.randn(*shape, generator=g) * scale

    gates = nn.ModuleList([nn.Linear(HIDDEN, 1) for _ in range(2)])
    with torch.no_grad():
        for gate in gates:
            gate.weight.copy_(rand(1, HIDDEN))
            gate.bias.copy_(rand(1))
    return SimpleNamespace(
        embed=rand(64, HIDDEN, scale=1.0),
        slots=[
            SimpleNamespace(
                norm1=1 + rand(HIDDEN, scale=0.1),
                norm2=1 + rand(HIDDEN, scale=0.1),
                w_qkv=rand(HIDDEN, LATENT),
                w_out=rand(LATENT, HIDDEN),
                w1=rand(HIDDEN, FFN),
                w2=rand(FFN, HIDDEN),
                w_gate=rand(HIDDEN, EXPERTS, scale=1.0),
                w_experts=rand(EXPERTS, HIDDEN, HIDDEN),
            )
            for _ in range(_NUM_SLOTS)
        ],
        final_norm=1 + rand(HIDDEN, scale=0.1),
        gates=gates,
    )


def _model(weights, rank, ctx):
    """One rank's copy of the toy model: shared weights, its own loop state."""
    state = GlmLoopState(_LAYOUT)
    layers, seen, routed_by_caller = [], [], []
    for i, w in enumerate(weights.slots):
        layer = _Layer()
        layer.layer_id = i
        layer.loop_region_entry = i in _REGION_ENTRIES
        layer.loop_slot = _Slot()
        layer.loop_layout, layer.loop_state = _LAYOUT, state
        layer.loop_damp_gates = weights.gates
        layer.input_layernorm = _Norm(w.norm1)
        layer.post_attention_layernorm = _Norm(w.norm2)
        layer.self_attn = _Attn(w.w_qkv, w.w_out, rank, ctx, seen)
        layer.is_layer_sparse = i > 0
        layer.mlp = (
            _Moe(w.w_gate, w.w_experts, rank, routed_by_caller)
            if layer.is_layer_sparse
            else _Mlp(w.w1, w.w2, rank)
        )
        layers.append(layer)
    return SimpleNamespace(
        embed_tokens=lambda ids: weights.embed[ids],
        layers=layers,
        start_layer=0,
        end_layer=len(layers),
        norm=_Norm(weights.final_norm),
        seen=seen,
        routed_by_caller=routed_by_caller,
        state=state,
    )


def _all_reduce_path(weights, input_ids):
    """The ordinary forward: every rank holds every row; each sum is complete
    before the residual add (the rank-ordered sum the reduce-scatter takes)."""
    models = [_model(weights, r, None) for r in range(WORLD)]
    residual, pending = weights.embed[input_ids], None
    for i in range(_NUM_SLOTS):
        layers = [m.layers[i] for m in models]
        if layers[0].loop_region_entry:
            hidden = residual if pending is None else pending + residual
            residual, pending = layers[0].open_region(hidden), None
        if pending is None:
            attn_in = layers[0].input_layernorm(residual)
        else:
            attn_in, residual = layers[0].input_layernorm(pending, residual)
        latent = attn_in @ weights.slots[i].w_qkv
        cols = LATENT // WORLD
        attn_out = sum(
            _causal_mean(latent)[:, r * cols : (r + 1) * cols]
            @ weights.slots[i].w_out[r * cols : (r + 1) * cols]
            for r in range(WORLD)
        )
        ffn_in, residual = layers[0].post_attention_layernorm(attn_out, residual)
        pending = sum(layers[r].mlp(ffn_in, None, None) for r in range(WORLD))
    return models[0].norm(pending, residual)[0]


@contextlib.contextmanager
def _sp_rank_context(ranks, ctxs):
    """Per-thread get_parallel, rank tensor and attention context."""
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            mock.patch.object(sp, "get_parallel", side_effect=lambda: ranks.parallel())
        )
        stack.enter_context(
            mock.patch.object(
                sp, "get_xla_all_gather_op", return_value=ranks.all_gather
            )
        )
        stack.enter_context(
            mock.patch.object(
                sp,
                "_rank_tensor",
                side_effect=lambda axis, device: torch.tensor(ranks.local.rank),
            )
        )
        stack.enter_context(
            mock.patch.object(
                sp,
                "get_attn_tp_context",
                side_effect=lambda: ctxs[ranks.local.rank],
            )
        )
        recorder = SimpleNamespace(
            with_current_layer=lambda i: contextlib.nullcontext()
        )
        stack.enter_context(
            mock.patch.object(
                sp, "get_global_expert_distribution_recorder", return_value=recorder
            )
        )
        yield


class TestSequenceParallelStack(CustomTestCase):
    def test_final_rows_equal_all_reduce_path(self):
        """Every rank's SP output equals the all-reduce path's rows: RS / AG row
        order, the residual and the damp blend on the shard, and the exit gather.
        Also pins what the attention reads: its shard rows and the gathered
        latent."""
        rows = 8
        tokens = WORLD * rows
        weights = _weights()
        input_ids = torch.randint(
            0, 64, (tokens,), generator=torch.Generator().manual_seed(1)
        )
        expected = _all_reduce_path(weights, input_ids)

        ranks = _Ranks()
        ctxs = [_AttnCtx() for _ in range(WORLD)]
        plan = ranks.plan(rows)
        fb = SimpleNamespace()

        def rank_forward(rank):
            model = _model(weights, rank, ctxs[rank])
            out = sp.forward_model(
                model,
                plan=plan,
                input_ids=input_ids,
                positions=torch.arange(tokens),
                forward_batch=fb,
                input_embeds=None,
            )
            return out, model

        with _sp_rank_context(ranks, ctxs):
            results = ranks.run(rank_forward)

        for out, model in results:
            torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)
            self.assertEqual(set(model.seen), {(rows, tokens)})
            # Every MoE slot took the gathered routes of the ranks' own rows.
            self.assertEqual(model.routed_by_caller, [True] * (_NUM_SLOTS - 1))
            # The coda slot cleared the loop state; no full-row tensor stayed in it.
            self.assertIsNone(model.state.cycle_input)
        # Per slot: two reduce-scatters (slot 0's input has no pending sum), the
        # latent and FFN-input gathers, the routes' gather on MoE slots; plus the
        # exit's reduce-scatter and gather.
        self.assertEqual(ranks.collectives, 4 * _NUM_SLOTS - 1 + (_NUM_SLOTS - 1) + 2)

    def test_region_state_holds_shard_rows(self):
        """Under SP the damp blend's cycle input and beta are this rank's rows:
        a full-row value there would blend another rank's tokens."""
        rows = 8
        tokens = WORLD * rows
        weights = _weights(seed=3)
        ranks = _Ranks()
        ctxs = [_AttnCtx() for _ in range(WORLD)]
        plan = ranks.plan(rows)
        input_ids = torch.arange(tokens) % 64

        def rank_forward(rank):
            model = _model(weights, rank, ctxs[rank])
            carry = sp.SpCarry(sp.own_rows(weights.embed[input_ids], plan), None)
            shapes = []
            for i, layer in enumerate(model.layers[:3]):
                carry, _ = sp.forward_layer(
                    layer,
                    plan=plan,
                    positions=torch.arange(tokens),
                    carry=carry,
                    forward_batch=SimpleNamespace(),
                    zero_allocator=None,
                    gemm_output_zero_allocator=None,
                    prev_topk_indices=None,
                )
                if layer.loop_region_entry:
                    shapes.append(
                        (model.state.cycle_input.shape, model.state.beta.shape)
                    )
            return shapes, carry.residual.shape, carry.pending.shape

        with _sp_rank_context(ranks, ctxs):
            results = ranks.run(rank_forward)
        for shapes, residual_shape, pending_shape in results:
            self.assertEqual(shapes, [((rows, HIDDEN), (rows, 1))] * 2)
            self.assertEqual(residual_shape, (rows, HIDDEN))
            self.assertEqual(pending_shape, (tokens, HIDDEN))


class TestWhichForwardsTakeSp(CustomTestCase):
    def _plan(
        self, mode, tokens, *, tbo=False, capture=False, min_tokens=2048, world=16
    ):
        switch = sp.GlmLoopPrefillSp(
            min_tokens=min_tokens, world=world, all_gather=None, reduce_scatter=None
        )
        fb = SimpleNamespace(forward_mode=mode, can_run_tbo=tbo)
        plan = switch.plan_for(fb, num_tokens=tokens, captures_aux=capture)
        return None if plan is None else (plan.world, plan.rows)

    def test_prefill_buckets(self):
        self.assertEqual(self._plan(ForwardMode.EXTEND, 8192), (16, 512))
        self.assertEqual(self._plan(ForwardMode.EXTEND, 2048), (16, 128))
        self.assertEqual(self._plan(ForwardMode.EXTEND, 6144), (16, 384))

    def test_ordinary_path_kept(self):
        """Per-rank rows off a multiple of 128 would make XLA's reduce-scatter an
        all-reduce; decode, verify, draft and mixed batches keep today's graph."""
        cases = [
            (ForwardMode.EXTEND, 1024, {}),
            (ForwardMode.EXTEND, 3072, {}),
            (ForwardMode.EXTEND, 4096, {"min_tokens": 8192}),
            (ForwardMode.MIXED, 8192, {}),
            (ForwardMode.DECODE, 8192, {}),
            (ForwardMode.TARGET_VERIFY, 8192, {}),
            (ForwardMode.DRAFT_EXTEND_V2, 8192, {}),
            (ForwardMode.EXTEND, 8192, {"tbo": True}),
            (ForwardMode.EXTEND, 8192, {"capture": True}),
        ]
        for mode, tokens, kw in cases:
            with self.subTest(mode=mode, tokens=tokens, **kw):
                self.assertIsNone(self._plan(mode, tokens, **kw))

    def test_seam_hook(self):
        """The plugin answers core's seam by name: renaming either side would
        leave SP silently off. Flag unset keeps core's None; set, the switch."""
        targets = {target: (fn, kind) for target, fn, kind in HOOKS}
        fn, kind = targets["sglang.srt.models.glm_loop.build_glm_loop_prefill_sp"]
        self.assertIs(kind, HookType.AROUND)
        self.assertTrue(callable(glm_loop.build_glm_loop_prefill_sp))
        with mock.patch.object(sp, "_ineligible_reason", return_value=None):
            self.assertIsNone(fn(glm_loop.build_glm_loop_prefill_sp, None))
            with tpu_envs.SGLANG_TPU_GLM_LOOP_PREFILL_SP_MIN_TOKENS.override(2048):
                with (
                    mock.patch.object(
                        sp, "get_parallel", return_value=SimpleNamespace(tp_size=16)
                    ),
                    mock.patch.object(sp, "get_xla_all_gather_op", return_value="ag"),
                    mock.patch.object(
                        sp, "get_xla_reduce_scatter_op", return_value="rs"
                    ),
                ):
                    switch = fn(glm_loop.build_glm_loop_prefill_sp, None)
        self.assertIsInstance(switch, sp.GlmLoopPrefillSp)
        self.assertEqual((switch.min_tokens, switch.world), (2048, 16))

    def test_moe_takes_caller_routes_only_on_the_no_a2a_path(self):
        """SP hands DeepseekV2MoE its gathered routes; an a2a dispatcher would
        route the rows anew and silently drop them, so the seam refuses."""
        from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

        routes, x = object(), torch.zeros(4, HIDDEN)
        moe = SimpleNamespace(_enable_a2a_moe=False, forward_normal=mock.Mock())
        DeepseekV2MoE.forward(moe, x, topk_output=routes)
        self.assertIs(moe.forward_normal.call_args.kwargs["topk_output"], routes)
        moe._enable_a2a_moe = True
        with self.assertRaises(ValueError):
            DeepseekV2MoE.forward(moe, x, topk_output=routes)


class _Linear:
    def __init__(self, w):
        self.w = w

    def __call__(self, x):
        return x @ self.w, None


class TestIndexerFromShard(CustomTestCase):
    def test_keys_and_head_weights_equal_unsharded(self):
        """The index keys (normed, rotated) and head weights the indexer hands
        the top-k op are the same rows whether x is the full input or the rank's
        token shard."""
        rows, tokens, heads, dim = 4, WORLD * 4, 2, 8
        g = torch.Generator().manual_seed(5)
        x = torch.randn(tokens, HIDDEN, generator=g)
        q_lora = torch.randn(tokens, LATENT, generator=g)
        indexer = SimpleNamespace(
            wq_b=_Linear(torch.randn(LATENT, heads * dim, generator=g)),
            wk=_Linear(torch.randn(HIDDEN, dim, generator=g)),
            weights_proj=_Linear(torch.randn(HIDDEN, heads, generator=g)),
            k_norm=lambda k: k / k.norm(dim=-1, keepdim=True),
            n_heads=heads,
            head_dim=dim,
            skip_rope=False,
            rope_head_dim=4,
            rotary_emb=lambda pos, q, k: (q * 2, k * 3),
            softmax_scale=0.5,
            bf16_head_gate=False,
        )

        def run(x_in):
            seen = {}

            def index_topk(**kw):
                seen.update(key=kw["key"], head_weights=kw["head_weights"])
                return None

            dsa_indexer_tpu.indexer_forward(
                indexer,
                backend=SimpleNamespace(index_topk=index_topk),
                x=x_in,
                q_lora=q_lora,
                positions=torch.arange(tokens),
                forward_batch=None,
                layer_id=0,
            )
            return seen

        expected = run(x)
        ranks = _Ranks()
        with (
            mock.patch.object(sp, "get_parallel", side_effect=lambda: ranks.parallel()),
            mock.patch.object(
                sp, "get_xla_all_gather_op", return_value=ranks.all_gather
            ),
        ):
            results = ranks.run(lambda r: run(x[r * rows : (r + 1) * rows]))
        for seen in results:
            torch.testing.assert_close(seen["key"], expected["key"])
            torch.testing.assert_close(seen["head_weights"], expected["head_weights"])
        self.assertEqual(ranks.collectives, 1)  # keys and weights in one gather

    def test_shard_must_tile_the_tokens(self):
        ranks = _Ranks(world=1)
        ranks.local.rank = 0
        with mock.patch.object(
            sp, "get_parallel", return_value=SimpleNamespace(tp_size=4)
        ):
            with self.assertRaises(RuntimeError):
                sp.gather_shard_rows(torch.zeros(3, 2), num_tokens=16)


if __name__ == "__main__":
    unittest.main()
