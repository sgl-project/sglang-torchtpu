"""Inkling short convolution (sconv) on TPU vs a port of the reference kernel.

Runs ``sglang_tpu_pallas::inkling_sconv`` through torch_tpu, as serving does,
against an eager CPU port of ``tml/kernels/sconv.py`` (static and dynamic taps,
residual, ``(W [* 2] + 1) ** -0.5`` scale) plus its conv-state update.
"""

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=240, suite="stage-a-test-tpu-unit", chips=1)

import unittest

import torch

from sglang.test.test_utils import CustomTestCase

WIDTH = 4
HEAD_DIM = 128
NUM_SLOTS = 12


def _has_torch_tpu() -> bool:
    try:
        return bool(torch.accelerator.is_available())
    except Exception:
        return False


def _reference(x, state, weight, query_start_loc, slots, seq_lens, dyn=None):
    """(y, new state) per sequence, as the reference kernel + cache update."""
    dynamic = dyn is not None
    y = torch.zeros(x.shape, dtype=torch.float32)
    state = state.clone()
    scale = (WIDTH * (2 if dynamic else 1) + 1) ** -0.5
    for s, slot in enumerate(slots.tolist()):
        start, end = query_start_loc[s].item(), query_start_loc[s + 1].item()
        length = end - start
        xs = x[start:end].float()
        has_init = seq_lens[s].item() > length
        prefix = state[slot].float() if has_init else torch.zeros(WIDTH - 1, x.shape[1])
        full = torch.cat([prefix, xs])
        acc = torch.zeros(length, x.shape[1])
        for lag in range(WIDTH):
            src = full[WIDTH - 1 - lag : WIDTH - 1 - lag + length]
            if dynamic:
                per_head = dyn[start:end, :, lag].float()
                tap = weight[lag].float() + per_head.repeat_interleave(HEAD_DIM, 1)
            else:
                tap = weight[:, WIDTH - 1 - lag].to(x.dtype).float()
            acc += src * tap
        y[start:end] = (acc + xs) * scale
        state[slot] = full[-(WIDTH - 1) :].to(state.dtype)
    return y.to(x.dtype), state


@unittest.skipUnless(_has_torch_tpu(), "Requires torch_tpu")
class TestSconvAttention(CustomTestCase):
    def setUp(self):
        from sglang_tpu.attention_inkling_sconv_pallas import build_sconv_pallas_op

        self.op = build_sconv_pallas_op()
        torch.manual_seed(0)

    def _inputs(self, num_tokens, dim, dynamic):
        x = torch.randn(num_tokens, dim).to(torch.bfloat16)
        if dynamic:
            weight = (torch.randn(WIDTH, dim) * 0.3).to(torch.bfloat16)
            dyn = (torch.randn(num_tokens, dim // HEAD_DIM, WIDTH) * 0.3).to(
                torch.bfloat16
            )
        else:
            # f32 storage checks the round-to-activation-dtype step.
            weight, dyn = torch.randn(dim, WIDTH) * 0.3, None
        return x, weight, dyn

    def _run(
        self, x, state, weight, lens, slots, prefix, *, dyn=None, decode=False, track=()
    ):
        """Runs the op on device; returns (y, new state) on the host.

        ``track`` is one (snapshot slot, boundary within the request or -1) per request.
        """

        def ids(values):
            return torch.tensor(values, dtype=torch.int32).to("tpu")

        starts = torch.tensor([0, *lens]).cumsum(0).tolist()
        num_seqs = len(lens)
        state_tpu = state.unsqueeze(2).to("tpu")
        plan = {}
        if track:
            plan["track_indices"] = ids([slot for slot, _ in track])
            ends = [
                -1 if end < 0 else start + end for (_, end), start in zip(track, starts)
            ]
            plan["track_end"] = ids(ends)
        y = self.op(
            x.to("tpu"),
            state_tpu,
            weight.to("tpu"),
            ids(starts),
            ids(slots),
            ids([num_seqs if decode else 0, num_seqs if decode else 0, num_seqs]),
            ids([p + n for p, n in zip(prefix, lens)]),
            dyn=None if dyn is None else dyn.to("tpu"),
            batched_only=decode,
            prefill_only=not decode,
            **plan,
        )
        return y.cpu(), state_tpu.cpu().squeeze(2)

    def _check(self, actual, expected):
        torch.testing.assert_close(
            actual[0].float(), expected[0].float(), atol=2e-2, rtol=1e-2
        )
        # The state holds raw inputs: exact.
        torch.testing.assert_close(actual[1], expected[1], atol=0, rtol=0)

    def _ragged_prefill(self, dynamic):
        lens = [1, 2, 3, 63, 64, 65, 200]
        slots = [3, 1, 7, 2, 9, 5, 11]
        # Alternate fresh and resumed requests; fresh slots hold stale state.
        prefix = [0 if i % 2 else 5 for i in range(len(lens))]
        for dim in (128, 256, 4608):
            with self.subTest(dim=dim):
                padding = 5
                x, weight, dyn = self._inputs(sum(lens) + padding, dim, dynamic)
                state = torch.randn(NUM_SLOTS, WIDTH - 1, dim)
                qsl = torch.tensor([0, *lens]).cumsum(0)
                actual = self._run(x, state, weight, lens, slots, prefix, dyn=dyn)
                expected = _reference(
                    x,
                    state,
                    weight,
                    qsl,
                    torch.tensor(slots),
                    torch.tensor(prefix) + torch.tensor(lens),
                    dyn,
                )
                self._check(actual, expected)
                # Padding rows are zero; null slot 0 and unused slots untouched.
                self.assertEqual(actual[0][-padding:].abs().max().item(), 0)
                for slot in set(range(NUM_SLOTS)) - set(slots):
                    self.assertTrue(torch.equal(actual[1][slot], state[slot]))

    def test_static_ragged_prefill(self):
        self._ragged_prefill(dynamic=False)

    def test_dynamic_ragged_prefill(self):
        self._ragged_prefill(dynamic=True)

    def test_chunked_prefill_matches_one_shot(self):
        """A prefill split mid-tile resumes from the state the first chunk wrote."""
        dim, slot = 256, 4
        x, weight, _ = self._inputs(200, dim, dynamic=False)
        state = torch.randn(NUM_SLOTS, WIDTH - 1, dim)
        y_full, state_full = self._run(x, state, weight, [200], [slot], [0])
        y_a, state = self._run(x[:77], state, weight, [77], [slot], [0])
        y_b, state = self._run(x[77:], state, weight, [123], [slot], [77])
        torch.testing.assert_close(torch.cat([y_a, y_b]), y_full, atol=0, rtol=0)
        self.assertTrue(torch.equal(state, state_full))

    def _decode_matches_one_shot(self, dynamic):
        # More requests than one decode tile holds.
        num_reqs, prompt, steps, dim = 37, 9, 4, 256
        slots = list(range(1, num_reqs + 1))
        x, weight, dyn = self._inputs(num_reqs * (prompt + steps), dim, dynamic)
        x = x.view(num_reqs, prompt + steps, dim)
        if dynamic:
            dyn = dyn.view(num_reqs, prompt + steps, -1, WIDTH)
        state = torch.randn(num_reqs + 1, WIDTH - 1, dim)

        def tokens(t, lo, hi):
            return None if t is None else t[:, lo:hi].reshape(-1, *t.shape[2:])

        full = self._run(
            tokens(x, 0, prompt + steps),
            state,
            weight,
            [prompt + steps] * num_reqs,
            slots,
            [0] * num_reqs,
            dyn=tokens(dyn, 0, prompt + steps),
        )
        y, state = self._run(
            tokens(x, 0, prompt),
            state,
            weight,
            [prompt] * num_reqs,
            slots,
            [0] * num_reqs,
            dyn=tokens(dyn, 0, prompt),
        )
        outputs = [y.view(num_reqs, prompt, dim)]
        for step in range(prompt, prompt + steps):
            y, state = self._run(
                tokens(x, step, step + 1),
                state,
                weight,
                [1] * num_reqs,
                slots,
                [step] * num_reqs,
                dyn=tokens(dyn, step, step + 1),
                decode=True,
            )
            outputs.append(y.view(num_reqs, 1, dim))
        torch.testing.assert_close(
            torch.cat(outputs, 1).reshape(-1, dim), full[0], atol=0, rtol=0
        )
        self.assertTrue(torch.equal(state, full[1]))

    def test_radix_snapshot_is_the_prefix_state(self):
        """A tracked row writes its state at the boundary (a 64-token tile end, mid-prefill
        or at the end) into its snapshot slot; outputs, active slots and untracked slots
        are as without a plan, and a decode snapshot is the post-token state."""
        dim = 256
        lens, slots, prefix = [200, 80, 64], [3, 5, 4], [0, 5, 0]
        track = [(7, 128), (9, -1), (10, 64)]
        x, weight, _ = self._inputs(sum(lens) + 4, dim, dynamic=False)
        state = torch.randn(NUM_SLOTS, WIDTH - 1, dim)
        plain = self._run(x, state, weight, lens, slots, prefix)
        y, new = self._run(x, state, weight, lens, slots, prefix, track=track)
        self.assertTrue(torch.equal(y, plain[0]))
        boundary = _reference(
            x[:128], state, weight, *map(torch.tensor, ([0, 128], [3], [128]))
        )[1][3]
        self.assertTrue(torch.equal(new[7], boundary))
        self.assertTrue(torch.equal(new[10], plain[1][4]))
        for slot in set(range(NUM_SLOTS)) - {7, 10}:
            self.assertTrue(torch.equal(new[slot], plain[1][slot]))

        x, _, _ = self._inputs(3, dim, dynamic=False)
        decode = dict(decode=True, track=[(7, 1), (9, -1), (10, 1)])
        _, after = self._run(x, new, weight, [1] * 3, slots, [200, 85, 64], **decode)
        self.assertTrue(torch.equal(after[7], after[3]))
        self.assertTrue(torch.equal(after[10], after[4]))
        self.assertTrue(torch.equal(after[9], new[9]))

    def test_static_decode_matches_one_shot(self):
        self._decode_matches_one_shot(dynamic=False)

    def test_dynamic_decode_matches_one_shot(self):
        self._decode_matches_one_shot(dynamic=True)


class _ConvPool:
    """The backend's conv-state stream as direct_compile's KV pool."""

    def __init__(self, conv):
        self.conv = conv

    def get_state(self):
        return [self.conv[0][0]]

    def set_state(self, state):
        self.conv[0][0] = state[0]


@unittest.skipUnless(_has_torch_tpu(), "Requires torch_tpu")
class TestSconvBackendVerifyCompile(CustomTestCase):
    def test_target_verify_forward_compiles(self):
        """The backend's target-verify forward compiles under direct_compile and
        matches the op run eagerly on int32 lengths that include the verify window.
        With int64 lengths the op fails to compile, so the server cannot warm up."""
        from collections import defaultdict
        from types import SimpleNamespace

        from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang_tpu.attention_inkling_sconv_pallas import (
            TpuInklingSconvBackend,
            build_sconv_pallas_op,
        )
        from sglang_tpu.compilation.direct_compile import direct_compile

        dim, width, rows = 256, 3, 16
        torch.manual_seed(0)
        state = torch.randn(rows, WIDTH - 1, 1, dim)
        x = torch.randn(2 * width, dim).to(torch.bfloat16)
        weight = (torch.randn(dim, 1, WIDTH) * 0.3).to(torch.bfloat16)
        conv = [[state.to("tpu")]]
        backend = object.__new__(TpuInklingSconvBackend)
        backend._distribution_cache = {}
        backend._query_start_loc_cache = {}
        backend._slot_memo = None
        backend._state_ids = IdSpace(key=("mamba", None))
        backend._extra_buffer_enabled = False
        backend._spec_window = width
        # AT_SLOT: each request reads its committed state from its slot row.
        backend._read_offsets_pool = torch.full((rows,), -1, dtype=torch.int32).to(
            "tpu"
        )
        backend._sconv_op = build_sconv_pallas_op()
        backend.req_to_token_pool = SimpleNamespace(
            mamba_pool=SimpleNamespace(
                mamba_cache=SimpleNamespace(conv=conv),
                window_bases=lambda req: 4 + req.clamp(min=0) * width,
            ),
            mamba_map=defaultdict(int),
            get_mamba_indices=lambda indices: indices,
            translate_mamba_indices=lambda indices: indices,
            req_index_to_mamba_index_mapping=torch.zeros(1, dtype=torch.int32),
            mamba_v2p_table=None,
        )
        seq_lens = torch.tensor([9, 6])
        batch = SimpleNamespace(
            seq_lens=seq_lens.to("tpu"),
            forward_mode=ForwardMode.TARGET_VERIFY,
            req_pool_indices=torch.tensor([1, 2]).to("tpu"),
            mamba_track_mask=None,
            spec_info=SimpleNamespace(num_tokens_per_req=width),
        )
        backend.init_forward_metadata(batch)
        state_rows, read_offsets = backend._state_rows()

        def forward(metadata, x, weight):
            with backend.bind_traced_metadata(metadata):
                return backend.run_sconv(x, layer_id=0, stream=0, weight=weight)

        compiled = direct_compile(
            forward,
            specialization_key=lambda metadata, x, weight: (tuple(x.shape),),
            kv_pool=_ConvPool(conv),
        )
        with torch.no_grad():
            y = compiled(backend.traced_metadata(), x.to("tpu"), weight.to("tpu"))
        expected_state = state.to("tpu")
        expected_y = backend._sconv_op(
            x.to("tpu"),
            expected_state,
            weight.to("tpu"),
            torch.tensor([0, width, 2 * width], dtype=torch.int32).to("tpu"),
            state_rows,
            torch.tensor([2, 2, 2], dtype=torch.int32).to("tpu"),
            (seq_lens + width).to(torch.int32).to("tpu"),
            read_offsets=read_offsets,
            batched_only=True,
            num_spec_tokens=width - 1,
        )
        torch.testing.assert_close(y.cpu(), expected_y.cpu(), atol=0, rtol=0)
        self.assertTrue(torch.equal(conv[0][0].cpu(), expected_state.cpu()))


@unittest.skipUnless(_has_torch_tpu(), "Requires torch_tpu")
class TestSconvSpecPrefixCache(CustomTestCase):
    def test_verify_snapshot_restores_the_boundary_state(self):
        """Speculative decoding with the prefix cache, through the backend's compiled
        extend and target-verify forwards and the pool's compiled commit. A verify
        window crossing a track boundary snapshots the state at the boundary, not at
        the window end; a request restored from it continues like a one-shot prefill."""
        from collections import defaultdict
        from types import SimpleNamespace

        from sglang.srt.configs.inkling import (
            InklingConvCacheParams,
            InklingConvStateShape,
        )
        from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang_tpu.attention_inkling_sconv_pallas import (
            TpuInklingSconvBackend,
            build_sconv_pallas_op,
        )
        from sglang_tpu.compilation.direct_compile import direct_compile
        from sglang_tpu.mamba_pool import TpuMambaPool, verify_track_steps

        dim, width, grid = 256, 8, 64
        # Request row r owns state slot r + 1.
        prompt, last_step, total = 60, 5, 100
        pool = TpuMambaPool(
            size=6,
            spec_state_size=4,
            cache_params=InklingConvCacheParams(
                shape=InklingConvStateShape(
                    conv=[(WIDTH - 1, dim)], temporal=(0, 0, 0)
                ),
                layers=[0],
            ),
            mamba_layer_ids=[0],
            device="tpu",
            speculative_num_draft_tokens=width,
            speculative_eagle_topk=1,
        )
        conv = pool.mamba_cache.conv
        backend = object.__new__(TpuInklingSconvBackend)
        backend._distribution_cache = {}
        backend._query_start_loc_cache = {}
        backend._slot_memo = None
        backend._state_ids = IdSpace(key=("mamba", None))
        backend._extra_buffer_enabled = False
        backend._spec_window = width
        backend._read_offsets_pool = pool.checkpoint_read_offsets
        backend._sconv_op = build_sconv_pallas_op()
        backend.req_to_token_pool = SimpleNamespace(
            mamba_pool=pool,
            mamba_map=defaultdict(int),
            get_mamba_indices=lambda rows: rows + 1,
            translate_mamba_indices=lambda indices: indices,
            req_index_to_mamba_index_mapping=torch.zeros(1, dtype=torch.int32),
            mamba_v2p_table=None,
        )

        def forward(metadata, x, weight):
            with backend.bind_traced_metadata(metadata):
                return backend.run_sconv(x, layer_id=0, stream=0, weight=weight)

        compiled = direct_compile(
            forward,
            specialization_key=lambda metadata, x, weight: (
                tuple(x.shape),
                metadata.read_offsets is None,
            ),
            kv_pool=_ConvPool(conv),
        )
        torch.manual_seed(0)
        x = torch.randn(total, dim).to(torch.bfloat16)
        weight = (torch.randn(dim, 1, WIDTH) * 0.3).to(torch.bfloat16).to("tpu")

        def run(mode, row, prefix, tokens):
            # A verify's lengths exclude its window; the kernel adds it.
            lens = prefix + tokens.shape[0] - (width if mode.is_target_verify() else 0)
            backend.init_forward_metadata(
                SimpleNamespace(
                    seq_lens=torch.tensor([lens]).to("tpu"),
                    forward_mode=mode,
                    req_pool_indices=torch.tensor([row]).to("tpu"),
                    extend_seq_lens=torch.tensor([tokens.shape[0]]).to("tpu"),
                    mamba_track_mask=None,
                    spec_info=SimpleNamespace(num_tokens_per_req=width),
                )
            )
            with torch.no_grad():
                return compiled(
                    backend.traced_metadata(), tokens.to("tpu"), weight
                ).cpu()

        def state(row):
            return conv[0][0][row].cpu()

        def inputs(end):
            # The conv state holds the last K - 1 inputs.
            return x[end - (WIDTH - 1) : end].float().unsqueeze(1)

        # Row 1 (slot 2) prefills 60 tokens, verifies 60..67 and accepts 6: the
        # 64 boundary is window step 3, the committed state window step 5.
        run(ForwardMode.EXTEND, 1, 0, x[:prompt])
        run(ForwardMode.TARGET_VERIFY, 1, prompt, x[prompt : prompt + width])
        last_steps = torch.tensor([last_step]).to("tpu")
        steps = verify_track_steps(torch.tensor([prompt]).to("tpu"), last_steps, grid)
        self.assertEqual(steps.cpu().tolist(), [grid - prompt - 1])
        track_slot = 5
        backend.commit_verified_states(
            None,
            torch.tensor([2]).to("tpu"),
            last_steps,
            torch.tensor([track_slot]),
            steps,
            None,
        )
        self.assertTrue(torch.equal(state(track_slot), inputs(grid)))
        window = pool.window_start + 1 * width
        self.assertTrue(
            torch.equal(state(window + last_step), inputs(prompt + last_step + 1))
        )
        self.assertEqual(pool.checkpoint_read_offsets[2].item(), last_step)
        # Row 0 (slot 1) prefills all 100 tokens in one shot as the reference.
        y_ref = run(ForwardMode.EXTEND, 0, 0, x[:total])
        # A hit: row 3 (slot 4) restores the snapshot and prefills the rest.
        pool.clear_slots(torch.tensor([4]))
        pool.copy_from(torch.tensor([track_slot]), torch.tensor([4]))
        y_hit = run(ForwardMode.EXTEND, 3, grid, x[grid:total])
        self.assertTrue(torch.equal(y_hit, y_ref[grid:total]))
        self.assertTrue(torch.equal(state(4), state(1)))
        self.assertTrue(torch.equal(state(1), inputs(total)))


class TestSconvStatePool(CustomTestCase):
    def test_conv_only_pool_layout(self):
        """Inkling's (K-1, dim) conv tuples map to kernel-native [slots, K-1, 1, dim]
        streams, and a conv-only model allocates and transfers no recurrent state."""
        from sglang.srt.configs.inkling import (
            InklingConvCacheParams,
            InklingConvStateShape,
        )
        from sglang_tpu.mamba_pool import TpuMambaPool

        shape = InklingConvStateShape(
            conv=[(WIDTH - 1, 256), (WIDTH - 1, 128)], temporal=(0, 0, 0)
        )
        pool = TpuMambaPool(
            size=4,
            spec_state_size=4,
            cache_params=InklingConvCacheParams(shape=shape, layers=[0, 2]),
            mamba_layer_ids=[0, 2],
            device="cpu",
        )
        layer = pool.mamba_cache.at_layer_idx(1)
        self.assertEqual(
            [tuple(t.shape) for t in layer.conv], [(5, 3, 1, 256), (5, 3, 1, 128)]
        )
        self.assertIsNone(layer.temporal)
        states = pool.get_state()
        self.assertEqual(len(states), 4)
        pool.set_state(states)
        self.assertEqual(
            {kind for kind, *_ in pool._iter_transfer_state_entries()}, {"conv"}
        )
        pool.copy_from(torch.tensor([1]), torch.tensor([2]))


if __name__ == "__main__":
    unittest.main()
