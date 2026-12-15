# SPDX-License-Identifier: Apache-2.0
"""ShortConv outputs and persistent history against a grouped-conv1d reference.

CPU cases interpret the Pallas kernel; TPU cases exercise device lowering and
in-place state writes. No model weights or server are needed.
"""

import importlib.util
import itertools
import unittest
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.linear.short_conv_backend import ShortConvMetadata
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci, register_tpu_ci
from sglang.test.cpu_test_utils import parametrize
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.attention_short_conv import short_conv

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_tpu_ci(
    est_time=120,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "lfm2", "short-conv"],
)


def _reference(x, weight, bias, state, slots, lengths, has_prefix):
    """Run one independent depthwise convolution per real request on CPU."""
    output = torch.zeros_like(x)
    next_state = state.clone()
    offset = 0
    for slot, length, prefix in zip(slots, lengths, has_prefix):
        if slot > 0 and length > 0:
            history = (
                state[slot, :, 0] if prefix else torch.zeros_like(state[slot, :, 0])
            )
            sequence = torch.cat((history, x[offset : offset + length].float()))
            result = F.conv1d(
                sequence.T.unsqueeze(0),
                weight.float().unsqueeze(1),
                bias=None if bias is None else bias.float(),
                groups=x.shape[1],
            )
            output[offset : offset + length] = result.squeeze(0).T.to(x.dtype)
            next_state[slot, :, 0] = sequence[-(weight.shape[1] - 1) :]
        offset += length
    return output, next_state


# The first prefix ends one row into the next 32-token window. The one-token
# prefix that follows must retain an unrounded FP32 row from its own slot.
_RAGGED_PREFILL = (
    [65, 0, 1, 137, 3],  # lengths
    [3, 2, 1, 4, 0],  # slots
    [True, True, True, False, False],  # has_prefix
)


# At C=2048, 64 physical requests fill the 1 MiB FP32 history bank.
_PACKED_BATCHES = (64, 65)


def _packed_prefill_replays(batch):
    # Slot 1 spans rows [31, 129). After repeated empty requests, slot 6
    # occupies the last tile alone and must retain its newest FP32 history row.
    padding = batch - 7
    lengths = [31, 0, 0, 98, 1, 126] + [0] * padding + [1]
    slots = [3, 2, 5, 1, 0, 4] + [0] * padding + [6]
    prefix = [False, True, True, True, True, False] + [False] * padding + [True]
    return (
        (lengths, slots, prefix),
        ([0] * batch, slots, prefix),
        (lengths, [0] * batch, prefix),
    )


def _single_prefill_replays(tokens):
    # Four full tiles at 1024, one extra row at 1025. Reuse the same pool
    # and bucket so the short continuation must keep the previous last row.
    return (
        ([tokens], [3], [False]),
        ([tokens], [3], [True]),
        ([1], [3], [True]),
        ([tokens], [0], [True]),
    )


_WIDE_DECODE_BATCHES = (1, 8, 32, 48, 64)


def _wide_decode_replays(batch):
    dense = list(range(2, batch + 2))
    if batch == 1:
        return dense, [0]
    # Keep both endpoints intact: they cannot prove the whole run is contiguous.
    reordered = dense.copy()
    reordered[1:-1] = np.random.default_rng(42).permutation(dense[1:-1]).tolist()
    masked = dense.copy()
    # At C=2048 each DMA group spans 16 rows. Exercise unequal live counts
    # across a boundary, an empty middle group, and a zero-byte final drain.
    if batch == 48:
        masked[16:32] = [0] * 16
        return dense, reordered, masked, [0] * batch
    masked[batch // 2] = 0
    if batch >= 32:
        masked[5] = 0
        masked[15:17] = [0, 0]
    return dense, reordered, masked


@unittest.skipUnless(importlib.util.find_spec("torch_tpu"), "requires torch_tpu")
class TestShortConvTPU(CustomTestCase):
    device = "tpu"
    channels = 128

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        import torch_tpu  # noqa: F401

    def setUp(self):
        self.generator = torch.Generator().manual_seed(42)

    def _randn(self, *shape, dtype=torch.float32):
        return torch.randn(*shape, generator=self.generator).to(dtype)

    def _prefill(self, x, weight, bias, state, slots, lengths, has_prefix):
        boundaries = [0, *itertools.accumulate(lengths)]
        metadata = ShortConvMetadata(
            layer_cache=SimpleNamespace(conv=[state]),
            cache_indices=torch.tensor(slots, device=self.device),
            query_start_loc=torch.tensor(boundaries, device=self.device),
            has_initial_state=torch.tensor(has_prefix, device=self.device),
        )
        return short_conv(x, weight, bias, metadata, ForwardMode.EXTEND)

    def _assert_result(self, actual, state, expected, expected_state):
        tolerance = 1e-2 if actual.dtype == torch.bfloat16 else 1e-5
        torch.testing.assert_close(
            actual.cpu(), expected, rtol=tolerance, atol=tolerance
        )
        torch.testing.assert_close(state.cpu(), expected_state, rtol=0, atol=0)

    def test_packed_prefill_preserves_request_boundaries_and_inactive_slots(self):
        # Includes a zero-length real request, repeated null slots, dirty history
        # on fresh requests, and token padding after the last real sequence.
        slots = [3, 2, 1, 4, 0, 0]
        lengths = [1, 0, 4, 2, 1, 0]
        has_prefix = [False, True, True, False, False, False]
        channels = self.channels
        for width, dtype, use_bias in itertools.product(
            (2, 3, 4), (torch.float32, torch.bfloat16), (False, True)
        ):
            with self.subTest(width=width, dtype=dtype, bias=use_bias):
                x = self._randn(10, channels, dtype=dtype)
                weight = self._randn(channels, width, dtype=dtype)
                bias = self._randn(channels, dtype=dtype) if use_bias else None
                initial = self._randn(6, width - 1, 1, channels)
                expected, expected_state = _reference(
                    x, weight, bias, initial, slots, lengths, has_prefix
                )
                state = initial.clone().to(self.device)
                actual = self._prefill(
                    x.to(self.device),
                    weight.to(self.device),
                    None if bias is None else bias.to(self.device),
                    state,
                    slots,
                    lengths,
                    has_prefix,
                )
                self._assert_result(actual, state, expected, expected_state)

    def test_decode_reorders_requests_and_keeps_null_slot_unchanged(self):
        channels = self.channels
        weight = self._randn(channels, 3)
        expected_state = self._randn(5, 2, 1, channels)
        state = expected_state.clone().to(self.device)
        for slots in ([3, 0, 1, 0], [1, 3, 0, 0]):
            x = self._randn(4, channels)
            expected, expected_state = _reference(
                x, weight, None, expected_state, slots, [1] * 4, [True] * 4
            )
            metadata = ShortConvMetadata(
                SimpleNamespace(conv=[state]),
                torch.tensor(slots, device=self.device),
                torch.arange(5, device=self.device),
                None,
            )
            actual = short_conv(
                x.to(self.device),
                weight.to(self.device),
                None,
                metadata,
                ForwardMode.DECODE,
            )
            self._assert_result(actual, state, expected, expected_state)

    def test_chunked_prefill_then_decode_matches_full_sequence(self):
        channels = self.channels
        x = self._randn(8, channels, dtype=torch.bfloat16)
        weight = self._randn(channels, 3, dtype=torch.bfloat16)
        initial = self._randn(3, 2, 1, channels)
        expected, expected_state = _reference(
            x, weight, None, initial, [2], [8], [False]
        )
        state = initial.clone().to(self.device)
        pieces = []
        for start, end in ((0, 1), (1, 5), (5, 7)):
            pieces.append(
                self._prefill(
                    x[start:end].to(self.device),
                    weight.to(self.device),
                    None,
                    state,
                    [2],
                    [end - start],
                    [start > 0],
                )
            )
        metadata = ShortConvMetadata(
            SimpleNamespace(conv=[state]),
            torch.tensor([2], device=self.device),
            torch.tensor([0, 1], device=self.device),
            None,
        )
        pieces.append(
            short_conv(
                x[-1:].to(self.device),
                weight.to(self.device),
                None,
                metadata,
                ForwardMode.DECODE,
            )
        )
        self._assert_result(torch.cat(pieces), state, expected, expected_state)

    def test_all_padding_preserves_dirty_cache(self):
        channels = self.channels
        initial = self._randn(3, 2, 1, channels)
        state = initial.clone().to(self.device)
        actual = self._prefill(
            self._randn(4, channels).to(self.device),
            self._randn(channels, 3).to(self.device),
            self._randn(channels).to(self.device),
            state,
            [0, 0, 0],
            [0, 0, 0],
            [False, False, False],
        )
        self._assert_result(actual, state, torch.zeros(4, channels), initial)

    @parametrize(channels=(768, 1536, 2048))
    def test_compiled_prefill_replays_lengths_slots_and_prefix_flags(self, channels):
        """Tile halos and donated state stay correct across one graph bucket."""
        replays = (
            _RAGGED_PREFILL,
            (
                [1, 0, 65, 129, 3],
                [3, 2, 1, 4, 0],
                [False, True, True, False, False],
            ),
            (
                [63, 2, 1, 129, 0],
                [4, 3, 2, 1, 0],
                [True, True, False, True, False],
            ),
            ([0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [False] * 5),
        )
        self._check_compiled_prefill(channels, 256, replays)

    @parametrize(batch=_PACKED_BATCHES)
    def test_compiled_packed_prefill_history_budget(self, batch):
        self._check_compiled_prefill(2048, 257, _packed_prefill_replays(batch))

    # At 1280 tokens the fifth 256-row tile first reuses output buffer 0,
    # leaving buffers 1, 2, 3, 0 to drain across the ring boundary.
    @parametrize(tokens=(1024, 1025, 1280))
    def test_compiled_single_prefill_pipeline_and_tail(self, tokens):
        self._check_compiled_prefill(2048, tokens, _single_prefill_replays(tokens))

    def _check_compiled_prefill(self, channels, tokens, replays):
        from sglang_tpu.kernels.mamba.short_conv import build_short_conv_op

        op = torch.compile(
            build_short_conv_op(), backend="tpu", fullgraph=True, dynamic=False
        )
        # 768 channels also exercises bias partitions: a 384-element 1D block
        # cannot lower even though it is a multiple of the 128-channel lane.
        weight = self._randn(channels, 3, dtype=torch.bfloat16)
        bias = self._randn(channels, dtype=torch.bfloat16)
        expected_state = self._randn(7, 2, 1, channels)
        state = expected_state.clone().to(self.device)
        weight_t, bias_t = weight.to(self.device), bias.to(self.device)
        for lengths, slots, prefix in replays:
            x = self._randn(tokens, channels, dtype=torch.bfloat16)
            expected, expected_state = _reference(
                x, weight, bias, expected_state, slots, lengths, prefix
            )
            actual = op(
                x.to(self.device),
                weight_t,
                bias_t,
                state,
                torch.tensor(slots, device=self.device),
                torch.tensor([0, *itertools.accumulate(lengths)], device=self.device),
                torch.tensor(prefix, device=self.device),
                False,
            )
            self._assert_result(actual, state, expected, expected_state)

    @parametrize(batch=_WIDE_DECODE_BATCHES)
    def test_compiled_full_width_decode(self, batch):
        self._check_compiled_decode(3, torch.bfloat16, _wide_decode_replays(batch))

    def test_compiled_decode_partial_vector_tile_keeps_state_across_replays(self):
        self._check_compiled_decode(
            4,
            torch.float32,
            ([3, 0, 1, 4, 5, 6, 7, 8, 2, 0], [2, 8, 0, 7, 6, 5, 4, 1, 0, 3]),
        )

    def _check_compiled_decode(self, width, dtype, replays):
        from sglang_tpu.kernels.mamba.short_conv import build_short_conv_op

        op = build_short_conv_op()

        # Give decode its own Dynamo frame. Together with prefill the static
        # shapes exceed the default recompile limit for a shared callable.
        @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
        def decode(x, weight, state, slots):
            return op(x, weight, None, state, slots, None, None, True)

        channels = 2048
        batch = len(replays[0])
        weight = self._randn(channels, width, dtype=dtype)
        expected_state = self._randn(batch + 2, width - 1, 1, channels)
        state = expected_state.clone().to(self.device)
        weight_t = weight.to(self.device)
        for slots in replays:
            x = self._randn(batch, channels, dtype=dtype)
            expected, expected_state = _reference(
                x, weight, None, expected_state, slots, [1] * batch, [True] * batch
            )
            actual = decode(
                x.to(self.device),
                weight_t,
                state,
                torch.tensor(slots, device=self.device),
            )
            self._assert_result(actual, state, expected, expected_state)


@unittest.skipUnless(importlib.util.find_spec("jax"), "requires JAX interpreter")
class TestShortConvPallasInterpreter(CustomTestCase):
    def setUp(self):
        self.generator = torch.Generator().manual_seed(37)

    def _randn(self, *shape, dtype=torch.float32):
        return torch.randn(*shape, generator=self.generator).to(dtype)

    def _check_step(
        self, x, weight, bias, state, expected_state, slots, lengths=None, prefix=None
    ):
        import jax.numpy as jnp
        from jax.experimental.pallas import tpu as pltpu

        from sglang_tpu.kernels.mamba.short_conv_pallas import short_conv_pallas

        decode = lengths is None
        starts = None if decode else jnp.asarray([0, *itertools.accumulate(lengths)])
        expected, expected_state = _reference(
            x,
            weight,
            bias,
            expected_state,
            slots,
            [1] * len(slots) if decode else lengths,
            [True] * len(slots) if decode else prefix,
        )
        jdtype = jnp.bfloat16 if x.dtype == torch.bfloat16 else jnp.float32

        def as_jax(tensor):
            return jnp.asarray(tensor.float().numpy(), dtype=jdtype)

        state, actual = short_conv_pallas(
            as_jax(x),
            as_jax(weight),
            None if bias is None else as_jax(bias),
            state,
            jnp.asarray(slots),
            starts,
            None if decode else jnp.asarray(prefix),
            decode=decode,
            interpret=pltpu.InterpretParams(detect_races=True),
        )
        self.assertEqual(actual.dtype, jdtype)
        tolerance = 1e-2 if x.dtype == torch.bfloat16 else 1e-5
        torch.testing.assert_close(
            torch.from_numpy(np.array(actual, dtype=np.float32)).to(x.dtype),
            expected,
            rtol=tolerance,
            atol=tolerance,
        )
        torch.testing.assert_close(
            torch.from_numpy(np.array(state)), expected_state, rtol=0, atol=0
        )
        return state, expected_state

    @parametrize(batch=_WIDE_DECODE_BATCHES)
    def test_full_width_decode(self, batch):
        import jax.numpy as jnp

        weight = self._randn(2048, 3, dtype=torch.bfloat16)
        expected_state = self._randn(batch + 2, 2, 1, 2048)
        state = jnp.asarray(expected_state.numpy())
        for slots in _wide_decode_replays(batch):
            x = self._randn(batch, 2048, dtype=torch.bfloat16)
            state, expected_state = self._check_step(
                x, weight, None, state, expected_state, slots
            )

    @parametrize(tokens=(1024, 1025))
    def test_single_prefill_tiles_and_tail(self, tokens):
        self._check_prefill_replays(tokens, _single_prefill_replays(tokens))

    @parametrize(batch=_PACKED_BATCHES)
    def test_packed_prefill_history_budget(self, batch):
        self._check_prefill_replays(257, _packed_prefill_replays(batch))

    # Same tile shape, different grid lengths: write history on each grid's last tile.
    @parametrize(case=((1024, 128), (1024, 257), (2048, 128)))
    def test_packed_prefill_narrow_or_single_tile(self, case):
        channels, tokens = case
        # Resume the last one-token prefix in a different request position.
        replays = (
            (
                [31, 0, 0, tokens - 33, 1, 0, 0, 1],
                [3, 2, 5, 1, 0, 0, 0, 6],
                [False] + [True] * 7,
            ),
            ([1, 31] + [0] * 6, [6, 1] + [0] * 6, [True] + [False] * 7),
        )
        self._check_prefill_replays(tokens, replays, channels)

    def _check_prefill_replays(self, tokens, replays, channels=2048):
        import jax.numpy as jnp

        weight = self._randn(channels, 3, dtype=torch.bfloat16)
        expected_state = self._randn(7, 2, 1, channels)
        state = jnp.asarray(expected_state.numpy())
        for lengths, slots, prefix in replays:
            x = self._randn(tokens, channels, dtype=torch.bfloat16)
            state, expected_state = self._check_step(
                x, weight, None, state, expected_state, slots, lengths, prefix
            )

    @parametrize(
        case=(
            (128, 4, torch.float32),
            (768, 3, torch.bfloat16),
            (1536, 3, torch.bfloat16),
            (2048, 3, torch.bfloat16),
        )
    )
    def test_ragged_dma_halos_and_state_alias_against_conv1d(self, case):
        """A short prefix, partial last tile and padding must not share history."""
        import jax.numpy as jnp

        channels, width, dtype = case
        lengths, slots, prefix = _RAGGED_PREFILL
        x = self._randn(256, channels, dtype=dtype)
        weight = self._randn(channels, width, dtype=dtype)
        bias = self._randn(channels, dtype=dtype)
        initial = self._randn(7, width - 1, 1, channels)
        state, expected_state = self._check_step(
            x,
            weight,
            bias,
            jnp.asarray(initial.numpy()),
            initial,
            slots,
            lengths,
            prefix,
        )
        # Decode a partial tile using the state just written by packed prefill.
        self._check_step(
            self._randn(10, channels, dtype=dtype),
            weight,
            None,
            state,
            expected_state,
            [4, 0, 3, 1, 2, 0, 5, 6, 0, 0],
        )


if __name__ == "__main__":
    unittest.main()
