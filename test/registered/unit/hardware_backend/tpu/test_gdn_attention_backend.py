"""Unit tests for the TPU GDN attention backend's metadata (CPU-runnable).

These cover the pure-Python/torch part of
``sglang_tpu.attention_gdn_pallas.TpuGDNAttnBackend`` that
needs no JAX / torch_tpu / TPU device: the ``distribution`` dispatch vector the
fused kernel keys on.

``distribution = [decode_end, prefill_end, mixed_end]`` decides how the kernel
splits a ragged batch into decode / prefill regions. A wrong vector silently
routes tokens through the wrong phase (plausible-but-wrong output, not a crash),
so it is worth pinning directly: ``[bs, bs, bs]`` for a pure-decode batch,
``[0, bs, bs]`` for extend/prefill (matching the RPA v3 backend's convention),
int32, and cached per ``(is_decode, bs, device)``.

Kernel/numerics (including mixed prefill+decode batches) are gated on TPU by
``test/registered/tpu/unit/test_gdn_attention_v3.py`` (kernel vs. eager reference)
and ``test_gdn_attention_op.py`` (bridge op + state write-back). This file only
pins the CPU-side metadata contract.

The backend's ``__init__`` builds the JAX op eagerly and needs a ``ModelRunner``;
we instantiate a thin subclass that skips both — ``_get_distribution`` only
touches ``self._distribution_cache``.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

import importlib.util
import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.attention_gdn_pallas import TpuGDNAttnBackend
from sglang_tpu.attention_inkling_sconv_pallas import TpuInklingSconvBackend


class _BackendNoInit(TpuGDNAttnBackend):
    """TpuGDNAttnBackend without the JAX-op build / ModelRunner dependency.

    ``_get_distribution`` reads only ``self._distribution_cache``, so a bare
    instance with that dict is enough to exercise the metadata logic on CPU.
    """

    def __init__(self):  # noqa: D107  (deliberately skips super().__init__)
        self._distribution_cache = {}
        self._query_start_loc_cache = {}
        self._slot_memo = None
        self._spec_window = 1
        self._read_offsets_pool = None
        self._read_offsets = None
        self._req_pool_indices = None
        self._num_spec_tokens = 0
        # Identity slot-id translation, as on a static (non-virtual) pool.
        self._state_ids = IdSpace(key=("mamba", None))


class TestGDNDistribution(CustomTestCase):
    def setUp(self):
        self.backend = _BackendNoInit()
        self.device = torch.device("cpu")

    def test_decode_distribution(self):
        # Pure-decode batch: every sequence is one step -> [bs, bs, bs].
        for bs in (1, 4, 37):
            dist = self.backend._get_distribution(True, bs, self.device)
            self.assertEqual(dist.tolist(), [bs, bs, bs])
            self.assertEqual(dist.dtype, torch.int32)
            self.assertEqual(dist.device.type, "cpu")

    def test_extend_distribution(self):
        # Extend/prefill batch: no decode seqs -> [0, 0, bs]. The middle element
        # is inert (the GDN wrapper reads only distribution[0] and [-1]); it is
        # written as num_decode to match tpu-inference's tpu_runner.py.
        for bs in (1, 4, 37):
            dist = self.backend._get_distribution(False, bs, self.device)
            self.assertEqual(dist.tolist(), [0, 0, bs])
            self.assertEqual(dist.dtype, torch.int32)

    def test_distribution_last_element_is_the_real_seq_count(self):
        # What the kernel actually depends on: seqs[distribution[0]:distribution[-1]]
        # bounds the non-decode range, so the last element must be the request
        # count in both modes.
        for is_decode in (True, False):
            for bs in (1, 8):
                dist = self.backend._get_distribution(is_decode, bs, self.device)
                self.assertEqual(dist.tolist()[-1], bs)

    def test_decode_and_extend_differ(self):
        bs = 8
        decode = self.backend._get_distribution(True, bs, self.device)
        extend = self.backend._get_distribution(False, bs, self.device)
        self.assertNotEqual(decode.tolist(), extend.tolist())

    def test_cached_identity_per_key(self):
        # Same (is_decode, bs, device) returns the cached tensor (not rebuilt);
        # a different key builds a distinct one.
        a = self.backend._get_distribution(True, 4, self.device)
        b = self.backend._get_distribution(True, 4, self.device)
        self.assertIs(a, b)
        c = self.backend._get_distribution(True, 5, self.device)
        self.assertIsNot(a, c)
        d = self.backend._get_distribution(False, 4, self.device)
        self.assertIsNot(a, d)


class TestGDNSinglePassFlags(CustomTestCase):
    """init_forward_metadata derives the kernel's single-pass flags from the
    same forward mode as the distribution: decode runs batched_only over
    [bs, bs, bs], extend runs prefill_only over [0, 0, bs]. A mismatch would run
    one pass over an empty range: zero output, no state update, no error."""

    def _run(self, forward_mode, bs=3):
        n_kq, n_v, d, k = 1, 2, 4, 4
        dim = 2 * n_kq * d + n_v * d
        backend = _BackendNoInit()
        backend._op = Mock(return_value=torch.zeros(bs, n_v, d))
        cache = SimpleNamespace(
            conv=[torch.zeros(bs + 1, k - 1, 1, dim)],
            temporal=torch.zeros(bs + 1, n_v, d, d),
        )
        backend._extra_buffer_enabled = False
        backend.req_to_token_pool = SimpleNamespace(
            mamba_pool=SimpleNamespace(
                checkpoint_width=1,
                checkpoint_read_offsets=None,
                mamba2_layer_cache=lambda _: cache,
            ),
            mamba_map=defaultdict(int),
            get_mamba_indices=lambda indices: indices,
            translate_mamba_indices=lambda indices: indices,
            # Read by the slot-id memo (TpuGDNAttnBackend._slot_indices).
            req_index_to_mamba_index_mapping=torch.zeros(1, dtype=torch.int32),
            mamba_v2p_table=None,
        )
        batch = SimpleNamespace(
            seq_lens=torch.full((bs,), 5),
            forward_mode=forward_mode,
            req_pool_indices=torch.arange(1, bs + 1),
            extend_seq_lens=torch.ones(bs, dtype=torch.int64),
            mamba_track_mask=None,
        )
        backend.init_forward_metadata(batch)
        layer = SimpleNamespace(
            layer_id=0,
            conv_weights=torch.zeros(dim, k),
            bias=None,
            A_log=torch.zeros(n_v),
            dt_bias=torch.zeros(n_v),
            num_k_heads=n_kq,
            num_v_heads=n_v,
            head_k_dim=d,
            head_v_dim=d,
        )
        backend._run(
            layer,
            mixed_qkv=torch.zeros(bs, dim),
            a=torch.zeros(bs, n_v),
            b=torch.zeros(bs, n_v),
        )
        kwargs = backend._op.call_args.kwargs
        distribution = backend._op.call_args.args[11].tolist()
        return distribution, kwargs["batched_only"], kwargs["prefill_only"]

    def test_flags_follow_the_distribution(self):
        bs = 3
        for mode, decode in (
            (ForwardMode.DECODE, True),
            (ForwardMode.IDLE, True),
            (ForwardMode.EXTEND, False),
            (ForwardMode.MIXED, False),
        ):
            with self.subTest(mode=mode.name):
                distribution, batched_only, prefill_only = self._run(mode, bs)
                self.assertEqual(distribution, [bs, bs, bs] if decode else [0, 0, bs])
                self.assertEqual(batched_only, decode)
                self.assertEqual(prefill_only, not decode)


class TestGDNVerifyMetadata(CustomTestCase):
    """A verify writes its checkpoints into the request's window (rows from 10,
    width 3 here) and reads the committed state: the slot row for AT_SLOT (-1),
    else a window row. Extend reads and writes the slot row."""

    def _backend(self, offsets):
        backend = _BackendNoInit()
        backend._spec_window = 3
        backend._read_offsets_pool = offsets
        backend._extra_buffer_enabled = False
        backend.req_to_token_pool = SimpleNamespace(
            mamba_pool=SimpleNamespace(
                select_checkpoints=Mock(),
                snapshot_checkpoints=Mock(),
                window_bases=lambda req: 10 + req.clamp(min=0) * 3,
            ),
            get_mamba_indices=lambda indices: indices,
            translate_mamba_indices=lambda indices: indices,
            # Read by the slot-id memo (TpuGDNAttnBackend._slot_indices).
            req_index_to_mamba_index_mapping=torch.zeros(1, dtype=torch.int32),
            mamba_v2p_table=None,
        )
        return backend

    def _batch(self, mode):
        return SimpleNamespace(
            req_pool_indices=torch.tensor([2, 1, -1]),
            mamba_track_mask=None,
            _tpu_real_b=2,
            seq_lens=torch.tensor([17, 29, 0]),
            extend_seq_lens=torch.tensor([3, 3, 3]),
            forward_mode=mode,
            spec_info=SimpleNamespace(num_tokens_per_req=3),
        )

    def test_verify_passes_slots_and_the_offset_table(self):
        offsets = torch.tensor([0, 2, 1], dtype=torch.int32)
        backend = self._backend(offsets)
        backend.init_forward_metadata(self._batch(ForwardMode.TARGET_VERIFY))
        self.assertEqual(backend._distribution.tolist(), [2, 2, 2])
        self.assertEqual(backend._query_start_loc.tolist(), [0, 3, 6, 9])
        self.assertEqual(backend._kernel_seq_lens().tolist(), [20, 32, 3])
        self.assertEqual(backend._state_indices.tolist(), [2, 1, -1])
        self.assertIs(backend._read_offsets, offsets)
        self.assertEqual(backend._req_pool_indices.tolist(), [2, 1, -1])
        self.assertEqual(backend._num_spec_tokens, 2)
        self.assertEqual(offsets.tolist(), [0, 2, 1])

    def test_verify_rows_resolve_slot_and_window_states(self):
        # Slot 2 is committed at its own row, slot 1 at window row 2, and the
        # DP pad (-1) reads the null slot row 0.
        offsets = torch.tensor([-1, 2, -1], dtype=torch.int32)
        backend = self._backend(offsets)
        backend.init_forward_metadata(self._batch(ForwardMode.TARGET_VERIFY))
        bases, read_offsets = backend._state_rows()
        self.assertEqual(bases.tolist(), [16, 13, 10])
        self.assertEqual((bases + read_offsets).tolist(), [2, 15, 0])

    def test_verify_metadata_carries_the_host_track_slots(self):
        # The commit after acceptance reads checkpoint slots from the verify's
        # metadata. They stay the scheduler's live-length host ids: a TPU op on
        # the bucket-padded upload would compile one eager program per bucket.
        backend = self._backend(torch.zeros(3, dtype=torch.int32))
        batch = self._batch(ForwardMode.TARGET_VERIFY)
        host_track = torch.tensor([3, 4])
        batch.mamba_track_indices = torch.tensor([3, 4, 0])
        batch._tpu_mamba_tracking_cpu = {"mamba_track_indices": host_track}
        backend.init_forward_metadata(batch)
        self.assertIs(backend.forward_metadata.mamba_track_indices, host_track)
        # The kernel itself takes no snapshot during verify.
        self.assertIsNone(backend._track_indices)

    def test_verify_metadata_without_tracking_has_no_track_slots(self):
        backend = self._backend(torch.zeros(3, dtype=torch.int32))
        batch = self._batch(ForwardMode.TARGET_VERIFY)
        batch.mamba_track_indices = None
        backend.init_forward_metadata(batch)
        self.assertIsNone(backend.forward_metadata.mamba_track_indices)

    def test_extend_resets_the_batch_offsets(self):
        offsets = torch.tensor([0, 2, 1], dtype=torch.int32)
        backend = self._backend(offsets)
        backend.init_forward_metadata(self._batch(ForwardMode.EXTEND))
        self.assertIsNone(backend._read_offsets)
        self.assertEqual(backend._num_spec_tokens, 0)
        self.assertEqual(offsets.tolist(), [-1, -1, -1])
        self.assertIs(backend._state_rows()[0], backend._state_indices)

    def test_commit_selects_checkpoints_for_the_verified_slots(self):
        backend = self._backend(torch.zeros(3, dtype=torch.int32))
        steps = torch.tensor([1, -1])
        # A DP pad slot (-1) goes through; the pool maps it to the inert null slot.
        backend.commit_verified_states(
            None, torch.tensor([2, -1]), steps, None, None, None
        )
        slots, got_steps = (
            backend.req_to_token_pool.mamba_pool.select_checkpoints.call_args.args
        )
        self.assertEqual(slots.tolist(), [2, -1])
        self.assertIs(got_steps, steps)

    def test_commit_snapshots_the_tracked_checkpoints(self):
        backend = self._backend(torch.zeros(3, dtype=torch.int32))
        backend._req_pool_indices = torch.tensor([2, 1])
        steps_to_track = torch.tensor([0, -1])
        # One live request: its track slot is padded to the bucket on the host.
        backend.commit_verified_states(
            None,
            torch.tensor([2, 1]),
            torch.tensor([1, -1]),
            torch.tensor([3]),
            steps_to_track,
            None,
        )
        track_slots, req_pool_indices, steps = (
            backend.req_to_token_pool.mamba_pool.snapshot_checkpoints.call_args.args
        )
        self.assertEqual(track_slots.tolist(), [3, -1])
        self.assertIs(req_pool_indices, backend._req_pool_indices)
        self.assertIs(steps, steps_to_track)


class TestGDNTracedForwardMetadata(CustomTestCase):
    """direct_compile installs graph inputs for the eager metadata. A forward that
    reads its state slots through forward_state_slots must see those inputs;
    an eager slot tensor enters the trace as an unprovided argument."""

    _backend = TestGDNVerifyMetadata._backend
    _batch = TestGDNVerifyMetadata._batch

    def test_state_slots_are_the_graph_inputs_while_tracing(self):
        backend = self._backend(torch.zeros(3, dtype=torch.int32))
        backend.init_forward_metadata(self._batch(ForwardMode.EXTEND))
        eager = backend.traced_metadata()
        traced = eager._replace(
            state_indices=torch.tensor([5, 6, 7], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        )
        with backend.bind_traced_metadata(traced):
            self.assertEqual(
                backend.forward_state_slots(2, None).working.tolist(), [5, 6]
            )
            self.assertIs(
                backend.forward_metadata.query_start_loc, traced.query_start_loc
            )
        self.assertIs(backend.forward_metadata.mamba_cache_indices, eager.state_indices)

    def test_verify_keeps_the_host_track_slots(self):
        backend = self._backend(torch.zeros(3, dtype=torch.int32))
        batch = self._batch(ForwardMode.TARGET_VERIFY)
        host_track = torch.tensor([3, 4])
        batch.mamba_track_indices = torch.tensor([3, 4, 0])
        batch._tpu_mamba_tracking_cpu = {"mamba_track_indices": host_track}
        backend.init_forward_metadata(batch)
        traced = backend.traced_metadata()._replace(
            state_indices=torch.tensor([5, 6, 7], dtype=torch.int32)
        )
        with backend.bind_traced_metadata(traced):
            self.assertIs(backend.forward_metadata.mamba_track_indices, host_track)


class TestGDNTrackEndForDecodeRowsRunAsExtend(CustomTestCase):
    """Under attention DP every rank pads to MAX_LEN, so when a peer rank
    prefills, this rank's decode batch runs as 1-token extends
    (ForwardBatch.prepare_mlp_sync_batch). Those rows keep the decode track
    plan (mask + track slots, no mamba_track_seqlens), and the decode result
    path records the snapshot as taken, so it must land after the row's token,
    exactly as a decode forward would place it."""

    def _backend(self):
        backend = _BackendNoInit()
        backend._extra_buffer_enabled = True
        backend.req_to_token_pool = SimpleNamespace(
            get_mamba_indices=lambda indices: indices,
            translate_mamba_indices=lambda indices: indices,
            req_index_to_mamba_index_mapping=torch.arange(8, dtype=torch.int32),
            mamba_v2p_table=None,
        )
        return backend

    def _batch(self, mode, original_mode):
        # Three real rows padded to a bucket of four; rows 0 and 2 reach the
        # track grid (seq_len 256 and 512) with this token.
        seq_lens = torch.tensor([256, 300, 512, 1])
        batch = SimpleNamespace(
            _tpu_real_b=3,
            forward_mode=mode,
            _original_forward_mode=original_mode,
            seq_lens=seq_lens,
            req_pool_indices=torch.tensor([1, 2, 3, 0]),
            extend_seq_lens=torch.tensor([1, 1, 1, 0], dtype=torch.int32),
            extend_prefix_lens=(seq_lens - 1).to(torch.int32),
            mamba_track_indices=torch.tensor([5, 6, 7, 0]),
            mamba_track_mask=torch.tensor([True, False, True, False]),
            mamba_track_seqlens=None,
        )
        batch.mamba_track_aligned_lens = lambda: ForwardBatch.mamba_track_aligned_lens(
            batch
        )
        return batch

    def test_decode_rows_run_as_extend_snapshot_after_their_token(self):
        backend = self._backend()
        backend.init_forward_metadata(
            self._batch(ForwardMode.EXTEND, ForwardMode.DECODE)
        )
        self.assertEqual(backend._query_start_loc.tolist(), [0, 1, 2, 3, 3])
        self.assertEqual(backend._track_end.tolist(), [1, -1, 3, -1])
        self.assertEqual(backend._track_indices.tolist(), [5, 6, 7, 0])

    def test_matches_the_native_decode_forward(self):
        backend = self._backend()
        backend.init_forward_metadata(self._batch(ForwardMode.DECODE, None))
        decode_end = backend._track_end.tolist()
        backend.init_forward_metadata(
            self._batch(ForwardMode.EXTEND, ForwardMode.DECODE)
        )
        self.assertEqual(backend._track_end.tolist(), decode_end)


class _RowReadRecorder:
    """Mapping stand-in that records each row read by a Python int."""

    def __init__(self, rows: int):
        self.shape = (rows,)
        self.device = torch.device("cpu")
        self.int_rows: list[int] = []

    def __getitem__(self, index):
        if isinstance(index, int):
            self.int_rows.append(index)
        return torch.zeros(1, dtype=torch.int32)

    def __setitem__(self, index, value):
        pass


class TestGDNSlotBookkeepingWarmup(CustomTestCase):
    """The P/D state payload reads mapping[req_pool_idx] with a Python int, which
    compiles one program per row; warmup must cover every row a request can hold."""

    def _warm_rows(self, disaggregation_mode: str) -> list[int]:
        backend = _BackendNoInit()
        mapping = _RowReadRecorder(rows=5)
        backend.req_to_token_pool = SimpleNamespace(
            size=4,
            req_index_to_mamba_index_mapping=mapping,
            mamba_pool=SimpleNamespace(clear_slots=Mock()),
        )
        with patch(
            "sglang_tpu.attention_gdn_pallas.get_disagg",
            return_value=SimpleNamespace(disaggregation_mode=disaggregation_mode),
        ):
            backend._warmup_slot_bookkeeping()
        return mapping.int_rows

    def test_pd_servers_warm_every_mapping_row(self):
        for mode in ("prefill", "decode"):
            with self.subTest(mode=mode):
                self.assertEqual(sorted(self._warm_rows(mode)), list(range(5)))

    def test_aggregated_server_skips_row_reads(self):
        self.assertEqual(self._warm_rows("null"), [])


@unittest.skipUnless(importlib.util.find_spec("jax"), "requires JAX")
class TestGDNRequestTilePadding(CustomTestCase):
    def test_partial_verify_tiles_have_inert_metadata_rows(self):
        import jax.numpy as jnp

        from sglang_tpu.attention.pallas.gdn.metadata import (
            compute_batched_seq_metadata,
        )

        for requests in (1, 3, 5):
            with self.subTest(requests=requests):
                md = compute_batched_seq_metadata(
                    cfg=SimpleNamespace(seq_tile_size=4, tile_size=4),
                    seq_lens=jnp.full((requests,), 19, dtype=jnp.int32),
                    query_start_loc=jnp.arange(requests + 1, dtype=jnp.int32) * 3,
                    state_indices=1 + jnp.arange(requests, dtype=jnp.int32) * 3,
                    read_offsets=jnp.zeros(requests, dtype=jnp.int32),
                    end_seq=jnp.asarray(requests, dtype=jnp.int32),
                )
                padded = ((requests + 3) // 4) * 4
                self.assertEqual(
                    md.p_id_to_r_size.data.tolist(),
                    [3] * requests + [0] * (padded - requests),
                )
                self.assertEqual(
                    md.p_id_is_first_tile.data.tolist(),
                    [True] * requests + [False] * (padded - requests),
                )
                self.assertEqual(
                    md.p_id_is_last_tile.data.tolist(),
                    [True] * requests + [False] * (padded - requests),
                )
                self.assertEqual(
                    md.p_id_to_s_idx.data.tolist(),
                    list(range(requests)) + [0] * (padded - requests),
                )


class TestGDNExtendTrimming(CustomTestCase):
    def test_tpu_linear_backends_keep_the_padded_extend(self):
        """TPU GDN and KDA run every extend at its compile bucket: trimming the
        DP padding inside the compiled graph would specialize on the real token
        count. RadixLinearAttention reads the flag off the hybrid wrapper."""
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            HybridLinearAttnBackend,
        )
        from sglang_tpu.attention_kda_pallas import TpuKDAAttnBackend

        for backend_cls in (TpuGDNAttnBackend, TpuKDAAttnBackend):
            with self.subTest(backend=backend_cls.__name__):
                self.assertIs(backend_cls.linear_extend_trims_padding, False)
                hybrid = object.__new__(HybridLinearAttnBackend)
                hybrid.linear_attn_backend = object.__new__(backend_cls)
                self.assertIs(hybrid.linear_extend_trims_padding, False)


class _SconvBackendNoInit(TpuInklingSconvBackend):
    """TpuInklingSconvBackend without the JAX-op build / ModelRunner dependency."""

    __init__ = _BackendNoInit.__init__


class TestInklingSconvSeqLens(CustomTestCase):
    """The Inkling sconv op takes the GDN kernel's lengths: int32, including this
    forward's tokens (the verify window too). Raw forward_batch.seq_lens are int64
    and miss the verify window; the op then fails to compile at target-verify
    precompile and an Inkling-2-Small server cannot start."""

    def _passed_seq_lens(self, forward_mode, num_tokens):
        dim, k, width = 8, 4, 3
        backend = _SconvBackendNoInit()
        backend._spec_window = width
        backend._read_offsets_pool = torch.zeros(5, dtype=torch.int32)
        backend._extra_buffer_enabled = False
        backend._sconv_op = Mock(side_effect=lambda x, *args, **kwargs: x)
        backend.req_to_token_pool = SimpleNamespace(
            mamba_pool=SimpleNamespace(
                mamba_cache=SimpleNamespace(conv=[[torch.zeros(5, k - 1, 1, dim)]]),
                window_bases=lambda req: 10 + req.clamp(min=0) * width,
            ),
            mamba_map=defaultdict(int),
            get_mamba_indices=lambda indices: indices,
            translate_mamba_indices=lambda indices: indices,
            req_index_to_mamba_index_mapping=torch.zeros(1, dtype=torch.int32),
            mamba_v2p_table=None,
        )
        batch = SimpleNamespace(
            seq_lens=torch.tensor([17, 29, 5]),
            forward_mode=forward_mode,
            req_pool_indices=torch.tensor([2, 1, 3]),
            extend_seq_lens=torch.tensor([3, 4, 2]),
            mamba_track_mask=None,
            spec_info=SimpleNamespace(num_tokens_per_req=width),
        )
        backend.init_forward_metadata(batch)
        backend.run_sconv(
            torch.zeros(num_tokens, dim),
            layer_id=0,
            stream=0,
            weight=torch.zeros(dim, k),
        )
        # seq_lens is the op's seventh positional argument.
        return backend, batch.seq_lens, backend._sconv_op.call_args.args[6]

    def test_sconv_op_gets_the_kernel_seq_lens(self):
        for mode, num_tokens, bump in (
            (ForwardMode.DECODE, 3, 0),
            (ForwardMode.EXTEND, 9, 0),
            (ForwardMode.TARGET_VERIFY, 9, 3),
        ):
            with self.subTest(mode=mode.name):
                backend, raw, passed = self._passed_seq_lens(mode, num_tokens)
                self.assertIsNot(passed, raw)
                self.assertEqual(passed.dtype, torch.int32)
                self.assertEqual(passed.tolist(), [17 + bump, 29 + bump, 5 + bump])
                self.assertTrue(torch.equal(passed, backend._kernel_seq_lens()))


class TestInklingSconvVerifySnapshot(CustomTestCase):
    """Speculative decoding with the prefix cache: a verify that crosses a track
    boundary snapshots the window checkpoint at the boundary, not the window end,
    of every conv stream and layer into the request's track slot. A hit restores
    the snapshot into a new slot, whose next read is its own row."""

    def test_boundary_checkpoint_is_snapshotted_and_restored(self):
        from sglang.srt.configs.inkling import (
            InklingConvCacheParams,
            InklingConvStateShape,
        )
        from sglang_tpu.mamba_pool import TpuMambaPool, verify_track_steps

        width, grid, dim = 8, 64, 16
        shape = InklingConvStateShape(conv=[(3, dim), (3, 2 * dim)], temporal=(0, 0, 0))
        pool = TpuMambaPool(
            size=6,
            spec_state_size=3,
            cache_params=InklingConvCacheParams(shape=shape, layers=[0, 1]),
            mamba_layer_ids=[0, 1],
            device="cpu",
            speculative_num_draft_tokens=width,
            speculative_eagle_topk=1,
        )
        states = pool.get_state()
        self.assertEqual(len(states), 4)
        # Request rows 1 and 3; each window row holds a distinct value per tensor.
        windows = pool.checkpoint_rows(torch.tensor([1, 3]))
        for i, state in enumerate(states):
            for row in windows.flatten().tolist():
                state[row].fill_(100 * i + row)
        backend = _SconvBackendNoInit()
        backend._read_offsets_pool = pool.checkpoint_read_offsets
        backend._req_pool_indices = torch.tensor([1, 3, -1])
        backend.req_to_token_pool = SimpleNamespace(mamba_pool=pool)
        # Row 1 (slot 2) verifies from 60 and accepts 6: 64 is window step 3.
        # Row 3 (slot 5) verifies from 120 and accepts 2, short of 128.
        last_steps = torch.tensor([5, 1, -1])
        steps = verify_track_steps(torch.tensor([60, 120, 0]), last_steps, grid)
        self.assertEqual(steps.tolist(), [3, -1, -1])
        backend.commit_verified_states(
            None,
            torch.tensor([2, 5, -1]),
            last_steps,
            torch.tensor([4, 6]),
            steps,
            None,
        )
        boundary = windows[0, 3].item()
        for i, state in enumerate(states):
            self.assertTrue(torch.all(state[4] == 100 * i + boundary))
            self.assertTrue(torch.all(state[6] == 0))
        self.assertEqual(pool.checkpoint_read_offsets[[2, 5]].tolist(), [5, 1])
        # A hit: a new request in slot 3 (row 2) starts from the snapshot.
        pool.clear_slots(torch.tensor([3]))
        pool.copy_from(torch.tensor([4]), torch.tensor([3]))
        for i, state in enumerate(states):
            self.assertTrue(torch.all(state[3] == 100 * i + boundary))
        self.assertEqual(
            pool.committed_state_rows(torch.tensor([3]), torch.tensor([2])).tolist(),
            [3],
        )


if __name__ == "__main__":
    unittest.main()
