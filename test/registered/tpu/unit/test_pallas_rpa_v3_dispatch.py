"""Regression tests for the TPU Pallas-backend selection (RPA v3 vs flash).

Two TPU attention backends share the ``pallas_tpu_*`` namespace:

* ``pallas_tpu_rpa_v3`` (default) — wraps the vendored
  :mod:`sglang_tpu.attention.pallas.ragged_paged_attention_v3` kernel
  and needs the fused 5D KV layout from
  :class:`sglang_tpu.kv_pool.TpuFusedMHATokenToKVPool`.
* ``pallas_tpu_flash`` — wraps ``flash_attention`` for prefill/extend and
  ``jax.experimental.pallas.ops.tpu.paged_attention`` for decode. Reads
  separate K/V from the standard :class:`MHATokenToKVPool`.

The behaviour being guarded here:

  * Both names are registered with the right factory class.
  * The TPU platform selects :class:`TpuFusedMHATokenToKVPool` for the RPA
    backends and the standard pool for flash and torch-native attention.

These tests run on CPU (no torch_tpu needed) — they only exercise
the patch-and-dispatch glue.
"""

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=5, suite="stage-a-test-tpu-unit", chips=1)

import types
import unittest
from unittest.mock import Mock, patch

from sglang.test.test_utils import CustomTestCase


class TestPallasBackendRegistration(CustomTestCase):
    """Both Pallas backends must be registered and resolve to distinct
    factory classes that match the documented design. The TPU platform
    registers them from init_backend()."""

    def test_both_backends_registered(self):
        from sglang.srt.layers.attention.attention_registry import (
            ATTENTION_BACKENDS,
            DRAFT_ATTENTION_BACKENDS,
        )
        from sglang.srt.layers.attention.vision import QKV_BACKEND_IMPL
        from sglang_tpu.attention_pallas import TpuPallasAttnBackend
        from sglang_tpu.attention_pallas_rpa_v3 import TpuPallasRpaV3AttnBackend
        from sglang_tpu.tpu_platform import _register_attention_backends

        # Restore every registry the call fills, so later tests in this process
        # still see what init_backend() has (not) registered.
        with (
            patch.dict(ATTENTION_BACKENDS),
            patch.dict(DRAFT_ATTENTION_BACKENDS),
            patch.dict(QKV_BACKEND_IMPL),
        ):
            _register_attention_backends()
            # Distinct factories, each building its own class: registering
            # both names to one factory would make the flag meaningless.
            for name, backend_cls in (
                ("pallas_tpu_flash", TpuPallasAttnBackend),
                ("pallas_tpu_rpa_v3", TpuPallasRpaV3AttnBackend),
            ):
                with (
                    self.subTest(backend=name),
                    patch.object(backend_cls, "__init__", return_value=None),
                ):
                    self.assertIs(type(ATTENTION_BACKENDS[name]("runner")), backend_cls)


class TestMHAKVPoolSelection(CustomTestCase):
    def _pool_cls_for(self, attention_backend):
        from sglang.srt.runtime_context import get_context
        from sglang_tpu.tpu_platform import TpuSRTPlatform

        # get_kv_pool_cls reads the exec bag; publish the backend.
        with get_context().override_server_args(attention_backend=attention_backend):
            return TpuSRTPlatform().get_kv_pool_cls(kind="mha")

    def test_fused_pool_for_rpa_backends(self):
        from sglang_tpu.kv_pool import (
            TpuFusedMHATokenToKVPool,
        )

        for backend in ("pallas_tpu_rpa_v3", "pallas_tpu_rpa_batched"):
            with self.subTest(backend=backend):
                self.assertIs(self._pool_cls_for(backend), TpuFusedMHATokenToKVPool)

    def test_flat_pool_for_non_rpa_backends(self):
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

        for backend in ("pallas_tpu_flash", "torch_native"):
            with self.subTest(backend=backend):
                self.assertIs(self._pool_cls_for(backend), MHATokenToKVPool)


class TestBatchedRpaSpecBackend(CustomTestCase):
    def _factory(self):
        from sglang.srt.speculative.draft_utils import DraftBackendFactory

        self.backend_context = patch(
            "sglang.srt.speculative.draft_utils.attention_backends",
            return_value=("pallas_tpu_rpa_batched", "pallas_tpu_rpa_batched"),
        )
        self.backend_context.start()
        self.addCleanup(self.backend_context.stop)
        spec_context = patch(
            "sglang.srt.speculative.draft_utils.get_spec",
            return_value=types.SimpleNamespace(speculative_attention_mode="prefill"),
        )
        spec_context.start()
        self.addCleanup(spec_context.stop)
        return DraftBackendFactory(
            types.SimpleNamespace(
                draft_attention_backend=None,
                model_config=types.SimpleNamespace(
                    hf_config=object(), hf_text_config=object()
                ),
            ),
            topk=1,
            speculative_num_steps=3,
        )

    def test_decode_backend_registered(self):
        from sglang.srt.layers.attention.attention_registry import (
            DRAFT_ATTENTION_BACKENDS,
        )

        factory = self._factory()
        expected = types.SimpleNamespace(attn_backends=[])
        create = Mock(return_value=expected)
        with patch.dict(DRAFT_ATTENTION_BACKENDS, {"pallas_tpu_rpa_batched": create}):
            self.assertIs(factory.create_decode_backend(), expected)
        create.assert_called_once_with(
            runner=factory.draft_model_runner, topk=1, speculative_num_steps=3
        )

    def test_draft_extend_backend_registered(self):
        from sglang.srt.layers.attention.attention_registry import (
            ATTENTION_BACKENDS,
            DRAFT_ATTENTION_BACKENDS,
        )

        factory = self._factory()
        expected = types.SimpleNamespace(attn_backends=[])
        create = Mock(return_value=expected)
        with (
            patch.dict(DRAFT_ATTENTION_BACKENDS, {"pallas_tpu_rpa_batched": Mock()}),
            patch.dict(ATTENTION_BACKENDS, {"pallas_tpu_rpa_batched": create}),
        ):
            self.assertIs(factory.create_draft_extend_backend(), expected)
        create.assert_called_once_with(factory.draft_model_runner)


class TestRpaV3KernelWiring(CustomTestCase):
    def test_pad_lane_rowsum_env_forwarding_and_default(self):
        from sglang_tpu.attention_pallas_rpa_v3 import _invoke_v3_kernel
        from sglang_tpu.envs import envs as tpu_envs

        kwargs = dict(
            queries=object(),
            keys=object(),
            values=object(),
            kv_cache_fused=object(),
            kv_lens=object(),
            page_indices=object(),
            cu_q_lens=object(),
            cu_kv_lens=object(),
            distribution=object(),
            attention_sink=None,
            sm_scale=0.125,
            sliding_window=None,
            soft_cap=None,
            k_scale=None,
            v_scale=None,
        )
        with patch.dict("os.environ", {}, clear=False):
            import os

            os.environ.pop("SGLANG_TPU_ENABLE_RPA_PAD_LANE_ROWSUM", None)
            self.assertFalse(tpu_envs.SGLANG_TPU_ENABLE_RPA_PAD_LANE_ROWSUM.get())
            stub = Mock()
            _invoke_v3_kernel(stub, **kwargs)
            self.assertFalse(stub.call_args.kwargs["pad_lane_rowsum"])

        with patch.dict(
            "os.environ", {"SGLANG_TPU_ENABLE_RPA_PAD_LANE_ROWSUM": "1"}, clear=False
        ):
            stub = Mock()
            _invoke_v3_kernel(stub, **kwargs)
            self.assertTrue(stub.call_args.kwargs["pad_lane_rowsum"])


if __name__ == "__main__":
    unittest.main()
