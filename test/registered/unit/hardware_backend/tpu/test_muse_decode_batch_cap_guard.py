# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Muse decode batch cap logging & warning guard in muse_spark.py."""

from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.muse_spark import MuseSparkForConditionalGeneration


def _make_stub_causal_lm(
    *,
    fused_decode_batches: tuple[int, ...] = (16, 32, 64, 128, 256),
    col_bridges: int = 3,
    chip_sharded_bridges: bool = True,
    chip_sharded_ready: bool = True,
    chip_sharded_batches: tuple[int, ...] = (64, 128, 256, 384),
    step_c_kn_ready: bool = True,
) -> MuseSparkForConditionalGeneration:
    mlp = SimpleNamespace(
        _fused_decode_op=object(),
        _fused_decode_batches=fused_decode_batches,
    )
    layer = SimpleNamespace(mlp=mlp)
    model = SimpleNamespace(
        layers=[layer],
        _decode_col_bridges=col_bridges,
        _w9_chip_sharded_bridges=chip_sharded_bridges,
        _w9_all_layers_chip_sharded_ready=chip_sharded_ready,
        _w9_chip_sharded_batches=chip_sharded_batches,
        _w75_step_c_kn_ready=step_c_kn_ready,
    )
    return SimpleNamespace(model=model, start_layer=0, end_layer=1)


class TestMuseDecodeBatchCapGuard(unittest.TestCase):
    def test_logs_info_and_warns_when_b384_uncapped(self):
        stub = _make_stub_causal_lm()
        sched = SimpleNamespace(max_running_requests=384)
        ex = SimpleNamespace(graph=SimpleNamespace(tpu_compile_bs=[384], torch_compile_max_bs=384))
        par = SimpleNamespace(attn_dp_size=1)

        with (
            patch("sglang.srt.runtime_context.get_schedule", return_value=sched),
            patch("sglang.srt.runtime_context.get_exec", return_value=ex),
            patch("sglang_tpu.models.muse_spark.get_parallel", return_value=par),
            self.assertLogs("sglang_tpu.models.muse_spark", level="INFO") as cm,
        ):
            MuseSparkForConditionalGeneration._log_decode_batch_cap_status(stub)

        joined = "\n".join(cm.output)
        self.assertIn("fused_decode_batches=(16, 32, 64, 128, 256)", joined)
        self.assertIn("chip_br_max_tok=256", joined)
        self.assertIn("WARNING:", joined)
        self.assertIn("[384]", joined)
        self.assertIn("SGLANG_TPU_MUSE_DECODE_B384=1", joined)
        self.assertIn("SGLANG_TPU_MUSE_DECODE_BRIDGE_MAX_TOKENS=384", joined)

    def test_no_warning_when_b384_enabled(self):
        stub = _make_stub_causal_lm(
            fused_decode_batches=(16, 32, 64, 128, 256, 384),
        )
        sched = SimpleNamespace(max_running_requests=384)
        ex = SimpleNamespace(graph=SimpleNamespace(tpu_compile_bs=[64, 256, 384], torch_compile_max_bs=384))
        par = SimpleNamespace(attn_dp_size=1)

        with (
            tpu_envs.SGLANG_TPU_MUSE_DECODE_B384.override(True),
            patch("sglang.srt.runtime_context.get_schedule", return_value=sched),
            patch("sglang.srt.runtime_context.get_exec", return_value=ex),
            patch("sglang_tpu.models.muse_spark.get_parallel", return_value=par),
            self.assertLogs("sglang_tpu.models.muse_spark", level="INFO") as cm,
        ):
            MuseSparkForConditionalGeneration._log_decode_batch_cap_status(stub)

        joined = "\n".join(cm.output)
        self.assertIn("fused_decode_batches=(16, 32, 64, 128, 256, 384)", joined)
        self.assertIn("chip_br_max_tok=384", joined)
        self.assertNotIn("WARNING:", joined)

    def test_warns_when_explicit_bridge_cap_below_b384(self):
        stub = _make_stub_causal_lm(
            fused_decode_batches=(16, 32, 64, 128, 256, 384),
        )
        sched = SimpleNamespace(max_running_requests=384)
        ex = SimpleNamespace(graph=SimpleNamespace(tpu_compile_bs=[384], torch_compile_max_bs=384))
        par = SimpleNamespace(attn_dp_size=1)

        with (
            tpu_envs.SGLANG_TPU_MUSE_DECODE_B384.override(True),
            tpu_envs.SGLANG_TPU_MUSE_DECODE_BRIDGE_MAX_TOKENS.override(256),
            patch("sglang.srt.runtime_context.get_schedule", return_value=sched),
            patch("sglang.srt.runtime_context.get_exec", return_value=ex),
            patch("sglang_tpu.models.muse_spark.get_parallel", return_value=par),
            self.assertLogs("sglang_tpu.models.muse_spark", level="INFO") as cm,
        ):
            MuseSparkForConditionalGeneration._log_decode_batch_cap_status(stub)

        joined = "\n".join(cm.output)
        self.assertIn("WARNING:", joined)
        self.assertIn("SGLANG_TPU_MUSE_DECODE_BRIDGE_MAX_TOKENS=384", joined)
        self.assertNotIn("SGLANG_TPU_MUSE_DECODE_B384=1", joined)

    def test_warns_b512_when_512_uncapped(self):
        stub = _make_stub_causal_lm(
            fused_decode_batches=(16, 32, 64, 128, 256, 384),
        )
        sched = SimpleNamespace(max_running_requests=512)
        ex = SimpleNamespace(graph=SimpleNamespace(tpu_compile_bs=[512], torch_compile_max_bs=512))
        par = SimpleNamespace(attn_dp_size=1)

        with (
            tpu_envs.SGLANG_TPU_MUSE_DECODE_B384.override(True),
            patch("sglang.srt.runtime_context.get_schedule", return_value=sched),
            patch("sglang.srt.runtime_context.get_exec", return_value=ex),
            patch("sglang_tpu.models.muse_spark.get_parallel", return_value=par),
            self.assertLogs("sglang_tpu.models.muse_spark", level="INFO") as cm,
        ):
            MuseSparkForConditionalGeneration._log_decode_batch_cap_status(stub)

        joined = "\n".join(cm.output)
        self.assertIn("WARNING:", joined)
        self.assertIn("[512]", joined)
        self.assertIn("SGLANG_TPU_MUSE_DECODE_B512=1", joined)
        self.assertIn("SGLANG_TPU_MUSE_DECODE_BRIDGE_MAX_TOKENS=512", joined)

    def test_precompile_kernels_after_loading_invokes_batch_cap_guard(self):
        import sglang_tpu.models.muse_spark as muse_spark

        model_obj = object.__new__(muse_spark.MuseSparkForConditionalGeneration)
        model_obj._megakernel_enabled = False
        mlp = SimpleNamespace(
            _fused_decode_op=object(),
            _fused_decode_batches=(16, 32, 64, 128, 256),
            prepare_fused_decode=lambda **kw: None,
        )
        model_obj.model = SimpleNamespace(
            layers=[SimpleNamespace(mlp=mlp)],
            start_layer=0,
            end_layer=1,
            embed_tokens=SimpleNamespace(weight=None),
            prefill_kernels=None,
            _decode_col_bridges=3,
            _w9_chip_sharded_bridges=True,
            _w9_all_layers_chip_sharded_ready=True,
            _w9_chip_sharded_batches=(64, 128, 256, 384),
            _w75_step_c_kn_ready=True,
        )
        model_obj._finalize_decode_replica_banks = lambda **kw: None
        model_obj._prepare_w8_sparse_v2_weights = lambda: False
        model_obj._prepare_decode_collective_bridges = lambda mode: None

        sched = SimpleNamespace(max_running_requests=384)
        ex = SimpleNamespace(
            graph=SimpleNamespace(tpu_compile_bs=[384], torch_compile_max_bs=384)
        )
        par = SimpleNamespace(attn_dp_size=1)
        with (
            patch.object(
                muse_spark,
                "get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="null"),
            ),
            patch("sglang.srt.runtime_context.get_schedule", return_value=sched),
            patch("sglang.srt.runtime_context.get_exec", return_value=ex),
            patch.object(muse_spark, "get_parallel", return_value=par),
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_ENABLED.override(False),
            tpu_envs.SGLANG_TPU_MUSE_PROBE_BLOCK256_SCALES.override(False),
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES.override(False),
            tpu_envs.SGLANG_TPU_MUSE_DECODE_COLLECTIVE_BRIDGES.override(3),
            self.assertLogs("sglang_tpu.models.muse_spark", level="INFO") as cm,
        ):
            muse_spark.MuseSparkForConditionalGeneration.precompile_kernels_after_loading(
                model_obj
            )

        joined = "\n".join(cm.output)
        self.assertIn("Muse decode batch caps:", joined)
        self.assertIn("WARNING:", joined)
        self.assertIn("SGLANG_TPU_MUSE_DECODE_B384=1", joined)


if __name__ == "__main__":
    unittest.main()
