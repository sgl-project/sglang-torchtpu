"""CPU tests for --attention-backend flywheel's startup contract."""

import subprocess
import sys
import types
import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _server_args(**overrides):
    fields = dict(
        attention_backend="flywheel",
        prefill_attention_backend=None,
        decode_attention_backend=None,
        page_size=128,
        kv_cache_dtype="auto",
        dtype="bfloat16",
        speculative_algorithm=None,
        disaggregation_mode="null",
        pp_size=1,
        dcp_size=1,
        attn_cp_size=1,
        attn_dp_size=1,
        enable_mixed_chunk=False,
        enable_hierarchical_cache=False,
        enable_unified_memory=False,
    )
    fields.update(overrides)
    return types.SimpleNamespace(**fields)


class TestFlywheelServerArgs(CustomTestCase):
    def test_accepts_the_served_configuration(self):
        from sglang_tpu.attention_flywheel import validate_flywheel_server_args

        validate_flywheel_server_args(_server_args())
        validate_flywheel_server_args(
            _server_args(page_size=256, kv_cache_dtype="bf16")
        )
        for kv_cache_dtype in ("fp8_e4m3", "fp8_e5m2"):
            validate_flywheel_server_args(_server_args(kv_cache_dtype=kv_cache_dtype))
        # A mixed batch runs as an extend.
        validate_flywheel_server_args(_server_args(enable_mixed_chunk=True))

    def test_rejects_what_the_kernels_cannot_serve(self):
        from sglang_tpu.attention_flywheel import validate_flywheel_server_args

        for overrides, message in (
            ({"page_size": 192}, "--page-size 192"),
            ({"kv_cache_dtype": "fp4_e2m1"}, "--kv-cache-dtype fp4_e2m1"),
            ({"dtype": "float32"}, "--dtype float32"),
            ({"decode_attention_backend": "pallas_tpu_rpa_v3"}, "must both be"),
            ({"speculative_algorithm": "EAGLE"}, "speculative decoding"),
            ({"disaggregation_mode": "prefill"}, "disaggregation"),
            ({"pp_size": 2}, "pipeline parallelism"),
            ({"dcp_size": 2}, "decode context parallelism"),
            ({"attn_cp_size": 2}, "prefill context parallelism"),
            ({"attn_dp_size": 2}, "DP attention"),
            ({"enable_hierarchical_cache": True}, "hierarchical cache"),
            ({"enable_unified_memory": True}, "--enable-unified-memory"),
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ValueError, message):
                    validate_flywheel_server_args(_server_args(**overrides))

    def test_allocates_the_flywheel_pool(self):
        # flywheel's 4D pool; the 5D fused buffer costs a whole-layer relayout
        # per call at head_dim 256, and the generic MHA pool does not match.
        from sglang_tpu.kv_pool import TpuFlywheelKVPool
        from sglang_tpu.tpu_platform import _mha_kv_pool_cls

        self.assertIs(_mha_kv_pool_cls("flywheel"), TpuFlywheelKVPool)

    def test_mla_model_check(self):
        # flywheel's MLA kernels fix the latent at 512 + 64 and the query heads
        # per rank; DSA models need the sparse kernels.
        from unittest import mock

        from sglang_tpu.attention_flywheel_mla import check_flywheel_mla_model

        def problems(*, arch="DeepseekV2ForCausalLM", rank=512, rope=64, heads=16):
            model_config = types.SimpleNamespace(
                hf_config={"architectures": [arch], "index_topk": 2048},
                kv_lora_rank=rank,
                qk_rope_head_dim=rope,
                get_num_attention_heads=lambda tp: heads // tp,
            )
            # Not fp8: a DSA model reports it needs --kv-cache-dtype fp8_e4m3.
            runner = types.SimpleNamespace(
                model_config=model_config, kv_cache_dtype=None
            )
            parallel = types.SimpleNamespace(attn_tp_size=2)
            with mock.patch(
                "sglang.srt.runtime_context.get_parallel", return_value=parallel
            ):
                return check_flywheel_mla_model(runner)

        self.assertEqual(problems(), [])
        self.assertEqual(problems(rope=0), [])  # NoPE: a zero placeholder rope
        for overrides, message in (
            ({"arch": "DeepseekV32ForCausalLM"}, "sparse"),
            ({"rank": 256}, "kv_lora_rank 256"),
            ({"rope": 32}, "qk_rope_head_dim 32"),
            ({"heads": 8}, "4 query heads per rank"),
        ):
            with self.subTest(overrides=overrides):
                self.assertTrue(any(message in p for p in problems(**overrides)))

    def test_startup_imports_no_flywheel_tpu(self):
        # The launcher validates server args, and CPU hosts import the plugin,
        # without flywheel_tpu or JAX; only constructing the backend loads them.
        code = (
            "import sys\n"
            "from sglang_tpu.attention_flywheel import validate_flywheel_server_args\n"
            "from sglang_tpu.tpu_platform import _rpa_kernel_spec\n"
            "assert _rpa_kernel_spec('flywheel').min_page_size == 128\n"
            "loaded = sorted(m for m in ('flywheel_tpu', 'jax') if m in sys.modules)\n"
            "assert not loaded, loaded\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])


class TestFlywheelGdnOp(CustomTestCase):
    def test_rejects_radix_snapshots_at_startup(self):
        from sglang_tpu.attention_flywheel_gdn import build_flywheel_gdn_op

        backend = types.SimpleNamespace(_extra_buffer_enabled=True)
        with self.assertRaisesRegex(ValueError, "--disable-radix-cache"):
            build_flywheel_gdn_op(backend)

    def test_rejects_snapshots_and_verify_windows_per_call(self):
        from unittest import mock

        from sglang_tpu import attention_flywheel_gdn

        calls = []
        with mock.patch.object(
            attention_flywheel_gdn,
            "_register_flywheel_gdn_op",
            return_value=lambda *args: calls.append(args),
        ):
            op = attention_flywheel_gdn.build_flywheel_gdn_op(
                types.SimpleNamespace(_extra_buffer_enabled=False)
            )
        args = tuple(range(18))
        op(*args, batched_only=True, prefill_only=False)
        self.assertEqual(calls, [args])
        for kwargs in (
            {"track_indices": object()},
            {"read_offsets": object()},
            {"num_spec_tokens": 3},
        ):
            with self.subTest(kwargs=list(kwargs)):
                with self.assertRaisesRegex(ValueError, "verify windows"):
                    op(*args, **kwargs)



class TestFlywheelKdaBackend(CustomTestCase):
    def test_factory_picks_the_backend_class(self):
        from unittest import mock

        from sglang_tpu.attention_flywheel_kda import FlywheelKDAAttnBackend
        from sglang_tpu.attention_kda_pallas import TpuKDAAttnBackend
        from sglang_tpu.tpu_platform import create_tpu_kda_backend

        for backend, want in (
            ("flywheel", FlywheelKDAAttnBackend),
            ("pallas_tpu_mla_sparse", TpuKDAAttnBackend),
        ):
            runner = types.SimpleNamespace(decode_attention_backend_str=backend)
            with mock.patch.object(want, "__init__", return_value=None):
                self.assertIs(type(create_tpu_kda_backend(runner)), want)

if __name__ == "__main__":
    unittest.main()
