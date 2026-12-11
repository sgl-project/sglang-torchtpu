"""CPU regression coverage for padded linear-attention inputs and outputs."""

from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch._dynamo.testing import CompileCounter

import sglang.srt.layers.radix_linear_attention as radix_linear_attention
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.prefill_graph import prefill_graph_scope
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class _FakeAttentionBackend:
    linear_extend_trims_padding = True

    def forward(
        self,
        *,
        layer,
        forward_batch,
        mixed_qkv,
        a,
        b,
        linear_attn_output=None,
    ):
        del layer
        torch.testing.assert_close(forward_batch.out_cache_loc, torch.arange(3))
        assert mixed_qkv.shape[0] == 3
        assert a.shape[0] == 3
        assert b.shape[0] == 3
        if linear_attn_output is None:
            return torch.full((1, 3, 2, 4), 5.0)
        linear_attn_output.fill_(5.0)
        return linear_attn_output


class _FailingAttentionBackend:
    linear_extend_trims_padding = True

    def forward(self, **kwargs):
        del kwargs
        raise RuntimeError("backend failure")


class _ExtendMode:
    def is_extend(self):
        return True

    def is_target_verify(self):
        return False


class _TargetVerifyMode:
    def is_extend(self):
        return True

    def is_target_verify(self):
        return True


class _PhysicalAttentionBackend:
    linear_extend_trims_padding = True

    def forward(self, *, layer, forward_batch, mixed_qkv, a, b):
        del layer, forward_batch
        assert mixed_qkv.shape[0] == 5
        assert a.shape[0] == 5
        assert b.shape[0] == 5
        return torch.full((1, 5, 2, 4), 9.0)


class _BucketAttentionBackend:
    linear_extend_trims_padding = False

    def forward(self, *, mixed_qkv, **kwargs):
        return mixed_qkv.reshape(1, -1, 2, 4)


class TestRadixLinearAttentionPadding(CustomTestCase):
    def test_non_trimming_backend_keeps_bucket_shape_in_compiled_prefill(self):
        """Changing logical prompt length must reuse the padded graph when the
        backend declares it does not trim DP-padded extend rows (TPU GDN)."""
        layer = radix_linear_attention.RadixLinearAttention(0, 1, 1, 2, 4, 4, 4)
        batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=1,
            input_ids=torch.zeros(5, dtype=torch.int64),
            req_pool_indices=torch.zeros(1, dtype=torch.int64),
            seq_lens=torch.tensor([3]),
            seq_lens_sum=3,
            out_cache_loc=torch.arange(5),
        )
        backend = _BucketAttentionBackend()
        counter = CompileCounter()
        compiled = torch.compile(layer.forward, backend=counter, fullgraph=True)
        with (
            patch.object(
                radix_linear_attention, "get_attn_backend", new=lambda: backend
            ),
        ):
            for logical_tokens in (5, 3, 1):
                batch.global_num_token_non_padded_cpu = logical_tokens
                output = compiled(
                    forward_batch=batch,
                    mixed_qkv=torch.zeros((5, 8)),
                    a=torch.zeros((5, 2)),
                    b=torch.zeros((5, 2)),
                )
                torch.testing.assert_close(output, torch.zeros((1, 5, 2, 4)))
        self.assertEqual(counter.frame_count, 1)

    def test_graph_dispatch_distinguishes_prefill_decode_and_verify(self):
        layer = radix_linear_attention.RadixLinearAttention(
            layer_id=0,
            num_q_heads=1,
            num_k_heads=1,
            num_v_heads=2,
            head_q_dim=4,
            head_k_dim=4,
            head_v_dim=4,
        )
        for mode, extend, verify in (
            ("prefill", True, False),
            ("decode", False, False),
            ("verify", True, True),
        ):
            for breakable, full in ((False, False), (True, False), (False, True)):
                batch = SimpleNamespace(
                    forward_mode=SimpleNamespace(
                        is_extend=lambda: extend,
                        is_target_verify=lambda: verify,
                        is_extend_without_speculative=lambda: extend and not verify,
                    ),
                    global_num_token_non_padded_cpu=3,
                    out_cache_loc=torch.arange(3),
                )
                with (
                    self.subTest(mode=mode, breakable=breakable, full=full),
                    prefill_graph_scope(full_graph=full),
                    patch.object(
                        radix_linear_attention,
                        "is_in_breakable_cuda_graph",
                        return_value=breakable,
                    ),
                    patch.object(
                        radix_linear_attention,
                        "is_in_full_prefill_graph",
                        return_value=full,
                    ),
                    patch.object(
                        radix_linear_attention,
                        "get_attn_backend",
                        return_value=_FakeAttentionBackend(),
                    ),
                    patch.object(
                        radix_linear_attention,
                        "_linear_extend_in_graph",
                        return_value=False,
                    ),
                    patch.object(layer, "_eager_linear_attention") as eager,
                ):
                    layer.forward(
                        batch, torch.zeros(3, 8), torch.zeros(3, 2), torch.zeros(3, 2)
                    )
                    self.assertEqual(
                        eager.called, extend and (full or (breakable and not verify))
                    )

    def test_decode_bcg_without_prefill_scope_uses_backend(self):

        layer = radix_linear_attention.RadixLinearAttention(0, 1, 1, 2, 4, 4, 4)
        for mode in (
            ForwardMode.DECODE,
            ForwardMode.TARGET_VERIFY,
            ForwardMode.DLLM_EXTEND,
        ):
            batch = SimpleNamespace(
                forward_mode=mode,
                global_num_token_non_padded_cpu=3,
                out_cache_loc=torch.arange(3),
            )
            with (
                self.subTest(mode=mode),
                patch.object(
                    radix_linear_attention,
                    "is_in_breakable_cuda_graph",
                    return_value=True,
                ),
                patch.object(
                    radix_linear_attention,
                    "get_attn_backend",
                    return_value=_FakeAttentionBackend(),
                ),
                patch.object(layer, "_eager_linear_attention") as eager,
            ):
                out = layer(
                    batch, torch.zeros(3, 8), torch.zeros(3, 2), torch.zeros(3, 2)
                )
                eager.assert_not_called()
                torch.testing.assert_close(out, torch.full((1, 3, 2, 4), 5.0))

    def test_linear_extend_in_graph_does_not_create_an_eager_break(self):
        layer = radix_linear_attention.RadixLinearAttention(0, 1, 1, 2, 4, 4, 4)
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(
                is_extend=lambda: True,
                is_extend_without_speculative=lambda: True,
            ),
            global_num_token_non_padded_cpu=3,
            out_cache_loc=torch.arange(3),
        )
        with (
            prefill_graph_scope(full_graph=False),
            patch.object(
                radix_linear_attention, "is_in_breakable_cuda_graph", return_value=True
            ),
            patch.object(
                radix_linear_attention, "_linear_extend_in_graph", return_value=True
            ),
            patch.object(
                radix_linear_attention,
                "get_attn_backend",
                return_value=_FakeAttentionBackend(),
            ),
            patch.object(layer, "_eager_linear_attention") as eager,
        ):
            out = layer(batch, torch.zeros(3, 8), torch.zeros(3, 2), torch.zeros(3, 2))
        eager.assert_not_called()
        torch.testing.assert_close(out, torch.full((1, 3, 2, 4), 5.0))

    def test_eager_padded_input_is_sliced_and_output_shape_is_restored(self):
        layer = radix_linear_attention.RadixLinearAttention(
            layer_id=0,
            num_q_heads=1,
            num_k_heads=1,
            num_v_heads=2,
            head_q_dim=4,
            head_k_dim=4,
            head_v_dim=4,
        )
        original_out_cache_loc = torch.arange(5)
        forward_batch = SimpleNamespace(
            forward_mode=_ExtendMode(),
            global_num_token_non_padded_cpu=3,
            out_cache_loc=original_out_cache_loc,
        )

        with (
            patch.object(
                radix_linear_attention,
                "is_in_full_prefill_graph",
                return_value=False,
            ),
            patch.object(
                radix_linear_attention,
                "get_attn_backend",
                return_value=_FakeAttentionBackend(),
            ),
        ):
            output = layer.forward(
                forward_batch=forward_batch,
                mixed_qkv=torch.zeros((5, 8)),
                a=torch.zeros((5, 2)),
                b=torch.zeros((5, 2)),
            )

        torch.testing.assert_close(output[:, :3], torch.full((1, 3, 2, 4), 5.0))
        torch.testing.assert_close(output[:, 3:], torch.zeros((1, 2, 2, 4)))
        self.assertIs(forward_batch.out_cache_loc, original_out_cache_loc)

    def test_target_verify_keeps_physical_rows_matching_its_metadata(self):
        layer = radix_linear_attention.RadixLinearAttention(
            layer_id=0,
            num_q_heads=1,
            num_k_heads=1,
            num_v_heads=2,
            head_q_dim=4,
            head_k_dim=4,
            head_v_dim=4,
        )
        original_out_cache_loc = torch.arange(5)
        forward_batch = SimpleNamespace(
            forward_mode=_TargetVerifyMode(),
            global_num_token_non_padded_cpu=3,
            out_cache_loc=original_out_cache_loc,
        )

        with (
            patch.object(
                radix_linear_attention,
                "is_in_full_prefill_graph",
                return_value=False,
            ),
            patch.object(
                radix_linear_attention,
                "get_attn_backend",
                return_value=_PhysicalAttentionBackend(),
            ),
        ):
            output = layer.forward(
                forward_batch=forward_batch,
                mixed_qkv=torch.zeros((5, 8)),
                a=torch.zeros((5, 2)),
                b=torch.zeros((5, 2)),
            )

        torch.testing.assert_close(output, torch.full((1, 5, 2, 4), 9.0))
        self.assertIs(forward_batch.out_cache_loc, original_out_cache_loc)

    def test_eager_backend_failure_restores_out_cache_loc(self):
        layer = radix_linear_attention.RadixLinearAttention(
            layer_id=0,
            num_q_heads=1,
            num_k_heads=1,
            num_v_heads=2,
            head_q_dim=4,
            head_k_dim=4,
            head_v_dim=4,
        )
        original_out_cache_loc = torch.arange(5)
        forward_batch = SimpleNamespace(
            forward_mode=_ExtendMode(),
            global_num_token_non_padded_cpu=3,
            out_cache_loc=original_out_cache_loc,
        )

        with (
            patch.object(
                radix_linear_attention,
                "is_in_full_prefill_graph",
                return_value=False,
            ),
            patch.object(
                radix_linear_attention,
                "get_attn_backend",
                return_value=_FailingAttentionBackend(),
            ),
            self.assertRaisesRegex(RuntimeError, "backend failure"),
        ):
            layer.forward(
                forward_batch=forward_batch,
                mixed_qkv=torch.zeros((5, 8)),
                a=torch.zeros((5, 2)),
                b=torch.zeros((5, 2)),
            )

        self.assertIs(forward_batch.out_cache_loc, original_out_cache_loc)

    def test_padded_output_tail_is_initialized(self):
        for padded_num_tokens in (3, 5):
            with self.subTest(padded_num_tokens=padded_num_tokens):
                original_out_cache_loc = torch.arange(padded_num_tokens)
                forward_batch = SimpleNamespace(
                    global_num_token_non_padded_cpu=3,
                    out_cache_loc=original_out_cache_loc,
                )
                context = SimpleNamespace(
                    forward_batch=forward_batch,
                    attention_layers=[object()],
                )
                output = torch.full((1, padded_num_tokens, 2, 4), float("nan"))

                with (
                    patch.object(
                        radix_linear_attention,
                        "is_in_full_prefill_graph",
                        return_value=True,
                    ),
                    patch.object(
                        radix_linear_attention,
                        "get_attn_backend",
                        return_value=_FakeAttentionBackend(),
                    ),
                ):
                    radix_linear_attention._linear_attention_with_output_impl(
                        mixed_qkv=torch.zeros((padded_num_tokens, 8)),
                        a=torch.zeros((padded_num_tokens, 2)),
                        b=torch.zeros((padded_num_tokens, 2)),
                        output=output,
                        attention_layer=context.attention_layers[0],
                        forward_batch=forward_batch,
                    )

                torch.testing.assert_close(output[:, :3], torch.full((1, 3, 2, 4), 5.0))
                torch.testing.assert_close(
                    output[:, 3:],
                    torch.zeros((1, padded_num_tokens - 3, 2, 4)),
                )
                self.assertIs(forward_batch.out_cache_loc, original_out_cache_loc)


class TestLinearExtendTrimsPaddingFlag(CustomTestCase):
    def test_hybrid_wrapper_answers_for_its_linear_backend(self):
        """RadixLinearAttention reads the flag off the hybrid wrapper, so the
        wrapper must report its linear backend's value, not the base default."""
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            HybridLinearAttnBackend,
        )

        for trims in (True, False):
            hybrid = object.__new__(HybridLinearAttnBackend)
            hybrid.linear_attn_backend = SimpleNamespace(
                linear_extend_trims_padding=trims
            )
            self.assertIs(hybrid.linear_extend_trims_padding, trims)


if __name__ == "__main__":
    import unittest

    unittest.main()
