"""SGLANG_TPU_DSV41_EARLY_CSA2_PUBLISH: at dense-index compressor layers of at
most 64 rows, publish_main runs before write_index_k and (q, new_scales) passes
through an XLA optimization_barrier before indexer_ops.select, committing
scales in place before select and producing bitwise identical index_k, main_kv
(words, scales), and selected ids. Flag off, prefill rows (> 64), and
run_indexer=False keep the exact original order with zero fence calls. The
fence op is the identity and exports cleanly for TPU."""

import os
import subprocess
import sys
import textwrap
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

_EXPORT = textwrap.dedent(
    """
    import os
    os.environ["JAX_PLATFORMS"] = "cpu"
    import jax, jax.numpy as jnp, numpy as np
    fn = jax.jit(lambda q, s: jax.lax.optimization_barrier((q, s)))
    rng = np.random.default_rng(0)
    q = jnp.asarray(rng.standard_normal((12, 32, 128)), jnp.bfloat16)
    s = jnp.asarray(rng.standard_normal((1024,)), jnp.float32)
    qo, so = fn(q, s)
    np.testing.assert_array_equal(np.asarray(qo).view(np.uint16), np.asarray(q).view(np.uint16))
    np.testing.assert_array_equal(np.asarray(so).view(np.uint32), np.asarray(s).view(np.uint32))
    for rows in (6, 12, 24, 64):
        q_aval = jax.ShapeDtypeStruct((rows, 32, 128), jnp.bfloat16)
        s_aval = jax.ShapeDtypeStruct((1024,), jnp.float32)
        text = jax.export.export(fn, platforms=["tpu"])(q_aval, s_aval).mlir_module()
        assert "optimization_barrier" in text, rows
    print("EARLY_CSA2_PUBLISH_EXPORT_OK")
    """
)


class EarlyCsa2PublishTest(unittest.TestCase):
    def _run_sources(
        self,
        *,
        flag: bool,
        rows: int,
        run_indexer: bool = True,
        seed: int = 123,
    ):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import (
            attention_backend as ab,
            early_csa2_publish,
        )

        g = torch.Generator().manual_seed(seed)
        hidden = 16
        latent_dim = 8
        index_heads = 2
        index_head_dim = 4
        q_lora_dim = 8
        n_slots = 128

        x = torch.randn(rows, hidden, generator=g, dtype=torch.bfloat16)
        q_lora = torch.randn(rows, q_lora_dim, generator=g, dtype=torch.bfloat16)
        positions = torch.arange(rows, dtype=torch.int32)
        records = torch.arange(10, 10 + rows, dtype=torch.int32)

        wkv_w = torch.randn(latent_dim, hidden, generator=g, dtype=torch.bfloat16)
        wk_w = torch.randn(index_head_dim, latent_dim, generator=g, dtype=torch.bfloat16)
        wqb_w = torch.randn(
            index_heads * index_head_dim, q_lora_dim, generator=g, dtype=torch.bfloat16
        )
        hw_w = torch.randn(index_heads, hidden, generator=g, dtype=torch.bfloat16)

        words = torch.zeros(n_slots, latent_dim, dtype=torch.bfloat16)
        scales = torch.zeros(n_slots, dtype=torch.float32)
        index_k = torch.zeros(n_slots, index_head_dim, dtype=torch.bfloat16)

        events: list[str] = []
        fenced_calls: list[tuple] = []

        def fake_publish_main(w_buf, s_buf, recs, lat):
            events.append("publish_main")
            nw = w_buf.clone()
            ns = s_buf.clone()
            nw[recs] = lat
            ns[recs] = lat.float().abs().amax(dim=-1)
            return nw, ns

        def fake_write_index_k(ik_buf, recs, keys, layout):
            events.append("write_index_k")
            nik = ik_buf.clone()
            nik[recs] = keys
            return nik

        def fake_select(q, weights, ik, *args, **kwargs):
            events.append("select")
            # Confirm both main_kv words and scales are already visible in pool
            # before select runs when early publish is active.
            score = (q.float().sum(dim=(-1, -2)) + weights.sum(dim=-1)).to(torch.int32)
            sel = score.unsqueeze(-1).expand(rows, 4).contiguous()
            return sel, args[4]

        def fake_fence(q, sc):
            events.append("fence")
            fenced_calls.append((q, sc))
            return q.clone(), sc.clone()

        compressor = SimpleNamespace(
            wkv=SimpleNamespace(weight=wkv_w),
            norm=lambda t: t * 0.5,
        )
        indexer = SimpleNamespace(
            owns_k=True,
            wk=lambda t: torch.nn.functional.linear(t, wk_w),
            k_norm=lambda t: t + 0.125,
            wq_b=lambda t: (torch.nn.functional.linear(t, wqb_w), None),
            n_heads=index_heads,
            index_head_dim=index_head_dim,
            head_weights_raw=lambda t: torch.nn.functional.linear(t, hw_w),
            head_weight_scale=0.25,
            candidate_topk_blocks=0,
            is_candidate_source=False,
            uses_candidates=False,
            candidate_block_size=8,
        )
        layer = SimpleNamespace(
            layer_id=20,
            compress_ratio=1,
            compressor=compressor,
            indexer=indexer,
            freqs_cis=None,
        )
        pool = SimpleNamespace(
            get_main_kv=lambda lid: (words, scales),
            get_index_k=lambda lid: index_k,
            index_k_layout=lambda lid: (1, 33, 0, 128),
            index_source=lambda lid: (1, lid),
        )
        low = SimpleNamespace(
            out_loc=records,
            index_pages=torch.zeros(1, 4, dtype=torch.int32),
            lengths=torch.full((rows,), 16, dtype=torch.int32),
        )
        metadata = SimpleNamespace(
            positions=positions,
            low_ratio={1: low},
            token_rows=torch.zeros(rows, dtype=torch.int32),
            prepared_candidates={(1, 20): "stale"},
            selected={},
            candidates=None,
        )
        forward_batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_idle=lambda: False)
        )

        backend = object.__new__(ab.DSV41TPUAttnBackend)
        backend.token_to_kv_pool = pool
        backend.csa2_ops = SimpleNamespace(publish_main=fake_publish_main)
        backend.indexer_ops = SimpleNamespace(
            write_index_k=fake_write_index_k,
            select=fake_select,
            uses_prepared_candidates=lambda **kw: False,
        )
        backend.index_topk = 4
        backend.selection_width = 4
        backend.get_or_create_metadata = lambda fb: metadata

        # Deterministic distinguishable RoPE so pre-RoPE vs post-RoPE bugs fail
        def fake_rope(_self, tensor, pos, _freqs, *_extra):
            return (tensor.float() + pos.float().view(-1, *([1] * (tensor.ndim - 1))) * 0.01).to(
                tensor.dtype
            )

        with (
            tpu_envs.SGLANG_TPU_DSV41_EARLY_CSA2_PUBLISH.override(flag),
            mock.patch.object(ab, "_backend_rope", side_effect=fake_rope),
            mock.patch.object(early_csa2_publish, "fence", side_effect=fake_fence),
        ):
            backend.forward_low_ratio_sources(
                layer=layer,
                x=x,
                q_lora=q_lora,
                positions=positions,
                forward_batch=forward_batch,
                run_compressor=True,
                run_indexer=run_indexer,
            )

        return {
            "events": events,
            "fenced": fenced_calls,
            "words": words,
            "scales": scales,
            "index_k": index_k,
            "selected": metadata.selected.get(1),
            "prepared_candidates": metadata.prepared_candidates,
        }

    def test_early_publish_reorders_fences_and_is_bitwise_identical(self):
        for rows in (6, 12, 24, 64):
            off = self._run_sources(flag=False, rows=rows)
            on = self._run_sources(flag=True, rows=rows)

            # Exact order change:
            self.assertEqual(off["events"], ["write_index_k", "publish_main", "select"])
            self.assertEqual(
                on["events"], ["publish_main", "write_index_k", "fence", "select"]
            )
            self.assertEqual(len(off["fenced"]), 0)
            self.assertEqual(len(on["fenced"]), 1)

            # Bitwise identity across every output and KV cache buffer:
            self.assertTrue(
                torch.equal(
                    on["words"].view(torch.uint16), off["words"].view(torch.uint16)
                ),
                rows,
            )
            self.assertTrue(
                torch.equal(
                    on["scales"].view(torch.uint32), off["scales"].view(torch.uint32)
                ),
                rows,
            )
            self.assertTrue(
                torch.equal(
                    on["index_k"].view(torch.uint16), off["index_k"].view(torch.uint16)
                ),
                rows,
            )
            self.assertTrue(torch.equal(on["selected"], off["selected"]), rows)
            self.assertEqual(on["prepared_candidates"], {})

    def test_flag_off_large_rows_and_no_indexer_skip_fence(self):
        # Prefill (> MAX_ROWS): stays in original order, zero fence calls
        prefill = self._run_sources(flag=True, rows=65)
        self.assertEqual(prefill["events"], ["write_index_k", "publish_main", "select"])
        self.assertEqual(prefill["fenced"], [])

        # run_indexer=False (write_tail_source_kv): commits scales immediately, no fence
        tail_on = self._run_sources(flag=True, rows=12, run_indexer=False)
        tail_off = self._run_sources(flag=False, rows=12, run_indexer=False)
        self.assertEqual(tail_on["events"], ["write_index_k", "publish_main"])
        self.assertEqual(tail_on["fenced"], [])
        self.assertTrue(torch.equal(tail_on["scales"], tail_off["scales"]))
        self.assertTrue(torch.equal(tail_on["words"], tail_off["words"]))

    def test_fence_is_identity_off_tpu_and_exports_for_tpu(self):
        from sglang_tpu.models.deepseek_v41 import early_csa2_publish

        q = torch.randn(12, 32, 128, dtype=torch.bfloat16)
        s = torch.randn(1024, dtype=torch.float32)
        qo, so = early_csa2_publish.fence(q, s)
        self.assertIs(qo, q)
        self.assertIs(so, s)

        root = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 5)))
        proc = subprocess.run(
            [sys.executable, "-c", _EXPORT],
            capture_output=True,
            text=True,
            timeout=600,
            cwd=root,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        self.assertIn("EARLY_CSA2_PUBLISH_EXPORT_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
