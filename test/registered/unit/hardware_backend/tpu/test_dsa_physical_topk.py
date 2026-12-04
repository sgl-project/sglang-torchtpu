"""Host-side unit tests for DSA physical-slot top-k gating and op wiring."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import ast
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.attention_pallas_mla_sparse import (
    _PALLAS_SPARSE_MLA_OPS,
    _PLAIN_QBLOCK_MAX_PAGES_PER_SEQ,
    TpuPallasSparseMlaAttnBackend,
    _assemble_split_rows,
    _build_pallas_sparse_mla_kernel_op,
    _physical_topk_supported,
)
from sglang_tpu.dsa_indexer_tpu import (
    _PALLAS_DSA_INDEX_TOPK_OPS,
    _PALLAS_DSA_INDEX_TOPK_SPLIT_OPS,
    build_dsa_index_topk_op,
    build_dsa_index_topk_split_op,
)
from sglang_tpu.envs import envs as tpu_envs


class _SpecAlgo:
    def __init__(self, none: bool):
        self._none = none

    def is_none(self) -> bool:
        return self._none


def _runner(
    *,
    kpool: int = 1,
    page_size: int = 128,
    context_len: int = 32640,
    return_topk: bool = False,
    disagg_mode: str = "null",
    spec_enabled: bool = False,
):
    hf_config = SimpleNamespace(
        index_kpool=kpool,
        qk_rope_head_dim=64,
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config, context_len=context_len),
        page_size=page_size,
        server_args=SimpleNamespace(
            enable_return_indexer_topk=return_topk,
            disaggregation_mode=disagg_mode,
        ),
        spec_algorithm=_SpecAlgo(none=not spec_enabled),
    )


class TestPhysicalTopkGate(CustomTestCase):
    def _resolve(self, runner=None, *, dcp_size: int = 1, extra_ctx: int = 4):
        runner = _runner() if runner is None else runner
        backend = TpuPallasSparseMlaAttnBackend.__new__(TpuPallasSparseMlaAttnBackend)
        backend._kpool = runner.model_config.hf_config.index_kpool
        with (
            mock.patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(attn_dcp_size=dcp_size),
            ),
            mock.patch(
                "sglang.srt.mem_cache.allocation_sizing.get_req_to_token_extra_context_len",
                return_value=extra_ctx,
            ),
        ):
            return backend._resolve_physical_topk(runner)

    def test_enabled_by_default_for_plain_dsa(self):
        self.assertTrue(self._resolve(_runner(page_size=128)))
        self.assertTrue(self._resolve(_runner(page_size=64)))
        # Local MTP shares the target's page table and allocator, so physical
        # slots remain valid across target and draft steps.
        self.assertTrue(self._resolve(_runner(disagg_mode="null", spec_enabled=True)))
        # Disaggregated P/D without speculative decoding does not ship top-k seeds.
        self.assertTrue(
            self._resolve(_runner(disagg_mode="prefill", spec_enabled=False))
        )

    def test_qblock_flag_only_disables_when_reachable(self):
        with tpu_envs.SGLANG_TPU_ENABLE_QBLOCK_SPARSE_MLA_PREFILL.override(True):
            # Reachable q-block: page_size 128 and 256 pages (32640 + 4 tokens).
            self.assertFalse(self._resolve(_runner(page_size=128, context_len=32640)))
            # Kimi-K3.1 128K recipe (139264 + 4 -> 1089 > 256 pages): q-block
            # never triggers, so physical top-k stays enabled.
            self.assertTrue(self._resolve(_runner(page_size=128, context_len=139264)))
            # Exact boundary above 256 pages (32768 + 4 -> 257 pages).
            self.assertTrue(self._resolve(_runner(page_size=128, context_len=32768)))
            # page_size 64 is not a multiple of 128: plain-DSA q-block never runs.
            self.assertTrue(self._resolve(_runner(page_size=64, context_len=8192)))
            # When physical top-k stays enabled under the q-block flag,
            # _build_kernel_op keeps _prefill_op unset and builds the _phys op.
            backend = TpuPallasSparseMlaAttnBackend.__new__(
                TpuPallasSparseMlaAttnBackend
            )
            backend._kpool = 1
            backend._zero_rope = False
            backend._physical_topk = True
            with mock.patch(
                "sglang_tpu.attention_pallas_mla_sparse._build_pallas_sparse_mla_kernel_op",
                side_effect=lambda *a, **kw: ("op", a, kw),
            ):
                op = backend._build_kernel_op()
            self.assertIsNone(backend._prefill_op)
            self.assertEqual(
                op, ("op", (), {"zero_rope": False, "topk_is_physical": True})
            )

    def test_disabled_for_incompatible_configurations(self):
        with tpu_envs.SGLANG_TPU_DSA_PHYSICAL_TOPK.override(False):
            self.assertFalse(self._resolve())
        with tpu_envs.SGLANG_TPU_ENABLE_QBLOCK_SPARSE_MLA_PREFILL.override(True):
            self.assertFalse(self._resolve(_runner(page_size=128, context_len=32640)))
        self.assertFalse(self._resolve(_runner(kpool=4)))
        self.assertFalse(self._resolve(dcp_size=2))
        self.assertFalse(self._resolve(_runner(page_size=96)))
        self.assertFalse(self._resolve(_runner(page_size=0)))
        self.assertFalse(self._resolve(_runner(return_topk=True)))
        self.assertFalse(
            self._resolve(_runner(disagg_mode="prefill", spec_enabled=True))
        )
        self.assertFalse(
            self._resolve(_runner(disagg_mode="decode", spec_enabled=True))
        )
        with mock.patch(
            "sglang.srt.state_capturer.indexer_topk.get_global_indexer_capturer",
            return_value=object(),
        ):
            self.assertFalse(self._resolve())

    def test_qblock_rejects_physical_topk_op(self):
        with self.assertRaisesRegex(ValueError, "q-block prefill"):
            _build_pallas_sparse_mla_kernel_op(qblock_kpool=1, topk_is_physical=True)
        with self.assertRaisesRegex(ValueError, "q-block prefill"):
            _build_pallas_sparse_mla_kernel_op(qblock_kpool=4, topk_is_physical=True)

    def test_supported_helper_boundary_values(self):
        base = dict(
            enabled=True,
            kpool=1,
            dcp_size=1,
            page_size=128,
            pages_per_seq=256,
            qblock_prefill=False,
            return_indexer_topk=False,
            disagg_speculative=False,
        )
        self.assertTrue(_physical_topk_supported(**base))
        self.assertTrue(
            _physical_topk_supported(
                **{**base, "pages_per_seq": 257, "qblock_prefill": True}
            )
        )
        self.assertTrue(
            _physical_topk_supported(
                **{**base, "page_size": 64, "qblock_prefill": True}
            )
        )
        for field, bad_val in (
            ("enabled", False),
            ("kpool", 4),
            ("dcp_size", 4),
            ("page_size", 48),
            ("qblock_prefill", True),
            ("return_indexer_topk", True),
            ("disagg_speculative", True),
        ):
            with self.subTest(field=field):
                self.assertFalse(_physical_topk_supported(**{**base, field: bad_val}))

    def test_plain_qblock_page_bound_matches_fused_kernel_constant(self):
        fused_path = (
            Path(__file__).resolve().parents[5]
            / "sglang_tpu"
            / "attention"
            / "pallas"
            / "mla_sparse_fused.py"
        )
        tree = ast.parse(fused_path.read_text(encoding="utf-8"))
        found = None
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if (
                        isinstance(target, ast.Name)
                        and target.id == "QBLOCK_TOKENS_MAX_PAGES_PER_SEQ"
                    ):
                        found = ast.literal_eval(node.value)
        self.assertEqual(found, _PLAIN_QBLOCK_MAX_PAGES_PER_SEQ)


class TestDistinctPhysicalOpRegistration(CustomTestCase):
    def test_logical_and_physical_ops_register_under_distinct_names(self):
        if torch._C._get_privateuse1_backend_name() == "privateuseone":
            torch.utils.rename_privateuse1_backend("tpu")
        fake_jax = types.ModuleType("jax")
        fake_jax.Array = torch.Tensor
        fake_pallas_mod = types.ModuleType("torch_tpu._internal.pallas")
        seen_names: list[str] = []

        def fake_custom_jax_kernel(fn, *, name, **kwargs):
            seen_names.append(name)
            return fn

        fake_pallas_mod.custom_jax_kernel = fake_custom_jax_kernel
        fake_internal = types.ModuleType("torch_tpu._internal")
        fake_internal.pallas = fake_pallas_mod
        fake_torch_tpu = types.ModuleType("torch_tpu")
        fake_torch_tpu._internal = fake_internal

        fake_dsa_step = types.ModuleType("sglang_tpu.attention.pallas.dsa_index_topk")
        fake_dsa_step.dsa_indexer_step = lambda *a, **kw: (a[0], a[3])

        fake_mla_fused = types.ModuleType(
            "sglang_tpu.attention.pallas.mla_sparse_fused"
        )
        fake_mla_fused.sparse_mla_attention_fused = lambda *a, **kw: (a[0], a[4], a[5])
        fake_mla_fused.sparse_mla_prefill_fused_tokens = lambda *a, **kw: (
            a[0],
            a[4],
            a[5],
        )
        fake_mla_fused.sparse_mla_prefill_window = lambda *a, **kw: (a[0], a[4], a[5])

        saved_idx = dict(_PALLAS_DSA_INDEX_TOPK_OPS)
        saved_split = dict(_PALLAS_DSA_INDEX_TOPK_SPLIT_OPS)
        saved_mla = dict(_PALLAS_SPARSE_MLA_OPS)
        try:
            _PALLAS_DSA_INDEX_TOPK_OPS.clear()
            _PALLAS_DSA_INDEX_TOPK_SPLIT_OPS.clear()
            _PALLAS_SPARSE_MLA_OPS.clear()
            with mock.patch.dict(
                sys.modules,
                {
                    "jax": fake_jax,
                    "torch_tpu": fake_torch_tpu,
                    "torch_tpu._internal": fake_internal,
                    "torch_tpu._internal.pallas": fake_pallas_mod,
                    "sglang_tpu.attention.pallas.dsa_index_topk": fake_dsa_step,
                    "sglang_tpu.attention.pallas.mla_sparse_fused": fake_mla_fused,
                },
            ):
                op_log = build_dsa_index_topk_op(False)
                op_phys = build_dsa_index_topk_op(True)
                split_log = build_dsa_index_topk_split_op(False)
                split_phys = build_dsa_index_topk_split_op(True)
                mla_log = _build_pallas_sparse_mla_kernel_op(topk_is_physical=False)
                mla_phys = _build_pallas_sparse_mla_kernel_op(topk_is_physical=True)
                win_phys = _build_pallas_sparse_mla_kernel_op(
                    window=True, topk_is_physical=True
                )

            self.assertIsNot(op_log, op_phys)
            self.assertIsNot(split_log, split_phys)
            self.assertIsNot(mla_log, mla_phys)
            self.assertIsNot(mla_phys, win_phys)
            self.assertIn("jax_sglang_tpu_pallas::dsa_index_topk", seen_names)
            self.assertIn("jax_sglang_tpu_pallas::dsa_index_topk_phys", seen_names)
            self.assertIn(
                "jax_sglang_tpu_pallas::dsa_index_topk_split_phys", seen_names
            )
            self.assertIn(
                "jax_sglang_tpu_pallas::sparse_mla_attention_fused_phys", seen_names
            )
            self.assertIn(
                "jax_sglang_tpu_pallas::sparse_mla_prefill_window_phys", seen_names
            )
        finally:
            _PALLAS_DSA_INDEX_TOPK_OPS.clear()
            _PALLAS_DSA_INDEX_TOPK_OPS.update(saved_idx)
            _PALLAS_DSA_INDEX_TOPK_SPLIT_OPS.clear()
            _PALLAS_DSA_INDEX_TOPK_SPLIT_OPS.update(saved_split)
            _PALLAS_SPARSE_MLA_OPS.clear()
            _PALLAS_SPARSE_MLA_OPS.update(saved_mla)


class TestAssemblePhysicalSplitRows(CustomTestCase):
    def test_high_physical_slot_values_and_padding_roundtrip(self):
        tp, rows_per_rank, topk = 8, 64, 128
        g = torch.Generator().manual_seed(42)
        # Physical slots across a large pool (up to 16M slots) with -1 padding.
        full = torch.randint(0, 16_000_000, (tp * rows_per_rank, topk), generator=g)
        full = full.to(torch.int32)
        mask = torch.rand((tp * rows_per_rank, topk), generator=g) < 0.25
        full[mask] = -1
        full[-20:] = -1

        slices = list(full.view(tp, rows_per_rank, topk))
        staged = []
        for r in range(tp):
            _assemble_split_rows(
                slices[r], torch.tensor(r), tp, lambda t: (staged.append(t), t)[1]
            )
        total = sum(staged)
        for r in range(tp):
            assembled = _assemble_split_rows(
                slices[r], torch.tensor(r), tp, lambda t: total.clone()
            )
            self.assertTrue(torch.equal(assembled, full))


if __name__ == "__main__":
    unittest.main()
