"""SWA window prefetch geometry of the decode TP megakernel (host-only; needs jax)."""

import unittest
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.megakernels.muse_megakernel import ops
from sglang_tpu.megakernels.muse_megakernel.common.config import MKConfig
from sglang_tpu.megakernels.muse_megakernel.decode.tp.attn import swa_prefetch_slots

register_tpu_ci(est_time=2, suite="stage-a-test-tpu-unit", chips=1)

_LAYERS = 62
# Muse Spark at tp8: per-device heads and expert-TP intermediate slice.
_GEOMETRY = SimpleNamespace(
    hidden=8192,
    head_dim=64,
    q_heads=16,
    kv_heads=2,
    n_layers=_LAYERS,
    n_experts=256,
    top_k=8,
    expert_hidden=4096,
    inter_local=512,
    rms_eps=1e-5,
    post_eps=1e-8,
    scale_query_by=5.473,
    attn_scale=0.125,
    router_mult=0.1768,
    route_scale=1.0,
    router_eps=1e-15,
    window=2048,
    global_layers=tuple(range(1, _LAYERS, 4)),
)
_KINDS = ("fp8",) + ("fp4",) * (_LAYERS - 2) + ("fp8",)


def _config(q: int, n_req: int, page_size: int, kv_sal: bool) -> MKConfig:
    mk = SimpleNamespace(
        geo=_GEOMETRY,
        tp_size=8,
        kinds=_KINDS,
        max_position=262144,
        chunk_pages=4,
        kv_packed=True,
        expert_groups=(),
        moe_mode="tp",
    )
    cfg = ops.MuseMegakernel.config(
        mk,
        rows=ops.step_rows(q * n_req, 8, "tp"),
        q=q,
        n_req=n_req,
        n_page_entries=n_req * 2048,
        page_size=page_size,
        capture=(),
        kv_sal=kv_sal,
        kv_sal_fp8=kv_sal,
    )
    return cfg.validate()


def _swa_slots(cfg: MKConfig) -> int:
    """The prefetch's slots per request on the SWA geometry the kernel builds (per_geom)."""
    cp = cfg.swa_chunk_pages or cfg.chunk_pages
    kr = 2 * cfg.swa_kv_group if cfg.swa_chunk_pages else cfg.kv_ring
    return swa_prefetch_slots(cfg.window, cfg.rows_per_req, cp * cfg.page_size, kr)


class TestMuseMegakernelV2SwaPrefetch(CustomTestCase):
    def test_ring_holding_one_window_keeps_the_base_schedule(self):
        # fused pool, 64-token pages: a window is 10 of the 16 ring slots, two do not fit
        cfg = _config(q=4, n_req=4, page_size=64, kv_sal=False)
        self.assertEqual(cfg.kv_ring, 16)
        self.assertEqual(_swa_slots(cfg), 0)

    def test_served_geometries_prefetch(self):
        # fused 128-token pages and SAL 512-token SWA chunks: 512-token chunks either way
        for page_size, kv_sal in ((128, False), (256, True)):
            for q, n_req, slots in ((1, 4, 5), (4, 4, 6), (4, 16, 6), (8, 4, 6)):
                with self.subTest(page_size=page_size, kv_sal=kv_sal, q=q, n_req=n_req):
                    cfg = _config(q, n_req, page_size, kv_sal)
                    self.assertEqual(_swa_slots(cfg), slots)


if __name__ == "__main__":
    unittest.main()
