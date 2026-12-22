"""Verify-path draft KV write of the Kimi-K3.1 MLA DFlash draft at TP32, kernel in
Pallas TPU interpret mode on CPU, against a per-token scatter of committed rows."""

import unittest
from types import SimpleNamespace
from unittest import mock

import jax.numpy as jnp
import torch
import torch.nn.functional as F
from jax.experimental.hijax import TransformedRef
from jax.experimental.pallas import tpu as pltpu
from torch import nn

from sglang.srt.layers.rotary_embedding import base, get_rope, rope_variant
from sglang.srt.runtime_context import publish
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.dflash_draft_kv_write import dflash_write_draft_kv
from sglang_tpu.kv_fused_rope_write import fused_rope_write_kv_jax
from sglang_tpu.kv_pool import TpuFusedMHATokenToKVPool
from sglang_tpu.models.dflash_mla import DFlashMLAAttention

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

HEADS, NOPE, ROPE, V_DIM, HIDDEN, LAYERS = 3, 128, 64, 128, 256, 2
PAGE, PAGES, BLOCK, BF16, K_DIM = 128, 16, 8, torch.bfloat16, NOPE + ROPE
YARN = dict(rope_type="deepseek_yarn", factor=32.0, mscale=1.0, mscale_all_dim=1.0)
YARN.update(beta_fast=32, beta_slow=1, original_max_position_embeddings=32768)
# (first row, commit) per request: commits of 0 and 8, ending on or past a page end.
REQS = [(124, 8), (127, 8), (125, 3), (125, 4), (120, 8), (121, 0), (8, 0), (64, 5)]
REQS += [(126, 2), (122, 7), (100, 8), (123, 6), (9, 1), (127, 1), (126, 3), (50, 4)]


class _Attn(DFlashMLAAttention):  # plain linear K/V projections
    def __init__(self, rope: nn.Module) -> None:
        nn.Module.__init__(self)
        self.rotary_emb, self.num_heads, self.num_kv_heads = rope, HEADS, HEADS
        self.head_dim, self.v_head_dim, self.qk_rope_head_dim = K_DIM, V_DIM, ROPE
        self.kv = nn.Linear(HIDDEN, HEADS * (NOPE + V_DIM), bias=False, dtype=BF16)
        self.pe = nn.Linear(HIDDEN, ROPE, bias=False, dtype=BF16)

    def _project_kv(self, x):
        kv = self.kv(x).view(-1, HEADS, NOPE + V_DIM)
        return kv[..., :NOPE], self.pe(x).unsqueeze(1), kv[..., NOPE:]


def _verify_inputs(bs: int) -> dict:
    offs, commits = torch.tensor(REQS[:bs], dtype=torch.int32).T
    rows, req = offs[:, None] + torch.arange(BLOCK), torch.arange(bs)[:, None]
    # Request i starts in page 1 + i and spills into 1 + (i + 5) % PAGES, not 2 + i.
    pages = torch.where(rows < PAGE, 1 + req, 1 + (req + 5) % PAGES)
    loc2d = pages * PAGE + rows % PAGE
    return dict(
        ctx_hidden=torch.randn(bs * BLOCK, HIDDEN, dtype=BF16),
        # Request 0 crosses yarn's original_max_position_embeddings (32768).
        ctx_positions=(32764 + 1000 * req + torch.arange(BLOCK)).reshape(-1),
        ctx_cache_loc=(loc2d * (torch.arange(BLOCK) < commits[:, None])).reshape(-1),
        cache_loc_2d=loc2d,
        commit_lens=commits,
        max_num_reqs=bs,
    )


# Interpret-mode DMAs take indexers, not ref reshapes. The kernel's one ref reshape
# merges [pages, page_size] into slots: buffers go in as [1, slots], so it is .at[0].
@pltpu.force_tpu_interpret_mode()
@mock.patch.object(TransformedRef, "reshape", lambda ref, *_: ref.at[0])
def _interpret_write(*, kv_bufs, max_span_len, **kw):
    """fused_rope_write_kv on CPU: the real kernel in Pallas TPU interpret mode."""
    spans = [kw[n].to(torch.int32) for n in ("dst_starts", "src_starts", "span_lens")]
    rope = [kw["k"], kw["v"], kw["cos"].unsqueeze(1), kw["sin"].unsqueeze(1)]
    bufs = [buf.view(1, -1, *buf.shape[2:]) for buf in kv_bufs]
    args = map(jnp.from_dlpack, spans + rope + bufs)
    outs = fused_rope_write_kv_jax(*args, max_span_len=max_span_len)
    for buf, out in zip(kv_bufs, outs):
        buf.copy_(torch.from_dlpack(out).view(buf.shape))


def _scatter_committed(model, bufs, *, ctx_hidden, ctx_positions, ctx_cache_loc, **_):
    """Reference: per head K then V, zero-padded, written to each committed slot."""
    for buf, layer in zip(bufs, model.layers):
        k, v = layer.self_attn.project_context_kv_rotated(ctx_positions, ctx_hidden)
        kv = torch.stack([k, F.pad(v, (0, K_DIM - V_DIM))], dim=2)
        rows = F.pad(kv, (0, buf.shape[-1] - K_DIM))[ctx_cache_loc != 0]
        buf.view(-1, *buf.shape[2:])[ctx_cache_loc[ctx_cache_loc != 0]] = rows


class TestDflashMlaDraftKvVerifyWrite(CustomTestCase):
    @classmethod
    @mock.patch.object(base, "_is_cpu", True)  # native rope on any CPU runner
    @mock.patch.object(rope_variant, "get_device", lambda: "cpu")  # not "tpu"
    def setUpClass(cls):
        publish(ServerArgs(model_path="dummy"), role="test")
        torch.manual_seed(0)
        rope = get_rope(ROPE, ROPE, 131072, 50000, False, YARN, BF16)  # not neox
        layers = [SimpleNamespace(self_attn=_Attn(rope)) for _ in range(LAYERS)]
        cls.model = SimpleNamespace(layers=layers)
        cls.model.prepare_context_hidden_for_kv = lambda layer, hidden: hidden
        cls.pool = TpuFusedMHATokenToKVPool(
            PAGES * PAGE, PAGE, BF16, HEADS, K_DIM, LAYERS, "cpu", False, V_DIM
        )

    @torch.no_grad()
    @mock.patch("sglang_tpu.kv_fused_rope_write.fused_rope_write_kv", _interpret_write)
    def test_verify_writes_only_committed_rows(self):
        for bs in (1, 5, 16):
            kw = _verify_inputs(bs)
            # Random bytes, so a stray write shows; the reference starts from a copy.
            want = [b.copy_(torch.randn(b.shape)).clone() for b in self.pool.kv_buffer]
            dflash_write_draft_kv(draft_model=self.model, kv_pool=self.pool, **kw)
            _scatter_committed(self.model, want, **kw)
            # [layer, page, row] off the reference: committed, stray or slot 0.
            bad = (torch.stack(self.pool.kv_buffer) != torch.stack(want)).flatten(3)
            self.assertEqual(bad.any(-1).nonzero().tolist(), [], f"bs={bs}")


if __name__ == "__main__":
    unittest.main()
