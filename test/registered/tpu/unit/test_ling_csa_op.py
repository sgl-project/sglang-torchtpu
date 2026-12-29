# SPDX-License-Identifier: Apache-2.0
"""The Ling CSA serving custom op must update the caches it is given, eager and compiled.

Pooling numerics are checked in the JAX math/parity tests; this guards the
TorchTPU custom op boundary: the raw and pooled caches are donated and aliased
(so a lost alias would leave the caller's tensors stale), signed 3D M-RoPE
anchors in pooled padding bytes [-12:] survive chunk boundaries and speculative
double-closes, ``torch.compile(backend="tpu", fullgraph=True, dynamic=False)``
matches eager bit-for-bit, and the TP row-split path matches the unsplit path.
"""

import os
import unittest

# TorchTPU owns the device; JAX exports the custom call on the CPU.
os.environ["JAX_PLATFORMS"] = "cpu"

import numpy as np
import torch
import torch_tpu  # noqa: F401

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.dsa_indexer_tpu import build_ling_csa_topk_op

register_tpu_ci(est_time=60, suite="stage-a-test-tpu-unit", chips=1)

_FILL = 173
_TOKENS = 32
_HEADS = 32
_DIM = 128
_KPOOL = 4
_TOPK = 64
_OUT_WIDTH = 128
_NORM_EPS = 1e-6
_WEIGHT_SCALE = (_HEADS**-0.5) * (_DIM**-0.5)


def _make_inv_freq() -> torch.Tensor:
    exponents = torch.arange(0, 64, 2, dtype=torch.float32)
    return (1.0 / (20_000_000.0 ** (exponents / 64.0))).to("tpu")


class TestLingCSAServingOp(CustomTestCase):
    def test_eager_and_compiled_update_the_original_caches(self):
        op = build_ling_csa_topk_op()
        pages = torch.tensor([1, 3, 5, 7, 2, 4, 6, 8], dtype=torch.int32, device="tpu")
        inv_freq = _make_inv_freq()
        torch.manual_seed(0)
        ape = (torch.randn(_KPOOL, _DIM, dtype=torch.float32) * 0.2).to("tpu")
        norm_w = (1.0 + 0.1 * torch.randn(_DIM, dtype=torch.float32)).to("tpu")
        norm_b = (0.05 * torch.randn(_DIM, dtype=torch.float32)).to("tpu")

        def run(*args):
            return op(*args)

        compiled = torch.compile(run, backend="tpu", fullgraph=True, dynamic=False)
        results = []
        # Ragged prefill (ends mid-pool at 15, 7), DSpark-style verify feeding 6
        # tokens (15..20) which provisionally closes req 0's block 4 (16..19) then
        # accepts only 2 (lens=17 -> block 4 reopened), then a second verify step
        # feeding 6 tokens (17..22) which closes block 4 AGAIN.
        plan = (
            ((15, 7), (15, 7), 1, _TOKENS, [0, 0, 2]),
            ((6, 6), (2, 6), 6, 6, [2, 2, 2]),
            ((6, 6), (6, 1), 6, 6, [2, 2, 2]),
            ((1, 1), (1, 1), 1, 1, [2, 2, 2]),
        )
        for call in (run, compiled):
            raw = torch.zeros(9, 128, 256, dtype=torch.bfloat16, device="tpu")
            pooled = torch.full((9, 8, 4, 256), _FILL, dtype=torch.uint8, device="tpu")
            lens = [0, 0]
            outputs = []
            for step, (new, keep, decode_width, bound, dist) in enumerate(plan):
                after = [lens[r] + new[r] for r in range(2)]
                n_tok = sum(new)
                key = torch.zeros(_TOKENS, _DIM, dtype=torch.bfloat16)
                key[:n_tok] = step + 1
                pos = torch.zeros(3, _TOKENS, dtype=torch.int32)
                t_off = 0
                for r in range(2):
                    for i in range(new[r]):
                        p = lens[r] + i
                        pos[0, t_off + i] = 1_048_500 + r * 10 + p
                        pos[1, t_off + i] = -513 + p
                        pos[2, t_off + i] = 617 - p
                    t_off += new[r]
                kv_lens = torch.tensor(after, dtype=torch.int32, device="tpu")
                out = call(
                    torch.ones(
                        _TOKENS, _HEADS, _DIM, dtype=torch.bfloat16, device="tpu"
                    ),
                    key.to("tpu"),
                    torch.zeros(_TOKENS, _DIM, dtype=torch.bfloat16, device="tpu"),
                    torch.ones(_TOKENS, _HEADS, dtype=torch.float32, device="tpu"),
                    ape,
                    norm_w,
                    norm_b,
                    inv_freq,
                    pos.to("tpu"),
                    raw,
                    pooled,
                    kv_lens,
                    pages,
                    torch.tensor([0, new[0], n_tok], dtype=torch.int32, device="tpu"),
                    torch.tensor(dist, dtype=torch.int32, device="tpu"),
                    torch.zeros(2, dtype=torch.int32, device="tpu"),
                    kv_lens,  # unused when row_count == 0
                    _NORM_EPS,
                    _WEIGHT_SCALE,
                    _TOPK,
                    _KPOOL,
                    _OUT_WIDTH,
                    decode_width,
                    bound,
                    0,  # raw_ring_pages_cnt
                    0,  # row_count (unsplit)
                )
                torch.accelerator.synchronize()
                raw_cpu, pooled_cpu = raw.cpu(), pooled.cpu()
                for r in range(2):
                    for p in range(lens[r], after[r]):
                        page = int(pages[r * 4 + p // 128])
                        self.assertEqual(float(raw_cpu[page, p % 128, 0]), step + 1)
                        if p % _KPOOL == _KPOOL - 1:
                            pool = p // _KPOOL % 32
                            record = pooled_cpu[page, pool // 4, pool % 4]
                            self.assertFalse(torch.all(record[:-12] == _FILL))
                # Req 0 block 3 began at p=12 in step 0 with anchor (1048512, -501, 605).
                # Closing it in step 1 must preserve those 12 anchor bytes.
                anchor_b3 = np.frombuffer(
                    pooled_cpu[1, 0, 3, -12:].numpy().tobytes(), dtype=np.int32
                ).tolist()
                self.assertEqual(anchor_b3, [1_048_512, -501, 605])
                # Req 0 block 4 began at p=16 in step 1 (accepted, keep=2 -> len=17),
                # provisionally closed in step 1, and re-closed in step 2. Its anchor
                # (1048516, -497, 601) must survive the double-close.
                if step >= 1:
                    anchor_b4 = np.frombuffer(
                        pooled_cpu[1, 1, 0, -12:].numpy().tobytes(), dtype=np.int32
                    ).tolist()
                    self.assertEqual(anchor_b4, [1_048_516, -497, 601])
                outputs.append((out.cpu(), raw_cpu, pooled_cpu))
                lens = [lens[r] + keep[r] for r in range(2)]
            results.append(outputs)
        for eager, compiled_out in zip(*results):
            for a, b in zip(eager, compiled_out):
                torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_row_split_output_matches_unsplit_blocks_and_oracle_sparse(self):
        """128 tokens (32 closed blocks) vs topk=64 (16-block budget) forces genuine
        sparse selection. Checks unsplit vs an independent FP32 Torch oracle (with
        tail + padding) and checks TP row-split (row_count=8, 16) matches unsplit."""
        op = build_ling_csa_topk_op()
        inv_freq_cpu = 1.0 / (
            20_000_000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0)
        )
        inv_freq = inv_freq_cpu.to("tpu")
        n_tok = 128
        torch.manual_seed(7)
        q_cpu = torch.randn(n_tok, _HEADS, _DIM, dtype=torch.bfloat16)
        k_cpu = torch.randn(n_tok, _DIM, dtype=torch.bfloat16)
        g_cpu = torch.randn(n_tok, _DIM, dtype=torch.bfloat16)
        hw_cpu = torch.randn(n_tok, _HEADS, dtype=torch.float32) * 0.5
        ape_cpu = torch.randn(_KPOOL, _DIM, dtype=torch.float32) * 0.2
        nw_cpu = 1.0 + 0.1 * torch.randn(_DIM, dtype=torch.float32)
        nb_cpu = 0.05 * torch.randn(_DIM, dtype=torch.float32)
        pos_cpu = torch.stack(
            [
                torch.arange(1000, 1000 + n_tok, dtype=torch.int32),
                torch.randint(-300, 300, (n_tok,), dtype=torch.int32),
                torch.randint(-300, 300, (n_tok,), dtype=torch.int32),
            ],
            dim=0,
        )
        q, k, g, hw = (
            q_cpu.to("tpu"),
            k_cpu.to("tpu"),
            g_cpu.to("tpu"),
            hw_cpu.to("tpu"),
        )
        ape, nw, nb, pos = (
            ape_cpu.to("tpu"),
            nw_cpu.to("tpu"),
            nb_cpu.to("tpu"),
            pos_cpu.to("tpu"),
        )
        pages = torch.tensor([1, 2], dtype=torch.int32, device="tpu")
        kv_lens = torch.tensor([n_tok], dtype=torch.int32, device="tpu")
        cu_q = torch.tensor([0, n_tok], dtype=torch.int32, device="tpu")
        dist = torch.tensor([0, 0, 1], dtype=torch.int32, device="tpu")
        raw_base = torch.zeros(1, dtype=torch.int32, device="tpu")

        raw_u = torch.zeros(3, 128, 256, dtype=torch.bfloat16, device="tpu")
        pool_u = torch.zeros(3, 8, 4, 256, dtype=torch.uint8, device="tpu")
        full = op(
            q,
            k,
            g,
            hw,
            ape,
            nw,
            nb,
            inv_freq,
            pos,
            raw_u,
            pool_u,
            kv_lens,
            pages,
            cu_q,
            dist,
            raw_base,
            kv_lens,
            _NORM_EPS,
            _WEIGHT_SCALE,
            _TOPK,
            _KPOOL,
            _OUT_WIDTH,
            1,
            n_tok,
            0,
            0,
        ).cpu()

        # Independent FP32 Torch oracle (pool -> LayerNorm -> M-RoPE -> Hadamard -> UE8M0 -> score).
        had = torch.ones(1, 1, dtype=torch.float32)
        while had.shape[0] < _DIM:
            had = torch.cat([torch.cat([had, had], 1), torch.cat([had, -had], 1)], 0)
        had = had * (_DIM**-0.5)
        f_idx = torch.arange(32)
        axes = torch.where(f_idx < 24, 1 + f_idx % 2, 0)

        def _rot(x, p3):
            ang = p3[axes].T.float() * inv_freq_cpu
            ang = ang.view((x.shape[0],) + (1,) * (x.ndim - 2) + (32,))
            c, s = ang.cos(), ang.sin()
            xf = x.float()
            a, b = xf[..., :64:2], xf[..., 1:64:2]
            return torch.cat(
                [a * c - b * s, b * c + a * s, xf[..., 64:]], -1
            ).bfloat16()

        def _ue8m0(x):
            xf = x.float()
            amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
            scale = torch.exp2(torch.ceil(torch.log2(amax.double() / 448.0))).float()
            q8 = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
            return q8, scale

        kb = k_cpu.float().view(32, _KPOOL, _DIM)
        gb = g_cpu.float().view(32, _KPOOL, _DIM) + ape_cpu.unsqueeze(0)
        pooled = (kb * torch.softmax(gb, dim=1)).sum(dim=1).bfloat16()
        normed = torch.nn.functional.layer_norm(
            pooled.float(), (_DIM,), nw_cpu, nb_cpu, _NORM_EPS
        ).bfloat16()
        k_rot = _rot(normed, pos_cpu[:, ::_KPOOL])
        k8, ks = _ue8m0((k_rot.float() @ had).bfloat16())
        q_rot = _rot(q_cpu, pos_cpu)
        q8, qs = _ue8m0((q_rot.float() @ had).bfloat16())
        ww = hw_cpu * qs.squeeze(-1) * _WEIGHT_SCALE
        # Check sparse rows (p >= 67 has >= 17 closed blocks > 16 budget)
        budget = _TOPK // _KPOOL
        for p in (67, 68, 70, 99, 125, 127):
            nc, tail_len = divmod(p + 1, _KPOOL)
            row = full[p]
            n_valid = budget * _KPOOL + tail_len
            self.assertEqual(int((row >= 0).sum()), n_valid, f"row {p}")
            self.assertTrue(torch.all(row[n_valid:] == -1), f"row {p} pad")
            want_tail = list(range(nc * _KPOOL, nc * _KPOOL + tail_len))
            self.assertEqual(
                sorted(row[budget * _KPOOL : n_valid].tolist()),
                want_tail,
                f"row {p} tail",
            )
            groups = row[: budget * _KPOOL].view(budget, _KPOOL)
            self.assertTrue(torch.all(groups[:, 0] % _KPOOL == 0), f"row {p} unaligned")
            self.assertTrue(
                torch.all(groups == groups[:, :1] + torch.arange(_KPOOL)),
                f"row {p} non-contiguous block",
            )
            picked = (groups[:, 0] // _KPOOL).tolist()
            self.assertEqual(len(set(picked)), budget, f"row {p} dup")
            self.assertTrue(all(0 <= b < nc for b in picked), f"row {p} oob")
            dots = torch.relu(q8[p] @ k8[:nc].T)
            terms = ww[p].unsqueeze(-1) * dots * ks[:nc, 0].unsqueeze(0)
            scores = terms.sum(dim=0)
            mags = terms.abs().sum(dim=0)
            kth = float(scores.sort(descending=True).values[budget - 1])
            tol = 1e-2 * max(float(mags.max()), 1e-6)
            self.assertGreaterEqual(float(scores[picked].min()), kth - tol, f"row {p}")

        # Verify TP row-split (row_count=8 and 64) matches unsplit on sparse rows.
        for row_count in (8, 64):
            with self.subTest(row_count=row_count):
                slices = []
                for start in range(0, n_tok, row_count):
                    raw_s = torch.zeros(3, 128, 256, dtype=torch.bfloat16, device="tpu")
                    pool_s = torch.zeros(3, 8, 4, 256, dtype=torch.uint8, device="tpu")
                    part = op(
                        q,
                        k,
                        g,
                        hw,
                        ape,
                        nw,
                        nb,
                        inv_freq,
                        pos,
                        raw_s,
                        pool_s,
                        kv_lens,
                        pages,
                        cu_q,
                        dist,
                        raw_base,
                        torch.tensor([start], dtype=torch.int32, device="tpu"),
                        _NORM_EPS,
                        _WEIGHT_SCALE,
                        _TOPK,
                        _KPOOL,
                        _OUT_WIDTH,
                        1,
                        n_tok,
                        0,
                        row_count,
                    ).cpu()
                    self.assertEqual(tuple(part.shape), (row_count, budget))
                    slices.append(part)
                torch.testing.assert_close(pool_s.cpu(), pool_u.cpu(), rtol=0, atol=0)
                stitched = torch.cat(slices, dim=0)
                for p in (0, 3, 67, 68, 99, 127):
                    n_pick = min((p + 1) // _KPOOL, budget)
                    expected_blocks = sorted(
                        full[p, : n_pick * _KPOOL : _KPOOL].tolist()
                    )
                    got_blocks = sorted(
                        (stitched[p, stitched[p] >= 0] * _KPOOL).tolist()
                    )
                    self.assertEqual(
                        got_blocks, expected_blocks, f"rc={row_count} row {p}"
                    )

    def test_dma_writer_zero_one_two_three_plus_quads_and_padding_only(self):
        """Exercise _write_quads_kernel pipeline edges: 0, 1, 2, 3, and 5 touched quads."""
        op = build_ling_csa_topk_op()
        inv_freq = _make_inv_freq()
        torch.manual_seed(13)
        pad = 96
        q = torch.randn(pad, _HEADS, _DIM, dtype=torch.bfloat16, device="tpu")
        k = torch.randn(pad, _DIM, dtype=torch.bfloat16, device="tpu")
        g = torch.randn(pad, _DIM, dtype=torch.bfloat16, device="tpu")
        hw = torch.randn(pad, _HEADS, dtype=torch.float32, device="tpu")
        ape = torch.randn(_KPOOL, _DIM, dtype=torch.float32, device="tpu")
        nw = torch.ones(_DIM, dtype=torch.float32, device="tpu")
        nb = torch.zeros(_DIM, dtype=torch.float32, device="tpu")
        pos = (
            torch.arange(pad, dtype=torch.int32)
            .unsqueeze(0)
            .expand(3, -1)
            .contiguous()
            .to("tpu")
        )
        pages = torch.tensor([1, 2], dtype=torch.int32, device="tpu")
        raw_base = torch.zeros(1, dtype=torch.int32, device="tpu")

        # (live_tokens, expected_touched_quads, active_reqs)
        for live, n_quads, n_reqs in (
            (0, 0, 0),
            (1, 1, 1),
            (17, 2, 1),
            (33, 3, 1),
            (65, 5, 1),
        ):
            with self.subTest(live=live, n_quads=n_quads):
                raw = torch.zeros(3, 128, 256, dtype=torch.bfloat16, device="tpu")
                pooled = torch.full(
                    (3, 8, 4, 256), _FILL, dtype=torch.uint8, device="tpu"
                )
                kv_lens = torch.tensor([live], dtype=torch.int32, device="tpu")
                out = op(
                    q,
                    k,
                    g,
                    hw,
                    ape,
                    nw,
                    nb,
                    inv_freq,
                    pos,
                    raw,
                    pooled,
                    kv_lens,
                    pages,
                    torch.tensor([0, live], dtype=torch.int32, device="tpu"),
                    torch.tensor([0, 0, n_reqs], dtype=torch.int32, device="tpu"),
                    raw_base,
                    kv_lens,
                    _NORM_EPS,
                    _WEIGHT_SCALE,
                    _TOPK,
                    _KPOOL,
                    _OUT_WIDTH,
                    1,
                    pad,
                    0,
                    0,
                ).cpu()
                torch.accelerator.synchronize()
                pooled_cpu = pooled.cpu()
                # Padding-only rows must all be -1.
                self.assertTrue(torch.all(out[live:] == -1))
                # Untouched quads on page 1 and all of page 2 must remain _FILL.
                for qi in range(n_quads, 8):
                    self.assertTrue(torch.all(pooled_cpu[1, qi] == _FILL), f"quad {qi}")
                self.assertTrue(torch.all(pooled_cpu[2] == _FILL))
                for qi in range(n_quads):
                    self.assertFalse(
                        torch.all(pooled_cpu[1, qi] == _FILL), f"quad {qi}"
                    )

    def test_exact_tie_2053_and_clear_ranking(self):
        """Real 2048 budget: zero head weights at 2053 visible tokens must emit
        ascending blocks 0..2047, tail [2052], then -1 padding to 2176; also
        checks a strictly separated ranking with zero tolerance."""
        op = build_ling_csa_topk_op()
        inv_freq = _make_inv_freq()
        visible = 2053  # 513 closed blocks + 1 tail token (2052)
        pad = 2560
        pages_cnt = (visible + 127) // 128
        raw = torch.zeros(pages_cnt + 1, 128, 256, dtype=torch.bfloat16, device="tpu")
        pooled = torch.zeros(pages_cnt + 1, 8, 4, 256, dtype=torch.uint8, device="tpu")
        q = torch.ones(pad, _HEADS, _DIM, dtype=torch.bfloat16, device="tpu")
        k = torch.ones(pad, _DIM, dtype=torch.bfloat16, device="tpu")
        g = torch.zeros(pad, _DIM, dtype=torch.bfloat16, device="tpu")
        hw = torch.zeros(pad, _HEADS, dtype=torch.float32, device="tpu")
        ape = torch.zeros(_KPOOL, _DIM, dtype=torch.float32, device="tpu")
        nw = torch.ones(_DIM, dtype=torch.float32, device="tpu")
        nb = torch.zeros(_DIM, dtype=torch.float32, device="tpu")
        pos = (
            torch.arange(pad, dtype=torch.int32)
            .unsqueeze(0)
            .expand(3, -1)
            .contiguous()
            .to("tpu")
        )
        pages = torch.arange(1, pages_cnt + 1, dtype=torch.int32, device="tpu")
        kv_lens = torch.tensor([visible], dtype=torch.int32, device="tpu")
        out = op(
            q,
            k,
            g,
            hw,
            ape,
            nw,
            nb,
            inv_freq,
            pos,
            raw,
            pooled,
            kv_lens,
            pages,
            torch.tensor([0, visible], dtype=torch.int32, device="tpu"),
            torch.tensor([0, 0, 1], dtype=torch.int32, device="tpu"),
            torch.zeros(1, dtype=torch.int32, device="tpu"),
            kv_lens,
            _NORM_EPS,
            _WEIGHT_SCALE,
            2048,
            _KPOOL,
            2176,
            1,
            pad,
            0,
            0,
        ).cpu()
        torch.accelerator.synchronize()
        last = out[visible - 1].tolist()
        self.assertEqual(last[:2048], list(range(2048)))
        self.assertEqual(last[2048], 2052)
        self.assertEqual(last[2049:], [-1] * (2176 - 2049))
        self.assertTrue(torch.all(out[visible:] == -1))

        # Strictly separated ranking: 24 closed blocks (96 tokens) + 1 tail (96),
        # budget 64 (16 blocks). Unrotated channels 64/65 are zero-mean so
        # LayerNorm preserves +val/-val sign; blocks 8..23 strictly win.
        n_tok = 97
        k_sep = torch.zeros(128, _DIM, dtype=torch.bfloat16)
        for b in range(24):
            val = 1.0 if b >= 8 else -1.0
            k_sep[b * 4 : b * 4 + 4, 64] = val
            k_sep[b * 4 : b * 4 + 4, 65] = -val
        q_sep = torch.zeros(128, _HEADS, _DIM, dtype=torch.bfloat16)
        q_sep[:, :, 64] = 1.0
        q_sep[:, :, 65] = -1.0
        hw_sep = torch.ones(128, _HEADS, dtype=torch.float32)
        raw_s = torch.zeros(3, 128, 256, dtype=torch.bfloat16, device="tpu")
        pool_s = torch.zeros(3, 8, 4, 256, dtype=torch.uint8, device="tpu")
        pos_s = torch.zeros(3, 128, dtype=torch.int32, device="tpu")
        kv_s = torch.tensor([n_tok], dtype=torch.int32, device="tpu")
        out_s = op(
            q_sep.to("tpu"),
            k_sep.to("tpu"),
            torch.zeros(128, _DIM, dtype=torch.bfloat16, device="tpu"),
            hw_sep.to("tpu"),
            ape,
            nw,
            nb,
            inv_freq,
            pos_s,
            raw_s,
            pool_s,
            kv_s,
            torch.tensor([1, 2], dtype=torch.int32, device="tpu"),
            torch.tensor([0, n_tok], dtype=torch.int32, device="tpu"),
            torch.tensor([0, 0, 1], dtype=torch.int32, device="tpu"),
            torch.zeros(1, dtype=torch.int32, device="tpu"),
            kv_s,
            _NORM_EPS,
            _WEIGHT_SCALE,
            64,
            _KPOOL,
            128,
            1,
            128,
            0,
            0,
        ).cpu()
        torch.accelerator.synchronize()
        row = out_s[n_tok - 1]
        picked_groups = row[:64].view(16, 4)
        self.assertTrue(
            torch.all(picked_groups == picked_groups[:, :1] + torch.arange(4))
        )
        self.assertEqual(
            sorted((picked_groups[:, 0] // 4).tolist()), list(range(8, 24))
        )
        self.assertEqual(int(row[64]), 96)
        self.assertTrue(torch.all(row[65:] == -1))


if __name__ == "__main__":
    unittest.main()
