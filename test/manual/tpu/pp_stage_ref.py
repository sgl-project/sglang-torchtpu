# SPDX-License-Identifier: Apache-2.0
"""CPU reference of one layer of the Muse Spark PP-stage prefill program (prefill/pp).

Independent of the program: plain torch ops at f32 on the bench's CPU copies of the weights,
written from the layer's definition (the layer of prefill/spep with one device), with the
rounding points the program documents (e4m3 rows with a row scale in front of every dense
matmul, bf16 streams between blocks, e4m3 K/V). It does not model the kernels' internal
roundings (the attention tile's bf16 scores and fp8 Q^T, gmm_v2's per-row e4m3 requant of its
input), which is what the tolerances of the check allow for; an indexing or layout mistake
moves a row by O(10%) or more.

e4m3 is encoded and decoded here from the format's definition, so the reference does not
depend on a torch build that casts float8_e4m3fn on the CPU.
"""

import math

import torch

_E2M1 = torch.tensor(
    [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
    dtype=torch.float32,
)


def _e4m3_table() -> torch.Tensor:
    """Value of every e4m3fn byte (0x7F / 0xFF are NaN): sign, 4-bit exponent (bias 7),
    3-bit mantissa; exponent 0 is subnormal."""
    out = torch.zeros(256, dtype=torch.float64)
    for b in range(256):
        sign = -1.0 if b & 0x80 else 1.0
        e, m = (b >> 3) & 0xF, b & 7
        if e == 0:
            v = m / 8.0 * 2.0**-6
        elif e == 15 and m == 7:
            v = float("nan")
        else:
            v = (1.0 + m / 8.0) * 2.0 ** (e - 7)
        out[b] = sign * v
    return out


E4M3 = _e4m3_table()
_POS = torch.sort(E4M3[:127].float()).values  # the 127 non-negative finite values, ascending


def e4m3_decode(raw: torch.Tensor) -> torch.Tensor:
    """uint8 bytes -> f32 values."""
    return E4M3.float()[raw.long()]


def e4m3_round(x: torch.Tensor) -> torch.Tensor:
    """f32 -> the nearest e4m3 value as f32 (saturating at 448; a tie goes to the lower
    magnitude, which differs from round-to-even on a set of measure zero)."""
    a = x.abs().clamp(max=448.0)
    hi = torch.searchsorted(_POS, a.contiguous()).clamp(max=_POS.numel() - 1)
    lo = (hi - 1).clamp(min=0)
    pick = torch.where((_POS[hi] - a) < (a - _POS[lo]), _POS[hi], _POS[lo])
    return torch.sign(x) * pick


def bf(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


def rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def fp8_rows(x: torch.Tensor):
    """f32 rows -> (rows rounded to e4m3 as f32, [n, 1] row scales)."""
    s = x.abs().amax(1, keepdim=True).clamp(min=1e-30) / 448.0
    return e4m3_round(x / s), s


def deq_fp4_words(words: torch.Tensor) -> torch.Tensor:
    """int32 words [K / 8, N] of 8 e2m1 codes along K (low nibble first) -> f32 [K, N]."""
    shifts = torch.arange(0, 32, 4, dtype=torch.int32)[None, :, None]
    codes = (words[:, None, :] >> shifts) & 0xF
    kw, _, n = codes.shape
    return _E2M1[codes.long()].reshape(kw * 8, n)


class Geometry:
    """The constants of the bench module the reference reads."""

    def __init__(self, mod):
        for name in (
            "HIDDEN HEAD_DIM Q_HEADS KV_HEADS N_EXPERTS TOP_K EXPERT_HIDDEN INTER RMS_EPS "
            "POST_EPS SCALE_QUERY_BY ATTN_SCALE ROUTER_MULT ROUTE_SCALE ROUTER_EPS WINDOW "
            "PAGE QBLOCK"
        ).split():
            setattr(self, name, getattr(mod, name))


class LayerRef:
    """One layer on CPU copies of the bench's tensors.

    weights: [rope, final_norm, smalls, wqkvg, wo, wpool, wrouter, wunpool] (fp8 slabs as
    their torch tensors); experts: (w13 words, s13, w2 words, s2) of the layer; SMALL: the
    row index of every small.
    """

    def __init__(self, g: Geometry, small_index: dict, weights: list, l: int, experts):
        self.g, self.l = g, l
        rope, _, smalls, wqkvg, wo, wpool, wrouter, wunpool = weights
        self.rope = rope.float()
        self.sm = smalls[l].float()
        self.idx = small_index
        dec = lambda w: e4m3_decode(w.view(torch.uint8))
        self.wqkvg, self.wo = dec(wqkvg[l]), dec(wo[l])
        self.wpool, self.wunpool = dec(wpool[l]), dec(wunpool[l])
        self.wrouter = wrouter[l].float()
        w13, s13, w2, s2 = experts
        # the bench repeats one expert's words over the experts; the scales differ per expert
        self.c13, self.c2 = deq_fp4_words(w13[0]), deq_fp4_words(w2[0])
        self.s13 = s13.float().squeeze(2)  # [E, K / QBLOCK, N]
        self.s2 = s2.float().squeeze(2)

    def row(self, name: str, n: int) -> torch.Tensor:
        return self.sm[self.idx[name], :n][None]

    def dense(self, x, w, name: str, n: int):
        x8, xs = fp8_rows(x)
        return (x8 @ w) * xs * self.row(name + "_s", n)

    def heads_rms(self, x, heads: int, gain: float = 1.0):
        g = self.g
        y = rms(x.reshape(x.shape[0], heads, g.HEAD_DIM), g.RMS_EPS) * gain
        return y.reshape(x.shape[0], heads * g.HEAD_DIM)

    def rope_rot(self, x, heads: int, pos):
        """Interleaved rotary: pairs (2i, 2i + 1) of every head."""
        hd = self.g.HEAD_DIM
        tab = self.rope[pos.long()]
        c = tab[:, :hd].repeat(1, heads)
        s = tab[:, hd:].repeat(1, heads)
        xp = x.reshape(x.shape[0], -1, 2)
        partner = torch.stack([-xp[..., 1], xp[..., 0]], dim=-1).reshape(x.shape)
        return x * c + partner * s

    def pool_keys(self, pool_raw: torch.Tensor, table: torch.Tensor, kpos: torch.Tensor):
        """(K, V) [n, kv_heads, head_dim] f32 of cached positions kpos from a pool
        [pages, 2 * kv_heads (K_h0, V_h0, K_h1, ...), head_dim / 4, 4, page] of e4m3 bytes."""
        g = self.g
        page = table[(kpos // g.PAGE).long()].long()
        rows = pool_raw[page, :, :, :, (kpos % g.PAGE).long()]  # [n, 2 Hkv, hd / 4, 4]
        v = e4m3_decode(rows).reshape(kpos.numel(), g.KV_HEADS, 2, g.HEAD_DIM)
        return v[:, :, 0], v[:, :, 1]

    def attention(self, q, k_new, v_new, pool_raw, table, pos, is_global: bool):
        """o [T, q_dim] f32: causal attention of the chunk's rows over the cached context
        (a window of WINDOW keys on window layers) and the chunk itself."""
        g = self.g
        T, hd = q.shape[0], g.HEAD_DIM
        grp = g.Q_HEADS // g.KV_HEADS
        p_lo = int(pos[0])
        first = 0 if is_global else max(p_lo - g.WINDOW + 1, 0)
        kpos = torch.arange(first, p_lo)
        ck, cv = self.pool_keys(pool_raw, table, kpos)
        keys = torch.cat([ck, k_new.reshape(T, g.KV_HEADS, hd)])
        vals = torch.cat([cv, v_new.reshape(T, g.KV_HEADS, hd)])
        allpos = torch.cat([kpos, pos.long()])
        live = allpos[None, :] <= pos.long()[:, None]
        if not is_global:
            live &= pos.long()[:, None] - allpos[None, :] < g.WINDOW
        qs = q.reshape(T, g.KV_HEADS, grp, hd)
        out = torch.empty(T, g.KV_HEADS, grp, hd)
        for h in range(g.KV_HEADS):
            sc = torch.einsum("tgd,nd->tgn", qs[:, h], keys[:, h]) * g.ATTN_SCALE
            sc = sc.masked_fill(~live[:, None, :], -math.inf)
            pr = torch.softmax(sc, dim=-1)
            out[:, h] = torch.einsum("tgn,nd->tgd", pr, vals[:, h])
        return out.reshape(T, g.Q_HEADS * hd)

    def route(self, ffn):
        """(ids [T, K], weights [T, K], near-tie rows): top-k of the biased sigmoid scores,
        higher first, ties to the lower id. A row is a near tie when its k-th and (k+1)-th
        biased scores are closer than 1e-3: the device may pick the other expert."""
        g = self.g
        sc = torch.sigmoid((bf(ffn) @ self.wrouter) * g.ROUTER_MULT)
        biased = sc + self.row("expert_bias", g.N_EXPERTS)
        top = torch.sort(biased, dim=1, descending=True, stable=True)
        ids = top.indices[:, : g.TOP_K]
        tie = (top.values[:, g.TOP_K - 1] - top.values[:, g.TOP_K]) < 1e-3
        w = torch.gather(sc, 1, ids)
        return ids, w / (w.sum(1, keepdim=True) + g.ROUTER_EPS) * g.ROUTE_SCALE, tie

    def _gmm(self, x, codes, scale, expert):
        """Rows x [P, K] each on its expert's weights codes [K, N] * scale[expert, K block]."""
        qb = self.g.QBLOCK
        out = torch.zeros(x.shape[0], codes.shape[1])
        for b in range(codes.shape[0] // qb):
            out += (x[:, b * qb : (b + 1) * qb] @ codes[b * qb : (b + 1) * qb]) * scale[
                expert, b
            ]
        return out

    # The program's expert matmuls take e4m3 rows with a row scale (gmm_v2 with
    # maybe_quantize_lhs and lhs_scale_per_row): the reference rounds both inputs the same way.
    # False: the unrounded inputs, to see how much of the difference this rounding is.
    quantize_expert_inputs = True

    def _q(self, x):
        if not self.quantize_expert_inputs:
            return x
        x8, xs = fp8_rows(x)
        return x8 * xs

    def experts(self, xe, ids):
        """y [T, K, He] bf16-rounded: silu(x @ gate) * (x @ up) @ w2 per (row, slot)."""
        g = self.g
        T = xe.shape[0]
        flat = ids.reshape(-1)
        x = xe[torch.arange(T).repeat_interleave(g.TOP_K)]
        gu = bf(self._gmm(self._q(x), self.c13, self.s13, flat))
        gate, up = gu[:, : g.INTER], gu[:, g.INTER :]
        h = bf(gate * torch.sigmoid(gate) * up)
        return bf(self._gmm(self._q(h), self.c2, self.s2, flat)).reshape(
            T, g.TOP_K, g.EXPERT_HIDDEN
        )

    def forward(self, stream, pos, pool_raw, table, is_global: bool) -> dict:
        """stream [T, H] f32 -> the layer's outputs and intermediates."""
        g = self.g
        H, He = g.HIDDEN, g.EXPERT_HIDDEN
        qd, kvd = g.Q_HEADS * g.HEAD_DIM, g.KV_HEADS * g.HEAD_DIM
        qkvg = self.dense(
            rms(stream, g.RMS_EPS) * self.row("pre_attn_w", H), self.wqkvg, "wqkvg", 2 * qd + 2 * kvd
        )
        q = self.heads_rms(qkvg[:, :qd], g.Q_HEADS, g.SCALE_QUERY_BY)
        k = self.heads_rms(qkvg[:, qd : qd + kvd], g.KV_HEADS)
        if not is_global:
            q = self.rope_rot(q, g.Q_HEADS, pos)
            k = self.rope_rot(k, g.KV_HEADS, pos)
        v = qkvg[:, qd + kvd : qd + 2 * kvd]
        gate = bf(qkvg[:, qd + 2 * kvd :])
        k8, v8 = e4m3_round(bf(k)), e4m3_round(bf(v))
        o = self.attention(bf(q), k8, v8, pool_raw, table, pos, is_global)
        attn = self.heads_rms(o, g.Q_HEADS)
        delta = self.dense(torch.sigmoid(gate) * attn, self.wo, "wo", H)
        stream = self.row("attn_alpha", H) * stream + self.row("attn_beta", H) * bf(
            rms(delta, g.POST_EPS)
        )
        mid = stream
        ffn = rms(stream, g.RMS_EPS) * self.row("pre_ffn_w", H)
        ids, tw, tie = self.route(ffn)
        pooled = self.dense(ffn, self.wpool, "wpool", He)
        xe8, xs = fp8_rows(rms(pooled, g.RMS_EPS) * self.row("pre_expert_w", He))
        y = self.experts(bf(xe8 * xs), ids)
        ynorm = rms(y * self.row("post_expert_w", He)[0], g.POST_EPS)
        u = (ynorm * tw[:, :, None]).sum(1)
        f = bf(self.dense(u, self.wunpool, "wunpool", H))
        out = self.row("ffn_alpha", H) * stream + self.row("ffn_beta", H) * bf(
            rms(f * self.row("post_ffn_w", H), g.POST_EPS)
        )
        return {
            "out": out,
            "after_attn": mid,
            "k_new": k8.reshape(-1, g.KV_HEADS, g.HEAD_DIM),
            "v_new": v8.reshape(-1, g.KV_HEADS, g.HEAD_DIM),
            "ids": ids,
            "tie": tie,
        }


def rel_errors(dev: torch.Tensor, ref: torch.Tensor, skip_rows: torch.Tensor | None = None):
    """(relative RMS, largest per-row relative error), both over the kept rows."""
    d, r = dev.float().reshape(dev.shape[0], -1), ref.float().reshape(ref.shape[0], -1)
    if skip_rows is not None:
        d, r = d[~skip_rows], r[~skip_rows]
    if not d.numel():
        return 0.0, 0.0
    rel_rms = float((d - r).norm() / r.norm().clamp(min=1e-30))
    row = (d - r).norm(dim=1) / r.norm(dim=1).clamp(min=1e-30)
    return rel_rms, float(row.max())


def row_errors(dev: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Per-row relative error."""
    d, r = dev.float().reshape(dev.shape[0], -1), ref.float().reshape(ref.shape[0], -1)
    return (d - r).norm(dim=1) / r.norm(dim=1).clamp(min=1e-30)
