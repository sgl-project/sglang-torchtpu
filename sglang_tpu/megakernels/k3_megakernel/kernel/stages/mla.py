# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3 MLA (absorbed, NoPE, output-gated) decode step as an in-kernel stage.

Reads and writes sglang's paged latent cache in place
(TpuFusedMLATokenToKVPool: ``[pages, 64, 2, 640]`` bf16, two tokens per
32-bit word; row = kv_c 512 | k_pe 64 | zeros 64). Rounding follows sglang's
TPU path (forward_mla absorbed + mla_ragged_paged_attention_v2 decode):
bf16 stage outputs, scores ``bf16((q_nope.kv_c + q_pe.k_pe) * 192**-0.5)``,
f32 online softmax over 2048-token blocks with ``bf16(p) @ kv_c``. The o_proj
partials are all-reduced in f32 and rounded once.
"""

import jax
import jax.numpy as jnp
import msgspec
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.megakernels.k3_megakernel.config import (
    K3MK_COLLECTIVE_ID,
    Relax,
    Topology,
)
from sglang_tpu.megakernels.k3_megakernel.kernel.collectives import entry_barrier
from sglang_tpu.megakernels.k3_megakernel.kernel.stages.attn_res import rmsnorm
from sglang_tpu.megakernels.k3_megakernel.kernel.stages.common import (
    DN,
    OutProjSpec,
    bf16,
    bind_stream,
    flat,
    phase,
    stream_scratch,
    tree_when,
)

PAGE = 128  # tokens per page (64 rows x 2 packed tokens)
BLOCK_PAGES = 16  # 2048-token softmax blocks, as sglang's tuned decode table
LATENT = 512
ROW = 640
SM_SCALE = 192**-0.5
_NT = (((1,), (1,)), ((), ()))  # A @ B.T
_MASK = float(jnp.finfo(jnp.bfloat16).min)


REPLICATED = 2176  # w1 columns every rank needs: q_a 1536 | kv_c 512 | k_pe 64 | 0 64
# K3.1 DSA layers (``MlaStage(dsa=True)``): two more replicated 128-column blocks for the indexer's
# replicated input projections, so w1 = q_a | kv_c | k_pe | 0 | idx_wk (128) | idx_weights_proj (32) | 0 (96)
# | g_proj. ``W1Split.per`` stays ceil(19 / 8) = 3 blocks per lane at 8 lanes (no extra per-lane stream).
IDX_K = 2176  # indexer key projection wk: [H, 128] -> key (pre-LayerNorm)
IDX_W = 2304  # indexer weights_proj: [H, 32] (head weights, unscaled; padded to 128 columns)
REPLICATED_DSA = 2432
IDX_HEADS, IDX_DIM = 32, 128  # index heads x head dim (wq_b: [32 * 128, 1536])


def replicated_cols(dsa: bool) -> int:
    return REPLICATED_DSA if dsa else REPLICATED


class DsaRefs:
    """Per-layer DSA inputs the stack hands to ``MlaStage.body`` / ``body_rows`` on K3.1 (``dsa=True``).

    idx_caches: the index-key pools, same convention as the latent ``caches`` (per-layer refs
                ``u8[pages, 32, 4, 256]``, or one stacked ``[n_mla, pages, 32, 4, 256]``); ``which`` = MLA index.
                Record per token (native ``index_key_cache_shape``): 128 e4m3 key bytes | 1 UE8M0 scale byte |
                zero padding; token t is at ``[pages[t // 128], (t % 128) // 4, t % 4]``.
    idx_qb    : HBM ref ``[n_mla, 1536, 512]`` (dense dtype) = wq_b rows of index heads 4 * lane .. 4 * lane + 3,
                transposed; layer ``which`` at ``idx_qb.at[which]`` (``idx_qb_s`` its e4m3 column scales or None).
    knorm_w / knorm_b: f32 ``[1, 128]`` values of the key LayerNorm (eps 1e-5).
    The w1 projection ``y`` already holds ``wk x`` (columns ``IDX_K:IDX_K+128``) and ``weights_proj x``
    (``IDX_W:IDX_W+32``, unscaled), every column on every rank."""

    def __init__(self, idx_caches, idx_qb, idx_qb_s, knorm_w, knorm_b):
        self.idx_caches, self.idx_qb, self.idx_qb_s = idx_caches, idx_qb, idx_qb_s
        self.knorm_w, self.knorm_b = knorm_w, knorm_b


class W1Split(msgspec.Struct, frozen=True):
    """The replicated w1 columns split over the lanes of a host: lane ``j`` projects the
    128-column blocks ``[start(j), start(j) + per)`` and the host all-gathers them (one in-host
    round trip, hidden behind the g_proj stream) instead of every rank reading all 2176 columns.
    Each column's dot and K-chunking are unchanged, so the values are bit-identical."""

    lanes: int
    replicated: int = REPLICATED  # REPLICATED_DSA on K3.1 DSA layers

    @property
    def blocks(self) -> int:
        return self.replicated // 128

    @property
    def per(self) -> int:
        return -(-self.blocks // self.lanes)

    @property
    def width(self) -> int:
        return self.per * 128

    def start_block(self, lane):
        """First block of ``lane`` (traced or static); the last lanes overlap so all widths match."""
        return jnp.minimum(self.per * lane, self.blocks - self.per)

    def owners(self) -> list[tuple[int, int]]:
        """(lane, row in that lane's gathered block) of every replicated 128-column block."""
        out = []
        for b in range(self.blocks):
            for j in range(self.lanes):
                s = min(self.per * j, self.blocks - self.per)
                if s <= b < s + self.per:
                    out.append((j, b - s))
                    break
        return out


class SplitW1Projection:
    """``x @ w1`` (all ``replicated + hd`` columns) from this lane's replicated slice ``rep``, the
    in-host gather of the other lanes' slices and this rank's g_proj columns ``gate``."""

    def __init__(self, split: W1Split, rep, gate, gather):
        self.split, self.rep, self.gate, self.gather = split, rep, gate, gather

    def matmul(self, x, *, prefetched) -> jax.Array:
        self.gather.start(
            flat(self.rep.matmul(x, prefetched=prefetched)).astype(self.gather.spec.transport)
        )
        g = self.gate.matmul(x, prefetched=prefetched)
        got = self.gather.finish()[0].astype(
            g.dtype
        )  # [lanes, flat rows, 128]; row r's blocks at r * per + c
        per = self.split.per
        rows = [
            jnp.concatenate(
                [
                    got[j, r * per + c : r * per + c + 1, :]
                    for j, c in self.split.owners()
                ],
                axis=1,
            )
            for r in range(x.shape[0])
        ]
        return jnp.concatenate([jnp.concatenate(rows, axis=0), g], axis=1)


class MlaStage:
    """MLA layer for one decode row on ``topo`` (heads = 96 / world per rank)."""

    def __init__(
        self,
        topo: Topology,
        *,
        hidden: int = 7168,
        heads: int = 96,
        eps: float = 1e-5,
        relax: Relax = Relax(),
        collective_id: int = K3MK_COLLECTIVE_ID,
        repeat: int = 1,
        early_kv: bool = False,
        async_write: bool = False,
        kv_window: bool = False,
        block_pages: int = BLOCK_PAGES,
        rows: int = 1,
        dsa: bool = False,
        dcp_lanes: int = 1,
    ):
        """``dsa``: K3.1 DSA layer weights (w1 carries the indexer's wk / weights_proj blocks, see
        ``REPLICATED_DSA``; the stack also passes ``DsaRefs`` to ``body`` / ``body_rows``).
        ``early_kv`` starts the first KV block's page DMAs before the projections;
        ``async_write`` leaves the new token's cache write in flight (``wait_new`` drains it).
        ``kv_window``: the KV buffer is zeroed once per call (``clear_kv``) and only the last
        fetched page is masked / patched with the new token, in place; the cache write then
        DMAs the patched word row straight from the buffer (see ``attend``)."""
        self.early_kv, self.async_write, self.kv_window = (
            early_kv,
            async_write,
            kv_window,
        )
        # Pages per softmax block (sglang: 16); fewer pages shrink the KV double buffer and change
        # only the online-softmax blocking (f32 reordering).
        assert 16 % block_pages == 0, block_pages
        self.bp = block_pages
        # K3.1 sparse-MLA softmax numerics (as the native mla_sparse kernel): f32 scores (no bf16
        # rounding) and/or f32 probabilities in p @ kv_c. Default: K3 / sglang dense decode numerics.
        self.score_f32 = False
        self.pv_f32 = False
        self.skip_core = (
            False  # benchmark-only: no attention over the cache, no cache write
        )
        self.topo, self.hidden, self.eps, self.collective_id, self.repeat = (
            topo,
            hidden,
            eps,
            collective_id,
            repeat,
        )
        self.relax = relax
        self.rows = rows
        self.dsa = dsa
        self.dcp_lanes = dcp_lanes
        self.dcp_in_host = min(dcp_lanes, topo.lanes)
        self.dcp_hosts = dcp_lanes // self.dcp_in_host
        self.dcp_q_ag = None
        self.dcp_o_a2a = None
        self.dcp_q_host_ag = None
        self.dcp_o_host_a2a = None
        self.lane = 0
        self.rep = replicated_cols(dsa)  # g_proj column offset in w1
        # DSA selection hook (``stages.dsa.DsaStage``): None = dense MLA over every cached token,
        # which is exactly native K3.1 while kv_len <= index_topk (2048). See ``_dsa_select``.
        self.dsa_stage = None
        self.heads = heads // topo.world
        self.hd = self.heads * 128
        self.out = OutProjSpec(topo, self.hd, hidden, relax, rows=rows)
        self.streams = (
            (hidden, self.rep + self.hd),
            (1536, 2 * self.hd),
            self.out.weight_shape,
        )

    def scratch(self):
        shapes = []
        for k, n in self.streams:
            shapes += stream_scratch(k, n, self.relax.dense_dtype)
        shapes += [
            pltpu.VMEM(
                (2, self.bp * PAGE // 2, 2, ROW), jnp.bfloat16
            ),  # KV block double buffer
            pltpu.SemaphoreType.DMA((2, self.bp)),
            pltpu.VMEM(
                (self.word_rows, 2, ROW), jnp.bfloat16
            ),  # word rows holding the new token(s)
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.VMEM(
                (self.heads * self.rows, LATENT), jnp.float32
            ),  # o accumulator, head-major rows
        ]
        return shapes + self.out.scratch_shapes()

    # ----- paged KV -----
    # ``caches`` is either a list of per-layer pools ``[pages, 64, 2, 640]`` (sglang allocates
    # one tensor per layer; every DMA is emitted once per candidate pool under ``pl.when``)
    # or a one-element list holding a stacked ``[n_mla, pages, 64, 2, 640]`` pool; ``which``
    # is the traced index of this layer's pool.
    @staticmethod
    def _pools(caches, which):
        """[(predicate or None, page-indexable ref [pages, 64, 2, 640])]."""
        if len(caches) == 1 and len(caches[0].shape) == 5:
            return [(None, caches[0].at[which])]
        return [(which == j, cache) for j, cache in enumerate(caches)]

    @staticmethod
    def _each_pool(caches, which, active, fn):
        """``fn(page-indexable pool)`` for this layer's pool under ``active`` (per-layer pools: a
        binary ``pl.when`` tree over the candidates instead of one test per pool)."""

        def run():
            if len(caches) == 1 and len(caches[0].shape) == 5:
                fn(caches[0].at[which])
            else:
                tree_when(which, len(caches), lambda j: fn(caches[j]))

        if active is True:
            run()
        else:
            pl.when(active)(run)

    @staticmethod
    def _any_pool(caches):
        """A pool of the right shape for DMA waits (a wait only needs the semaphore and byte count)."""
        if len(caches) == 1 and len(caches[0].shape) == 5:
            return caches[0].at[0]
        return caches[0]

    @staticmethod
    def _when(pred, active, fn):
        cond = active if pred is None else (pred if active is True else active & pred)
        if cond is True:
            fn()
        else:
            pl.when(cond)(fn)

    def _page_copy(self, cache, kv_buf, sems, pages_ref, block, i):
        half = PAGE // 2
        slot = block % 2
        return pltpu.make_async_copy(
            cache.at[pages_ref[block * self.bp + i]],
            kv_buf.at[slot, pl.ds(i * half, half)],
            sems.at[slot, i],
        )

    def _page_dma(self, caches, which, kv_buf, sems, pages_ref, block, i, active, op):
        if op == "wait":  # any pool's descriptor has this page's byte count
            cp = self._page_copy(
                self._any_pool(caches), kv_buf, sems, pages_ref, block, i
            )
            self._when(None, active, cp.wait)
            return
        self._each_pool(
            caches,
            which,
            active,
            lambda cache: self._page_copy(
                cache, kv_buf, sems, pages_ref, block, i
            ).start(),
        )

    def _start_block(self, caches, which, kv_buf, sems, pages_ref, block, n_pages):
        def starts(cache):  # one pool selection for the whole block
            for i in range(self.bp):
                cp = self._page_copy(cache, kv_buf, sems, pages_ref, block, i)
                self._when(None, block * self.bp + i < n_pages, cp.start)

        self._each_pool(caches, which, True, starts)

    def _wait_block(self, caches, which, kv_buf, sems, pages_ref, block, n_pages):
        for i in range(self.bp):
            self._page_dma(
                caches,
                which,
                kv_buf,
                sems,
                pages_ref,
                block,
                i,
                block * self.bp + i < n_pages,
                "wait",
            )

    @staticmethod
    def _tokens(kv_buf, slot):
        """[2048, 640] bf16 tokens of the block in ``slot`` (sglang's load_bkv bitcast)."""
        words = kv_buf.bitcast(jnp.uint32).at[slot]
        words = words.reshape(words.shape[0] * words.shape[1], ROW)
        return pltpu.bitcast(words[...], jnp.bfloat16)

    @staticmethod
    def _words(kv_buf, slot):
        """[1024, 640] u32 word rows of ``slot`` (two tokens per word)."""
        words = kv_buf.bitcast(jnp.uint32).at[slot]
        return words.reshape(words.shape[0] * words.shape[1], ROW)

    def clear_kv(self, kv_buf):
        """Zeros the KV buffer (rows a request never fetches must not hold NaN bit patterns)."""
        for slot in range(kv_buf.shape[0]):
            w = self._words(kv_buf, slot)
            w[...] = jnp.zeros(w.shape, jnp.uint32)

    def _patch_last_page(self, kv_buf, slot, b, new_row, kv_len):
        """In block ``b``: zero the rows at or past kv_len of the last fetched page and write the
        new token (index kv_len - 1, always on that page) into it."""
        last = (kv_len + PAGE - 1) // PAGE - 1 - b * self.bp

        @pl.when((last >= 0) & (last < self.bp))
        def _():
            half = PAGE // 2
            win = self._words(kv_buf, slot).at[
                pl.ds(pl.multiple_of(last * half, half), half)
            ]
            tok = pltpu.bitcast(win[...], jnp.bfloat16)  # [128, 640]
            pos = (b * self.bp + last) * PAGE + jax.lax.broadcasted_iota(
                jnp.int32, (PAGE, 1), 0
            )
            tok = jnp.where(
                pos == kv_len - 1,
                new_row,
                jnp.where(pos < kv_len, tok, jnp.zeros_like(tok)),
            )
            win[...] = pltpu.bitcast(tok, jnp.uint32)

    def start_kv(self, caches, which, pages_ref, kv_len, kv_buf, sems):
        """Starts the first KV block's page DMAs (``attend`` with ``started=True`` consumes them)."""
        self._start_block(
            caches, which, kv_buf, sems, pages_ref, 0, (kv_len + PAGE - 1) // PAGE
        )

    def attach_dcp(
        self, dcp_q_ag, dcp_o_a2a, owner_id, dcp_q_host_ag=None, dcp_o_host_a2a=None
    ):
        """Bind Q AllGather, O AllToAll, and owner_id (me % dcp_lanes) for DCP KV sharding."""
        self.dcp_q_ag = dcp_q_ag
        self.dcp_o_a2a = dcp_o_a2a
        self.dcp_q_host_ag = dcp_q_host_ag
        self.dcp_o_host_a2a = dcp_o_host_a2a
        self.lane = owner_id

    def _dcp_gather_q_level(self, ag, n_peers: int, ql, qp):
        """All-gather (ql [n_q, 512], qp [n_q, 128]) bf16 across ``n_peers`` using ``ag``.
        Returns lists (qls, qps) of length ``n_peers``, each element [n_q, 512/128] bf16."""
        n_q = ql.shape[0]
        n_q_pad = -(-n_q // 8) * 8
        pad = n_q_pad - n_q
        q_cat = jnp.concatenate([ql, qp], axis=1)  # [n_q, 640] bf16
        q_p = (
            jnp.pad(q_cat, ((0, pad), (0, 0))) if pad else q_cat
        ).reshape(n_q_pad * 5, 128)
        got = ag(q_p.astype(jnp.float32))[0]  # [n_peers, n_q_pad * 5, 128] f32
        qls, qps = [], []
        for j in range(n_peers):
            qj = got[j].reshape(n_q_pad, ROW)[:n_q].astype(jnp.bfloat16)
            qls.append(qj[:, :LATENT])
            qps.append(qj[:, LATENT:])
        return qls, qps

    def _dcp_gather_q(self, ql, qp):
        qls, qps = self._dcp_gather_q_level(self.dcp_q_ag, self.dcp_in_host, ql, qp)
        return jnp.concatenate(qls, axis=0), jnp.concatenate(qps, axis=0)

    def _dcp_block_pos(self, dcp_log_ref, b):
        """[n_tok, 1] global token positions of local block ``b``."""
        off = jax.lax.broadcasted_iota(jnp.int32, (PAGE, 1), 0)
        parts = []
        for p in range(self.bp):
            lp = dcp_log_ref[b * self.bp + p]
            base = jnp.where(lp >= 0, lp * PAGE, jnp.int32(1 << 30))
            parts.append(base + off)
        return jnp.concatenate(parts, axis=0)

    def _dcp_merge_level(
        self, a2a, n_peers: int, acc_all, m_all, l_all, n_q: int, *, finalize: bool
    ):
        """All-to-all (acc_all [P*n_q, 512], m_all [P*n_q, 1], l_all [P*n_q, 1]) across ``n_peers``
        using ``a2a``, then online-softmax merge. When ``finalize=False`` returns (acc, m, l)."""
        n_q_pad = -(-n_q // 8) * 8
        pad = n_q_pad - n_q
        c = jax.lax.broadcasted_iota(jnp.int32, (n_q_pad, 128), 1)
        blocks = []
        for j in range(n_peers):
            s, e = j * n_q, (j + 1) * n_q
            acc_j = acc_all[s:e]
            m_j = m_all[s:e]
            l_j = l_all[s:e]
            acc_p = (
                jnp.pad(acc_j, ((0, pad), (0, 0))) if pad else acc_j
            ).reshape(n_q_pad * 4, 128)
            m_p = jnp.pad(m_j, ((0, pad), (0, 0))) if pad else m_j
            l_p = jnp.pad(l_j, ((0, pad), (0, 0))) if pad else l_j
            ml_p = jnp.where(c == 0, m_p, jnp.where(c == 1, l_p, 0.0))
            blocks.append(jnp.concatenate([acc_p, ml_p], axis=0))
        got = a2a(blocks)  # [n_peers, n_q_pad * 5, 128] f32
        accs, ms, ls = [], [], []
        for j in range(n_peers):
            accs.append(got[j, : n_q_pad * 4].reshape(n_q_pad, LATENT)[:n_q])
            ms.append(got[j, n_q_pad * 4 : n_q_pad * 4 + n_q, 0:1])
            ls.append(got[j, n_q_pad * 4 : n_q_pad * 4 + n_q, 1:2])
        m_max = ms[0]
        for j in range(1, n_peers):
            m_max = jnp.maximum(m_max, ms[j])
        m_safe = jnp.where(m_max > -1e20, m_max, 0.0)
        acc_tot = jnp.zeros((n_q, LATENT), jnp.float32)
        l_tot = jnp.zeros((n_q, 1), jnp.float32)
        for j in range(n_peers):
            w = jnp.where(ms[j] > -1e20, jnp.exp(ms[j] - m_safe), 0.0)
            acc_tot = acc_tot + w * accs[j]
            l_tot = l_tot + w * ls[j]
        if finalize:
            return bf16(acc_tot / jnp.maximum(l_tot, 1e-30))
        m_out = jnp.where(m_max > -1e20, m_max, -jnp.inf)
        return acc_tot, m_out, l_tot

    def _dcp_merge(self, acc_all, m_all, l_all, n_q: int):
        return self._dcp_merge_level(
            self.dcp_o_a2a, self.dcp_in_host, acc_all, m_all, l_all, n_q, finalize=True
        )

    def attend(
        self,
        ql,
        qp,
        new_row,
        caches,
        which,
        pages_ref,
        kv_len,
        kv_buf,
        sems,
        acc_ref,
        started=False,
        select=None,
        dcp_phys_ref=None,
        dcp_log_ref=None,
        n_local=None,
    ):
        """``ql`` [h, 512], ``qp`` [h, 128] bf16; the new token (index kv_len-1) is patched
        into its block before use. Returns bf16-valued o_lat [h, 512]. ``select(b, col)`` (DSA,
        optional): bool, broadcastable to the block's scores ``[h, n_tok]`` (``col`` = absolute token
        positions), False masks the token out like a position past kv_len."""
        n_tok = self.bp * PAGE
        n_q_own = ql.shape[0]
        p_ref = dcp_phys_ref if self.dcp_lanes > 1 else pages_ref
        n_pages = n_local if self.dcp_lanes > 1 else (kv_len + PAGE - 1) // PAGE
        n_blocks = (n_pages + self.bp - 1) // self.bp

        def _run_attend(ql_cur, qp_cur, is_started):
            if not is_started:
                self._start_block(caches, which, kv_buf, sems, p_ref, 0, n_pages)
            acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)

            def block_body(b, carry):
                m, l = carry

                @pl.when(b + 1 < n_blocks)
                def _():
                    self._start_block(
                        caches, which, kv_buf, sems, p_ref, b + 1, n_pages
                    )

                self._wait_block(caches, which, kv_buf, sems, p_ref, b, n_pages)
                if self.kv_window and self.dcp_lanes == 1:
                    self._patch_last_page(kv_buf, b % 2, b, new_row, kv_len)
                    tok = self._tokens(kv_buf, b % 2)
                    pos = None
                else:
                    tok = self._tokens(kv_buf, b % 2)
                    pos = (
                        self._dcp_block_pos(dcp_log_ref, b)
                        if self.dcp_lanes > 1
                        else b * n_tok
                        + jax.lax.broadcasted_iota(jnp.int32, (n_tok, 1), 0)
                    )
                    tok = jnp.where(
                        pos == kv_len - 1,
                        new_row,
                        jnp.where(pos < kv_len, tok, jnp.zeros_like(tok)),
                    )
                s = jax.lax.dot_general(
                    ql_cur, tok[:, :LATENT], _NT, preferred_element_type=jnp.float32
                )
                s = s + jax.lax.dot_general(
                    qp_cur, tok[:, LATENT:], _NT, preferred_element_type=jnp.float32
                )
                s = s * SM_SCALE if self.score_f32 else bf16(s * SM_SCALE)
                col = (
                    jnp.broadcast_to(pos.T, s.shape)
                    if self.dcp_lanes > 1
                    else b * n_tok + jax.lax.broadcasted_iota(jnp.int32, s.shape, 1)
                )
                s = jnp.where(col < kv_len, s, _MASK)
                if select is not None:
                    s = jnp.where(select(b, col), s, _MASK)
                m_new = jnp.maximum(m, jnp.max(s, axis=1, keepdims=True))
                p = jnp.exp(s - m_new)
                alpha = jnp.exp(m - m_new)
                l_new = alpha * l + jnp.sum(p, axis=1, keepdims=True)
                pv = jax.lax.dot_general(
                    p if self.pv_f32 else p.astype(jnp.bfloat16),
                    tok[:, :LATENT].astype(jnp.float32)
                    if self.pv_f32
                    else tok[:, :LATENT],
                    DN,
                    preferred_element_type=jnp.float32,
                )
                acc_ref[...] = alpha * acc_ref[...] + pv
                return m_new, l_new

            h = ql_cur.shape[0]
            m0 = jnp.full((h, 1), -jnp.inf, jnp.float32)
            l0 = jnp.zeros((h, 1), jnp.float32)
            m, l = jax.lax.fori_loop(0, n_blocks, block_body, (m0, l0))
            return acc_ref[...], m, l

        if self.dcp_lanes == 1:
            acc, _, l = _run_attend(ql, qp, started)
            return bf16(acc / l)
        if self.dcp_hosts == 1:
            ql_g, qp_g = self._dcp_gather_q(ql, qp)
            acc, m, l = _run_attend(ql_g, qp_g, started)
            return self._dcp_merge(acc, m, l, n_q_own)
        ql_hosts, qp_hosts = self._dcp_gather_q_level(
            self.dcp_q_host_ag, self.dcp_hosts, ql, qp
        )
        h_accs, h_ms, h_ls = [], [], []
        for h_grp in range(self.dcp_hosts):
            ql_g, qp_g = self._dcp_gather_q(ql_hosts[h_grp], qp_hosts[h_grp])
            acc, m, l = _run_attend(ql_g, qp_g, started if h_grp == 0 else False)
            acc_h, m_h, l_h = self._dcp_merge_level(
                self.dcp_o_a2a,
                self.dcp_in_host,
                acc,
                m,
                l,
                n_q_own,
                finalize=False,
            )
            h_accs.append(acc_h)
            h_ms.append(m_h)
            h_ls.append(l_h)
        return self._dcp_merge_level(
            self.dcp_o_host_a2a,
            self.dcp_hosts,
            jnp.concatenate(h_accs, axis=0),
            jnp.concatenate(h_ms, axis=0),
            jnp.concatenate(h_ls, axis=0),
            n_q_own,
            finalize=True,
        )

    def write_new(
        self, new_row, caches, which, pages_ref, kv_len, kv_buf, word_ref, wsem
    ):
        """Store the new token's row at index kv_len-1 (read-modify-write of its word row)."""
        t = kv_len - 1
        if self.dcp_lanes > 1:
            odd = t % 2 == 1
            first = word_ref.at[pl.ds(0, 1)]
            for op in ("start", "wait"):
                self._word_dmas(
                    caches,
                    which,
                    pages_ref,
                    t - 1,
                    first,
                    wsem,
                    active=odd,
                    op=op,
                    to_cache=False,
                )
            prev = jnp.where(odd, word_ref[0].astype(jnp.float32)[0:1], 0.0)
            new = new_row.astype(jnp.float32)
            zero = jnp.zeros((1, ROW), jnp.float32)
            even = jnp.where(odd, prev, new)
            odd_tok = jnp.where(odd, new, zero)
            word_ref[0] = jnp.concatenate([even, odd_tok], axis=0).astype(jnp.bfloat16)
            self._store_word(first, caches, which, pages_ref, t, wsem)
            return
        n_tok = self.bp * PAGE
        block = t // n_tok
        if self.kv_window:
            # attend patched the word row in the buffer (its other token is the cached one, or 0 past kv_len).
            src = kv_buf.at[block % 2, pl.ds((t - block * n_tok) // 2, 1)]
            self._store_word(src, caches, which, pages_ref, t, wsem)
            return
        tok = self._tokens(kv_buf, block % 2)
        local = t - block * n_tok
        pair = local // 2 * 2
        idx = jax.lax.broadcasted_iota(jnp.int32, (n_tok, 1), 0)
        even = jnp.sum(
            jnp.where(idx == pair, tok.astype(jnp.float32), 0.0), axis=0, keepdims=True
        )
        odd = jnp.sum(
            jnp.where(idx == pair + 1, tok.astype(jnp.float32), 0.0),
            axis=0,
            keepdims=True,
        )
        new = new_row.astype(jnp.float32)
        even = jnp.where(t % 2 == 0, new, even)
        odd = jnp.where(t % 2 == 1, new, odd)
        word_ref[0] = jnp.concatenate([even, odd], axis=0).astype(jnp.bfloat16)
        self._store_word(word_ref, caches, which, pages_ref, t, wsem)

    def _store_word(self, src, caches, which, pages_ref, t, wsem):
        """DMA ``src`` [1, 2, 640] (the word row holding token ``t``) into the cache."""
        raw_page = pages_ref[t // PAGE]
        page = raw_page // self.dcp_lanes if self.dcp_lanes > 1 else raw_page
        active = (raw_page % self.dcp_lanes == self.lane) if self.dcp_lanes > 1 else True
        row = (t % PAGE) // 2
        self._each_pool(
            caches,
            which,
            active,
            lambda cache: pltpu.make_async_copy(
                src, cache.at[page, pl.ds(row, 1)], wsem.at[0]
            ).start(),
        )
        if not self.async_write:
            self._when(
                None,
                active,
                pltpu.make_async_copy(
                    src, self._any_pool(caches).at[page, pl.ds(row, 1)], wsem.at[0]
                ).wait,
            )

    def wait_new(self, caches, word_ref, wsem):
        """Drains an ``async_write`` cache write (any pool's descriptor has the same byte count)."""
        _, cache = self._pools(caches, 0)[0]
        pltpu.make_async_copy(word_ref, cache.at[0, pl.ds(0, 1)], wsem.at[0]).wait()

    # ----- speculative verify: R rows at positions kv0 - 1 .. kv0 + R - 2 -----
    def attend_rows(
        self,
        ql,
        qp,
        new_rows,
        caches,
        which,
        pages_ref,
        kv0,
        kv_buf,
        sems,
        acc_ref,
        select=None,
        dcp_phys_ref=None,
        dcp_log_ref=None,
        n_local=None,
    ):
        """``attend`` for R query rows (``ql`` [h * R, 512] / ``qp`` [h * R, 128] head-major); row r sees
        the cache up to its own token at ``kv0 - 1 + r``. Per row the arithmetic is ``attend``'s at
        kv_len ``kv0 + r`` (masked columns and blocks add exact zeros). ``select(b, col)`` (DSA): bool
        broadcastable to ``[h * R, n_tok]`` (row i is query row ``i % R``), see ``attend``."""
        rows = new_rows.shape[0]
        kv_end = kv0 + rows - 1
        n_tok = self.bp * PAGE
        n_q_own = ql.shape[0]
        p_ref = dcp_phys_ref if self.dcp_lanes > 1 else pages_ref
        n_pages = n_local if self.dcp_lanes > 1 else (kv_end + PAGE - 1) // PAGE
        n_blocks = (n_pages + self.bp - 1) // self.bp

        def _run_attend_rows(ql_cur, qp_cur):
            self._start_block(caches, which, kv_buf, sems, p_ref, 0, n_pages)
            acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)
            lim = kv0 + jax.lax.broadcasted_iota(jnp.int32, (ql_cur.shape[0], 1), 0) % rows

            def block_body(b, carry):
                m, l = carry

                @pl.when(b + 1 < n_blocks)
                def _():
                    self._start_block(
                        caches, which, kv_buf, sems, p_ref, b + 1, n_pages
                    )

                self._wait_block(caches, which, kv_buf, sems, p_ref, b, n_pages)
                tok = self._tokens(kv_buf, b % 2)
                pos = (
                    self._dcp_block_pos(dcp_log_ref, b)
                    if self.dcp_lanes > 1
                    else b * n_tok
                    + jax.lax.broadcasted_iota(jnp.int32, (n_tok, 1), 0)
                )
                tok = jnp.where(pos < kv0 - 1, tok, jnp.zeros_like(tok))
                for r in range(rows):
                    tok = jnp.where(pos == kv0 - 1 + r, new_rows[r : r + 1], tok)
                s = jax.lax.dot_general(
                    ql_cur, tok[:, :LATENT], _NT, preferred_element_type=jnp.float32
                )
                s = s + jax.lax.dot_general(
                    qp_cur, tok[:, LATENT:], _NT, preferred_element_type=jnp.float32
                )
                s = s * SM_SCALE if self.score_f32 else bf16(s * SM_SCALE)
                col = (
                    jnp.broadcast_to(pos.T, s.shape)
                    if self.dcp_lanes > 1
                    else b * n_tok + jax.lax.broadcasted_iota(jnp.int32, s.shape, 1)
                )
                s = jnp.where(col < lim, s, _MASK)
                if select is not None:
                    s = jnp.where(select(b, col), s, _MASK)
                m_new = jnp.maximum(m, jnp.max(s, axis=1, keepdims=True))
                p = jnp.exp(s - m_new)
                alpha = jnp.exp(m - m_new)
                l_new = alpha * l + jnp.sum(p, axis=1, keepdims=True)
                pv = jax.lax.dot_general(
                    p if self.pv_f32 else p.astype(jnp.bfloat16),
                    tok[:, :LATENT].astype(jnp.float32)
                    if self.pv_f32
                    else tok[:, :LATENT],
                    DN,
                    preferred_element_type=jnp.float32,
                )
                acc_ref[...] = alpha * acc_ref[...] + pv
                return m_new, l_new

            n_q = ql_cur.shape[0]
            m0 = jnp.full((n_q, 1), -jnp.inf, jnp.float32)
            l0 = jnp.zeros((n_q, 1), jnp.float32)
            m, l = jax.lax.fori_loop(0, n_blocks, block_body, (m0, l0))
            return acc_ref[...], m, l

        if self.dcp_lanes == 1:
            acc, _, l = _run_attend_rows(ql, qp)
            return bf16(acc / l)
        if self.dcp_hosts == 1:
            ql_g, qp_g = self._dcp_gather_q(ql, qp)
            acc, m, l = _run_attend_rows(ql_g, qp_g)
            return self._dcp_merge(acc, m, l, n_q_own)
        ql_hosts, qp_hosts = self._dcp_gather_q_level(
            self.dcp_q_host_ag, self.dcp_hosts, ql, qp
        )
        h_accs, h_ms, h_ls = [], [], []
        for h_grp in range(self.dcp_hosts):
            ql_g, qp_g = self._dcp_gather_q(ql_hosts[h_grp], qp_hosts[h_grp])
            acc, m, l = _run_attend_rows(ql_g, qp_g)
            acc_h, m_h, l_h = self._dcp_merge_level(
                self.dcp_o_a2a,
                self.dcp_in_host,
                acc,
                m,
                l,
                n_q_own,
                finalize=False,
            )
            h_accs.append(acc_h)
            h_ms.append(m_h)
            h_ls.append(l_h)
        return self._dcp_merge_level(
            self.dcp_o_host_a2a,
            self.dcp_hosts,
            jnp.concatenate(h_accs, axis=0),
            jnp.concatenate(h_ms, axis=0),
            jnp.concatenate(h_ls, axis=0),
            n_q_own,
            finalize=True,
        )

    @property
    def word_rows(self) -> int:
        """Word rows (two tokens each) a call writes: R tokens from any parity touch R / 2 + 1."""
        return 1 if self.rows == 1 else self.rows // 2 + 1

    def _word_dmas(
        self, caches, which, pages_ref, t, src, wsem, *, active, op, to_cache=True
    ):
        """DMA of the word row holding token ``t`` and ``src`` (``[1, 2, 640]``), under ``active``."""
        raw_page = pages_ref[t // PAGE]
        page = raw_page // self.dcp_lanes if self.dcp_lanes > 1 else raw_page
        if self.dcp_lanes > 1:
            owner = raw_page % self.dcp_lanes == self.lane
            active = owner if active is True else (active & owner)
        row = (t % PAGE) // 2

        def copy(cache):
            hbm = cache.at[page, pl.ds(row, 1)]
            return pltpu.make_async_copy(
                *((src, hbm) if to_cache else (hbm, src)), wsem.at[0]
            )

        if op == "wait":
            self._when(None, active, copy(self._any_pool(caches)).wait)
        else:
            self._each_pool(caches, which, active, lambda cache: copy(cache).start())

    def write_rows(self, new_rows, caches, which, pages_ref, kv0, word_ref, wsem):
        """Stores the R new tokens at ``kv0 - 1 ..``: the R / 2 (+ 1) word rows are built in VMEM and written
        with concurrent DMAs. Only a word shared with an older token (odd start) is read first; the
        token slot after the last new one is written as 0 (past kv length, rewritten by the next call)."""
        rows = new_rows.shape[0]
        t0 = kv0 - 1
        odd = t0 % 2 == 1
        first = word_ref.at[pl.ds(0, 1)]
        for op in ("start", "wait"):
            self._word_dmas(
                caches,
                which,
                pages_ref,
                t0 - 1,
                first,
                wsem,
                active=odd,
                op=op,
                to_cache=False,
            )
        prev = jnp.where(
            odd, word_ref[0].astype(jnp.float32)[0:1], 0.0
        )  # token t0 - 1 (even) when odd
        zero = jnp.zeros((1, ROW), jnp.float32)
        ext = jnp.concatenate(
            [prev, new_rows.astype(jnp.float32), zero], axis=0
        )  # ext[j + 1] = token t0 + j
        for i in range(self.word_rows):
            even = jnp.where(odd, ext[2 * i : 2 * i + 1], ext[2 * i + 1 : 2 * i + 2])
            odd_tok = jnp.where(
                odd,
                ext[2 * i + 1 : 2 * i + 2],
                ext[2 * i + 2 : 2 * i + 3] if 2 * i + 2 < rows + 2 else zero,
            )
            word_ref[i] = jnp.concatenate([even, odd_tok], axis=0).astype(jnp.bfloat16)
        w0 = t0 - t0 % 2  # first token of the first word
        for op in ("start", "wait"):
            for i in range(self.word_rows):
                active = True if i < rows // 2 else odd
                self._word_dmas(
                    caches,
                    which,
                    pages_ref,
                    w0 + 2 * i,
                    word_ref.at[pl.ds(i, 1)],
                    wsem,
                    active=active,
                    op=op,
                )

    def _dsa_select(self, dsa, **kw):
        """DSA hook, called after the w1 projection and before attention: ``None`` (dense attention
        over all cached tokens) unless a DSA stage is attached. The stage
        (``self.dsa_stage.decode(dsa, x=, y=, q_lora=, which=, pages_ref=, kv_len=)`` for B1,
        ``.rows(dsa, x=, y=, q_lora=, which=, pages_ref=, kv0=)`` for R rows) writes the new token(s)'
        index keys and returns the ``select`` callable of ``attend`` / ``attend_rows`` (or None when
        every token is selected, e.g. kv_len <= 2048)."""
        if dsa is None or self.dsa_stage is None:
            return None
        if "kv0" in kw:
            return self.dsa_stage.rows(dsa, **kw)
        return self.dsa_stage.decode(dsa, **kw)

    def _dsa_begin(self, dsa, **kw):
        """DSA phase 1 (before the w1 projection): start the stage's DMAs (``DsaStage.begin``)."""
        if dsa is not None and self.dsa_stage is not None and self.dsa_stage.early:
            self.dsa_stage.begin(dsa, **kw)

    def _dsa_ready(self):
        """DSA phase 3 (after the q path, before attend): gather finish + selection."""
        if self.dsa_stage is not None:
            self.dsa_stage.ready()

    def _dsa_finish(self, select):
        """Drains the DSA stage's index-key write (after the last use of its mask)."""
        if self.dsa_stage is not None and self.dsa_stage.last_run is not None:
            self.dsa_stage.last_run.finish()
            self.dsa_stage.last_run = None

    def body_rows(
        self,
        x,
        w1,
        qnorm,
        kvnorm,
        qb,
        wkc_ref,
        wvc_ref,
        oproj,
        caches,
        which,
        pages_ref,
        kv0,
        kv_buf,
        sems,
        word_ref,
        wsem,
        acc_ref,
        out_proj,
        dsa=None,
        dcp_phys_ref=None,
        dcp_log_ref=None,
        n_local=None,
    ):
        """``body`` for ``x`` bf16 [R, H] at kv lengths ``kv0 .. kv0 + R - 1`` (speculative verify)."""
        hd, h = self.hd, self.heads
        rows = x.shape[0]
        self._dsa_begin(
            dsa,
            which=which,
            pages_ref=pages_ref,
            kv0=kv0,
            dcp_phys_ref=dcp_phys_ref,
            dcp_log_ref=dcp_log_ref,
            n_local=n_local,
        )
        y = w1.matmul(x, prefetched=False)
        q = rmsnorm(bf16(y[:, :1536]), qnorm, self.eps)
        kvc = rmsnorm(bf16(y[:, 1536:2048]), kvnorm, self.eps)
        kpe = bf16(y[:, 2048:2176])
        gate = bf16(y[:, self.rep : self.rep + hd])
        select = self._dsa_select(
            dsa,
            x=x,
            y=y,
            q_lora=q,
            which=which,
            pages_ref=pages_ref,
            kv0=kv0,
            dcp_phys_ref=dcp_phys_ref,
            dcp_log_ref=dcp_log_ref,
            n_local=n_local,
        )
        new_rows = jnp.concatenate([kvc, kpe], axis=1).astype(jnp.bfloat16)  # [R, 640]
        qq = bf16(qb.matmul(q.astype(jnp.bfloat16), prefetched=False))
        qn = qq[:, :hd].astype(jnp.bfloat16)
        qp = qq[:, hd:].astype(jnp.bfloat16)
        ql = jnp.concatenate(
            [
                jax.lax.dot_general(
                    qn[:, i * 128 : (i + 1) * 128],
                    wkc_ref[i],
                    DN,
                    preferred_element_type=jnp.float32,
                )
                for i in range(h)
            ],
            axis=0,
        ).astype(jnp.bfloat16)  # [h * R, 512], head-major
        qp = jnp.concatenate([qp[:, i * 128 : (i + 1) * 128] for i in range(h)], axis=0)
        self._dsa_ready()
        if self.skip_core:  # benchmark-only
            o_lat = jnp.zeros((h * rows, LATENT), jnp.float32)
        else:
            with phase("mla_attend"):
                o_lat = self.attend_rows(
                    ql,
                    qp,
                    new_rows,
                    caches,
                    which,
                    pages_ref,
                    kv0,
                    kv_buf,
                    sems,
                    acc_ref,
                    select=select,
                    dcp_phys_ref=dcp_phys_ref,
                    dcp_log_ref=dcp_log_ref,
                    n_local=n_local,
                )
                self.write_rows(new_rows, caches, which, pages_ref, kv0, word_ref, wsem)
                self._dsa_finish(select)
        o_lat = o_lat.astype(jnp.bfloat16)
        attn = jnp.concatenate(
            [
                jax.lax.dot_general(
                    o_lat[i * rows : (i + 1) * rows],
                    wvc_ref[i],
                    DN,
                    preferred_element_type=jnp.float32,
                )
                for i in range(h)
            ],
            axis=1,
        )
        gated = bf16(bf16(attn) * bf16(jax.nn.sigmoid(gate)))
        with phase("attn_ar"):
            return out_proj(gated.astype(jnp.bfloat16), oproj)

    def body_rows_batched(
        self,
        x,
        w1,
        qnorm,
        kvnorm,
        qb,
        wkc_ref,
        wvc_ref,
        oproj,
        caches,
        which,
        pages_ref,
        kv0s,
        kv_buf,
        sems,
        word_ref,
        wsem,
        acc_ref,
        out_proj,
        dsa=None,
        *,
        batch_size: int,
        rows_per_req: int,
        dcp_phys_ref=None,
        dcp_log_ref=None,
        n_locals=None,
    ):
        """Batched ``body_rows`` for ``x`` bf16 [B * W, H]: shared weight projections across all B*W
        rows, per-request DSA + MLA attention + cache write loop over b = 0..B-1."""
        hd, h = self.hd, self.heads
        rows = x.shape[0]
        y = w1.matmul(x, prefetched=False)
        q = rmsnorm(bf16(y[:, :1536]), qnorm, self.eps)
        kvc = rmsnorm(bf16(y[:, 1536:2048]), kvnorm, self.eps)
        kpe = bf16(y[:, 2048:2176])
        gate = bf16(y[:, self.rep : self.rep + hd])
        use_batched_dsa = (
            dsa is not None
            and self.dsa_stage is not None
            and self.dsa_stage.batch_size > 1
            and batch_size > 1
        )
        if use_batched_dsa:
            self.dsa_stage.begin_batched(
                dsa, q_lora=q, which=which, kv0s=kv0s, batch_size=batch_size
            )
        new_rows = jnp.concatenate([kvc, kpe], axis=1).astype(jnp.bfloat16)  # [B*W, 640]
        qq = bf16(qb.matmul(q.astype(jnp.bfloat16), prefetched=False))
        qn = qq[:, :hd].astype(jnp.bfloat16)
        qp = qq[:, hd:].astype(jnp.bfloat16)
        ql = jnp.concatenate(
            [
                jax.lax.dot_general(
                    qn[:, i * 128 : (i + 1) * 128],
                    wkc_ref[i],
                    DN,
                    preferred_element_type=jnp.float32,
                )
                for i in range(h)
            ],
            axis=0,
        ).astype(jnp.bfloat16)  # [h * R, 512], head-major
        qp = jnp.concatenate(
            [qp[:, i * 128 : (i + 1) * 128] for i in range(h)], axis=0
        )
        o_lats = []
        if use_batched_dsa:
            q_all = self.dsa_stage.finish_q_batched()
            g_step = self.dsa_stage.batch_size
            for b0 in range(0, batch_size, g_step):
                g_size = min(g_step, batch_size - b0)
                group_selects = self.dsa_stage.select_group_batched(
                    dsa,
                    y=y,
                    q_all=q_all,
                    which=which,
                    pages_ref=pages_ref,
                    kv0s=kv0s,
                    dcp_phys_ref=dcp_phys_ref,
                    dcp_log_ref=dcp_log_ref,
                    n_locals=n_locals,
                    b0=b0,
                    group_size=g_size,
                )
                for bi in range(g_size):
                    b = b0 + bi
                    s, e = b * rows_per_req, (b + 1) * rows_per_req
                    pages_b = pages_ref.at[b]
                    kv0_b = kv0s[b]
                    dp_b = dcp_phys_ref.at[b] if dcp_phys_ref is not None else None
                    dl_b = dcp_log_ref.at[b] if dcp_log_ref is not None else None
                    nl_b = n_locals[b] if n_locals is not None else None
                    ql_b = jnp.concatenate(
                        [ql[i * rows + s : i * rows + e] for i in range(h)], axis=0
                    )
                    qp_b = jnp.concatenate(
                        [qp[i * rows + s : i * rows + e] for i in range(h)], axis=0
                    )
                    with phase("mla_attend"):
                        o_lat_b = self.attend_rows(
                            ql_b,
                            qp_b,
                            new_rows[s:e],
                            caches,
                            which,
                            pages_b,
                            kv0_b,
                            kv_buf,
                            sems,
                            acc_ref,
                            select=group_selects[bi],
                            dcp_phys_ref=dp_b,
                            dcp_log_ref=dl_b,
                            n_local=nl_b,
                        )
                        self.write_rows(
                            new_rows[s:e], caches, which, pages_b, kv0_b, word_ref, wsem
                        )
                    o_lats.append(o_lat_b)
        else:
            for b in range(batch_size):
                s, e = b * rows_per_req, (b + 1) * rows_per_req
                pages_b = pages_ref.at[b]
                kv0_b = kv0s[b]
                dp_b = dcp_phys_ref.at[b] if dcp_phys_ref is not None else None
                dl_b = dcp_log_ref.at[b] if dcp_log_ref is not None else None
                nl_b = n_locals[b] if n_locals is not None else None
                self._dsa_begin(
                    dsa,
                    which=which,
                    pages_ref=pages_b,
                    kv0=kv0_b,
                    dcp_phys_ref=dp_b,
                    dcp_log_ref=dl_b,
                    n_local=nl_b,
                )
                select = self._dsa_select(
                    dsa,
                    x=x[s:e],
                    y=y[s:e],
                    q_lora=q[s:e],
                    which=which,
                    pages_ref=pages_b,
                    kv0=kv0_b,
                    dcp_phys_ref=dp_b,
                    dcp_log_ref=dl_b,
                    n_local=nl_b,
                )
                self._dsa_ready()
                ql_b = jnp.concatenate(
                    [ql[i * rows + s : i * rows + e] for i in range(h)], axis=0
                )
                qp_b = jnp.concatenate(
                    [qp[i * rows + s : i * rows + e] for i in range(h)], axis=0
                )
                with phase("mla_attend"):
                    o_lat_b = self.attend_rows(
                        ql_b,
                        qp_b,
                        new_rows[s:e],
                        caches,
                        which,
                        pages_b,
                        kv0_b,
                        kv_buf,
                        sems,
                        acc_ref,
                        select=select,
                        dcp_phys_ref=dp_b,
                        dcp_log_ref=dl_b,
                        n_local=nl_b,
                    )
                    self.write_rows(
                        new_rows[s:e], caches, which, pages_b, kv0_b, word_ref, wsem
                    )
                    self._dsa_finish(select)
                o_lats.append(o_lat_b)
        # Reassemble head-major [h * B * W, LATENT]
        o_lat = jnp.concatenate(
            [
                jnp.concatenate(
                    [ob[i * rows_per_req : (i + 1) * rows_per_req] for ob in o_lats],
                    axis=0,
                )
                for i in range(h)
            ],
            axis=0,
        ).astype(jnp.bfloat16)
        attn = jnp.concatenate(
            [
                jax.lax.dot_general(
                    o_lat[i * rows : (i + 1) * rows],
                    wvc_ref[i],
                    DN,
                    preferred_element_type=jnp.float32,
                )
                for i in range(h)
            ],
            axis=1,
        )
        gated = bf16(bf16(attn) * bf16(jax.nn.sigmoid(gate)))
        with phase("attn_ar"):
            return out_proj(gated.astype(jnp.bfloat16), oproj)

    def body(
        self,
        x,
        w1,
        qnorm,
        kvnorm,
        qb,
        wkc_ref,
        wvc_ref,
        oproj,
        caches,
        which,
        pages_ref,
        kv_len,
        kv_buf,
        sems,
        word_ref,
        wsem,
        acc_ref,
        out_proj,
        dsa=None,
        dcp_phys_ref=None,
        dcp_log_ref=None,
        n_local=None,
    ):
        hd, h = self.hd, self.heads
        if self.early_kv and self.dcp_lanes == 1:
            self.start_kv(caches, which, pages_ref, kv_len, kv_buf, sems)
        self._dsa_begin(
            dsa,
            which=which,
            pages_ref=pages_ref,
            kv0=kv_len,
            dcp_phys_ref=dcp_phys_ref,
            dcp_log_ref=dcp_log_ref,
            n_local=n_local,
        )
        y = w1.matmul(x, prefetched=False)
        q = rmsnorm(bf16(y[:, :1536]), qnorm, self.eps)
        kvc = rmsnorm(bf16(y[:, 1536:2048]), kvnorm, self.eps)
        kpe = bf16(y[:, 2048:2176])  # 64 k_pe + 64 zero columns
        gate = bf16(y[:, self.rep : self.rep + hd])
        select = self._dsa_select(
            dsa,
            x=x,
            y=y,
            q_lora=q,
            which=which,
            pages_ref=pages_ref,
            kv_len=kv_len,
            dcp_phys_ref=dcp_phys_ref,
            dcp_log_ref=dcp_log_ref,
            n_local=n_local,
        )
        new_row = jnp.concatenate([kvc, kpe], axis=1).astype(jnp.bfloat16)  # [1, 640]
        qq = bf16(qb.matmul(q.astype(jnp.bfloat16), prefetched=False))
        qn, qp = qq[:, :hd], qq[:, hd:]
        qn = qn.reshape(h, 128).astype(jnp.bfloat16)
        ql = jnp.concatenate(
            [
                jax.lax.dot_general(
                    qn[i : i + 1], wkc_ref[i], DN, preferred_element_type=jnp.float32
                )
                for i in range(h)
            ],
            axis=0,
        ).astype(jnp.bfloat16)
        self._dsa_ready()
        if self.skip_core:
            if self.early_kv and self.dcp_lanes == 1:
                self._wait_block(
                    caches,
                    which,
                    kv_buf,
                    sems,
                    pages_ref,
                    0,
                    (kv_len + PAGE - 1) // PAGE,
                )
            o_lat = jnp.zeros((h, LATENT), jnp.float32)
        else:
            with phase("mla_attend"):
                o_lat = self.attend(
                    ql,
                    qp.reshape(h, 128).astype(jnp.bfloat16),
                    new_row,
                    caches,
                    which,
                    pages_ref,
                    kv_len,
                    kv_buf,
                    sems,
                    acc_ref,
                    started=self.early_kv and self.dcp_lanes == 1,
                    select=select,
                    dcp_phys_ref=dcp_phys_ref,
                    dcp_log_ref=dcp_log_ref,
                    n_local=n_local,
                )
                self.write_new(
                    new_row, caches, which, pages_ref, kv_len, kv_buf, word_ref, wsem
                )
                self._dsa_finish(select)
        o_lat = o_lat.astype(jnp.bfloat16)
        attn = jnp.concatenate(
            [
                jax.lax.dot_general(
                    o_lat[i : i + 1], wvc_ref[i], DN, preferred_element_type=jnp.float32
                )
                for i in range(h)
            ],
            axis=1,
        )
        gated = bf16(bf16(attn) * bf16(jax.nn.sigmoid(gate)))
        with phase("attn_ar"):  # o_proj stream + its reduction
            return out_proj(gated.astype(jnp.bfloat16), oproj)

    def kernel(self, *refs):
        """Inputs: meta, pages, x, q_norm, kv_norm, w_kc, w_vc, w1, q_b, o_proj[, w1_s, q_b_s, o_proj_s],
        cache; outputs: out, cache (aliased); then scratch."""
        fp8 = self.relax.dense_fp8
        n_in = 14 if fp8 else 11
        (
            meta_ref,
            pages_ref,
            x_ref,
            qnorm_ref,
            kvnorm_ref,
            wkc_ref,
            wvc_ref,
            w1_hbm,
            qb_hbm,
            oproj_hbm,
        ) = refs[:10]
        scales = refs[10:13] if fp8 else (None,) * 3
        out_ref, cache_hbm = refs[
            n_in : n_in + 2
        ]  # refs[n_in - 1] is the aliased cache input
        scratch = refs[n_in + 2 :]
        me = jax.lax.axis_index("x")
        per = len(stream_scratch(1, 128, self.relax.dense_dtype))
        w1 = bind_stream(w1_hbm, scratch[0:per], scales[0])
        qb = bind_stream(qb_hbm, scratch[per : 2 * per], scales[1])
        oproj = bind_stream(oproj_hbm, scratch[2 * per : 3 * per], scales[2])
        kv_buf, sems, word_ref, wsem, acc_ref = scratch[3 * per : 3 * per + 5]
        ar = self.out.bind(me, scratch[3 * per + 5 :])
        ar.init()
        if self.kv_window:
            self.clear_kv(kv_buf)
        entry_barrier(me, self.topo)

        def run():
            refs = (
                w1,
                qnorm_ref[...],
                kvnorm_ref[...],
                qb,
                wkc_ref,
                wvc_ref,
                oproj,
                [cache_hbm],
                0,
                pages_ref,
            )
            tail = (kv_buf, sems, word_ref, wsem, acc_ref, ar)
            if self.rows > 1:
                out_ref[...] = self.body_rows(
                    x_ref[...], *refs, meta_ref[0], *tail
                ).astype(jnp.bfloat16)
                return
            # Rows one by one through the B1 body at kv lengths kv0 + t: the oracle of ``body_rows``.
            for t in range(x_ref.shape[0]):
                out_ref[t : t + 1] = self.body(
                    x_ref[t : t + 1], *refs, meta_ref[0] + t, *tail
                ).astype(jnp.bfloat16)

        if self.repeat == 1:
            run()
        else:

            @pl.loop(0, self.repeat)
            def _(i):
                run()

    def build(self, mesh, cache_shape, n_rows: int = 1):
        """Per-rank inputs in ``kernel`` order: meta [1] (kv_len), pages [n], x, norms, w_kc, w_vc, w1, q_b,
        o_proj[, their column scales], cache."""
        from jax.sharding import PartitionSpec as P

        spaces = (
            ["smem", "smem"]
            + ["vmem"] * 5
            + ["hbm"] * (7 if self.relax.dense_fp8 else 4)
        )
        call = pl.pallas_call(
            self.kernel,
            out_shape=(
                jax.ShapeDtypeStruct(
                    (max(n_rows, self.rows), self.hidden), jnp.bfloat16
                ),
                jax.ShapeDtypeStruct(cache_shape, jnp.bfloat16),
            ),
            in_specs=[
                pl.BlockSpec(
                    memory_space={
                        "smem": pltpu.SMEM,
                        "vmem": pltpu.VMEM,
                        "hbm": pltpu.HBM,
                    }[s]
                )
                for s in spaces
            ],
            out_specs=(
                pl.BlockSpec(memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pltpu.HBM),
            ),
            scratch_shapes=self.scratch(),
            input_output_aliases={len(spaces) - 1: 1},
            compiler_params=pltpu.CompilerParams(
                collective_id=self.collective_id, vmem_limit_bytes=64 * 1024 * 1024
            ),
        )

        def local(*args):
            out, cache = call(*[a[0] for a in args])
            return out[None], cache[None]

        spec = P("x")
        return jax.jit(
            jax.shard_map(
                local,
                mesh=mesh,
                in_specs=(spec,) * len(spaces),
                out_specs=(spec, spec),
                check_vma=False,
            )
        )
