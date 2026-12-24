# SPDX-License-Identifier: Apache-2.0
"""Static descriptions of the compiled Muse programs: MKConfig (decode megakernel step) and
PFConfig (prefill program), over their shared MuseGeometry."""

import math

import jax.numpy as jnp
import msgspec

from sglang_tpu.megakernels.muse_megakernel.common.consts import (
    FP4_PACK,
    LANE,
    QBLOCK_SIZES,
    UNSHIFTED_MAX,
)
from sglang_tpu.megakernels.muse_megakernel.common.plan import (
    compact_buckets,
    dense_tiles,
    expert_units,
    fold_fits,
    fold_groups,
    owner_window_rows,
)
from sglang_tpu.megakernels.muse_megakernel.common.tables import (
    swa_window_entries,
    table_entries_padded,
)


class MuseGeometry(msgspec.Struct, frozen=True, kw_only=True):
    """Per-device model geometry and step rows, shared by the decode and prefill programs."""

    hidden: int
    head_dim: int
    q_heads: int  # per device
    kv_heads: int  # per device
    n_layers: int
    n_experts: int
    top_k: int
    expert_hidden: int
    tp: int
    rms_eps: float
    post_eps: float
    scale_query_by: float
    attn_scale: float
    router_mult: float
    route_scale: float
    router_eps: float
    window: int
    global_layers: tuple  # NoPE + full attention
    capture_layers: tuple  # aux hidden-state layers for the draft model
    rows: int  # padded token rows of the step
    # [lo, hi) fp4 layer ranges whose expert slabs arrive stacked ([hi - lo, E, ...] per slab),
    # so the rolled loop picks a range by a small compare tree and indexes the layer in it
    expert_groups: tuple = ()
    # TpuUnifiedSWAKVPool: layer -> shared physical KV buffer (0..B-1) and SWA page group
    # (0..M-1); empty for one KV buffer per layer and a single SWA page table
    kv_buf_map: tuple = ()
    swa_group_map: tuple = ()

    @property
    def n_kv_buffers(self) -> int:
        return max(self.kv_buf_map) + 1 if self.kv_buf_map else self.n_layers

    @property
    def n_swa_groups(self) -> int:
        return max(self.swa_group_map) + 1 if self.swa_group_map else 1

    def layer_kv_buf(self, layer: int) -> int:
        return self.kv_buf_map[layer] if self.kv_buf_map else layer

    def layer_swa_group(self, layer: int) -> int:
        return self.swa_group_map[layer] if self.swa_group_map else 0

    def validate_kv_maps(self) -> None:
        if self.kv_buf_map:
            assert len(self.kv_buf_map) == self.n_layers
            assert set(self.kv_buf_map) == set(range(self.n_kv_buffers))
        if self.swa_group_map:
            assert len(self.swa_group_map) == self.n_layers
            assert all(self.swa_group_map[l] == 0 for l in self.global_layers)

    @property
    def q_dim(self) -> int:
        return self.q_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def qkvg_dim(self) -> int:
        return 2 * self.q_dim + 2 * self.kv_dim

    def use_rope(self, layer: int) -> bool:
        return layer not in self.global_layers


class MKConfig(MuseGeometry, frozen=True, kw_only=True):
    """Static description of one compiled megakernel (model geometry + step shape)."""

    inter_local: int
    expert_kinds: tuple  # per layer: "fp4" | "fp8"
    page_size: int
    pages_per_seq: int
    n_pages_entries: int  # length of the flattened page tables
    max_position: int  # rope table rows
    rows_per_req: int  # 1 at decode, the verify block at target-verify
    n_req: int  # requests in the bucket
    bf16_collectives: bool = False  # Leave expert Y packing under y_quant.
    pool_padded_head_dim: int = 128
    # streaming
    tile_k: int = 1024
    tile_n: int = 1152
    # dense weight stream: ring slots (must divide the per-layer tile count) and issue depth
    ring_slots: int = 11
    stream_depth: int = 10
    # expert slots = expert_depth + 1, sized for fp4 slabs; fp8 layers use adjacent slot pairs
    expert_depth: int = 3
    # expert depth the SAL KV ring is sized by (0: expert_depth); a deeper expert ring keeps the
    # tuned KV ring (and its own fp8 chunk VMEM) this way
    kv_ring_depth: int = 0
    # fp4 experts used by at most this many live (row, slot) pairs (0, 1, 2, 4 or 8) run the
    # exact fp8 block-diagonal dot on just those rows, padded up to the next power of two;
    # busier experts dequantize to bf16 for all rows
    compact_rows: int = 8
    # K chunk of the block-diagonal dot; 128-256 beat 512 at 2-8 rows
    blockdiag_kc: int = 256
    # explicit compact row buckets (ascending, e.g. (1, 2, 3, 4)); empty: powers of two up to
    # compact_rows. The MXU streams 16 rows per bucket row, so a tighter bucket is cheaper.
    compact_arms: tuple = ()
    # router top-k by k rounds of row max (_topk_iter) instead of per-row ranks
    topk_iter: bool = False
    # fp4 experts: every other iteration issues the next two experts in one layer-branch walk
    # (~0.03 us per expert less). Its looped leaves grow the expert loop's code: with per-layer
    # expert operands (62 leaves) the loop no longer fits the instruction memory.
    ex_issue_pairs: bool = False
    # qblock fp4: the few-row (or unsplit) loop runs two compact experts per arm (one basic
    # block), so the second's pushes hide the first's MXU drain and y quantization
    ex_pair: bool = False
    # ex_pair, row-tiled: pairs may start at an odd expert (its even partner issues its DMA
    # pair after the arm), so owner-block groups leave no odd-start singles
    ex_pair_odd: bool = False
    # ex_pair, row-tiled R >= 256: also pair 9..16-row experts (staged ex_p16)
    ex_pair16: bool = False
    # profiling only: fp4 expert arms skip their dots (y = 0), for an HBM-only expert loop
    ex_nocomp: bool = False
    # in a step of at most few_rows_max rows (n_req * rows_per_req), the o-proj all-reduce is one
    # gather of those rows' partials (one latency phase instead of two) and the ffn-output
    # gather ships only those rows
    single_row_coll: bool = True
    # one gather ships every live row to every peer: it trades bytes for a latency phase
    few_rows_max: int = 2
    fp4_chunk_words: int = 128
    chunk_pages: int = 2
    # the KV ring holds 2 * kv_group chunks; each consumed pair of slots is refilled kv_ring
    # chunks ahead
    kv_group: int = 4
    # Pool rows hold every local KV head side by side in one pool_padded_head_dim-lane row
    # (kv_heads * head_dim == pool_padded_head_dim) instead of one zero-padded row per head:
    # half the KV bytes and attention work at head_dim 64. The serving pool must match.
    kv_packed: bool = False
    # distinct experts, their (row, slot) groups and the y-block ends from vector ops and one
    # DMA to SMEM instead of scalar SMEM loops
    vec_route: bool = True
    # Attention without a running max: q and k are RMS-normalized per head, so |score| <=
    # scale_query_by * head_dim * attn_scale (~44 for Muse) and p = exp(score) with its row sums
    # stays far inside f32 range: no max, shift or rescale. The queries carry attn_scale, exact
    # when it is a power of two (validate()).
    attn_unshifted: bool = False
    # With attn_unshifted: the queries carry attn_scale * log2(e), rounded to bf16 once from f32
    # (a different rounding of q than bf16(q) * attn_scale, same size), so p = exp2(score)
    # without a multiply per score.
    attn_exp2: bool = False
    # SEQ_ALONG_LANE pools (TpuSeqAlongLaneKVPool): a page block is [2 * kv_heads, head_dim // pk,
    # pk, page_size], slots [K_h0, V_h0, K_h1, ...], tokens on lanes, pk head dims per 32-bit word.
    # Attention reads K and V as [kv_dim, tokens]; kv_write_call merges new token columns into pages.
    kv_sal: bool = False
    kv_sal_fp8: bool = False
    # fp8 SAL: 1 feeds the cached K to the MXU as fp8 (a mixed bf16 x fp8 dot, exact), 2 also V
    sal_fp8_dot: int = 0
    # Global-layer clean chunks run software-pipelined: one loop iteration scores attn_streams
    # chunks (QK, exp) while it multiplies the previous attn_streams chunks' probabilities by V,
    # which go through VMEM; the ring (kv_group >= attn_streams) is refilled one iteration ahead.
    attn_pipe: bool = False
    attn_streams: int = 4
    # ship each finished wo column tile to its reduce-scatter owner during the o-proj matvec
    o_rs_streamed: bool = True
    # with o_rs_streamed: each device streams the wo column tiles from its next peer's block on,
    # its own block last, so the last remote block leaves one tile before the matvec ends
    o_rs_rotate: bool = True
    # experts run owner block by owner block (own rows last); a block's expert partials leave
    # for their reduce-scatter owner once its last expert is done (each (row, slot) is still
    # written by one expert: same values)
    y_block_send: bool = True
    # peer order of a round's sends: "ring" (me+1, me+2, ...) or "xor" (me^1, me^2, ...; ring
    # unless tp is a power of two)
    coll_order: str = "xor"
    # Not bit-exact. The unpooler all-gather folds into the next layer's qkvg matvec: the
    # attention-input RMS is a per-row scalar, so qkvg = r * ((alpha x + s_f beta f wp) g) @ W,
    # the x and f parts one stacked dot per K block, each f block consumed as it arrives (own
    # first). The residual stream stays exact; only the qkvg LHS rounding moves.
    fold_f: bool = False
    # Not bit-exact. The o-proj all-gather folds into the pooler and router matvecs the same way.
    fold_o: bool = False
    # > 0: row-tiled program for steps past the base program's VMEM (ported from
    # sglang-torchtpu-mkrows): the residual stream, collective pads and expert outputs live in
    # HBM and every per-row pass runs row_tile rows at a time, so VMEM barely grows with rows.
    row_tile: int = 0
    # row-tiled: rows per dense matmul pass (every pass re-pushes the weight tile to the MXU)
    mv_rows: int = 256
    # row-tiled: rows per pass of a busy expert (each pass dequantizes its slabs again)
    expert_chunk: int = 32
    # optimization flags (all default off on MKConfig; enabled by decode_config)
    ex_opt: bool = False
    tiled_vmem_y: int = 0
    tiled_o_rot: bool = False
    tiled_vmem_pads: bool = False
    # row-tiled VMEM-pads passes run as one loop over row tiles, not unrolled per tile
    tile_loops: bool = False
    # VMEM-Y at 240-256 rows: half-row yrow buffers; several buffers borrow others
    vmem_trim: bool = False
    # row-tiled VMEM pads: the o and f all-gathers go out per row tile as the tile is written
    # and the residual passes wait per tile (needs trim_sems off for the per-tile semaphores)
    pipe_ag: bool = False
    tiled_fold: bool = False
    attn_opt: int = 0
    # pipelined_opt loop carry for > 64 attention rows: 0 one lane-partial row sum per stream
    # (NS x [M, 128]) and 2 accumulators; 1 one row sum (tree-summed per chunk) and one
    # accumulator; 2 one row sum and 2 accumulators
    attn_carry: int = 0
    alias_oy: bool = True
    alias_p: bool = True
    trim_sems: bool = True
    tiled_pair_y: int = 0
    pair_ag: int = 0
    # per-source far-chip relay on pair_ag collectives: 0 off, 1 u_ag, 2 u_ag + pool_ag
    pair_ag_relay: int = 0
    # gate dead ranks (y_block_of_rank(rank) * Rc >= n_live) out of combine and u_ag
    u_live_gate: bool = True
    # trim dead padded rows from row-major collectives (o_rs, o_ag, pool, f):
    # 0 off (full R), 1 R8 = ceil(live_max / 8) * 8 (TPU 8-sublane aligned)
    dead_row_trim: int = 1
    # flush the first N held next-layer wqkvg refills right after expert_run (during the
    # HBM-idle y_rs + combine window) when fused u_ag + fold_f holds next-layer refills
    early_qkvg_flush: int = 1
    # compact per-lane e8m0+INT8 residual collectives (o_rs, o_ag, f_ag) aliased in
    # w13[4:6] on row-tiled R <= 64 TP=8 QBLOCK steps (halves wire bytes vs BF16
    # at zero extra VMEM while keeping pad_u layouts untouched)
    compact_hl_e8m0: bool = True
    # combine writes directly into pad_u[me] (drops u_send and the local copy in u_ag)
    alias_u_padu: bool = False
    pair_o_rs: bool = False
    swa_chunk_pages: int = 0
    # global-layer SAL chunks may take their own page-shaped fp8 ring (kv_ring_fp8); the EP
    # decode program keeps them on the expert w13 view (the 4 MiB ring overflows its VMEM)
    allow_kv_ring_fp8: bool = True
    # pages_swa stays in HBM and each step DMAs every request's window of it into SMEM: at
    # 1M context and cc >= 28 the two page tables would crowd the 1 MiB SMEM out
    swa_window_table: bool = False
    attn_col_mask: bool = False
    fold_attn_scale: bool = False
    expert_split: int = 0
    xfull_packed: bool = False
    ex_via_fp8: bool = False
    ex_bd_all: bool = False
    alias_tiled_temps: bool = False
    y_quant: int = 0
    combine_loop: bool = False
    untiled_max_rows: int = 128
    bd_n_tile: int = 0
    topk_xpose: bool = False
    ex_w2_stage: bool = False
    ex_lhs_fp8: int = 0
    pair_y_stream: bool = False
    # direct y block sends: block g goes out after expert group g's loops, not after a
    # readiness test per expert
    y_send_group_end: bool = False
    sal_kv_split: bool = False
    attn_head_fp8: int = 0
    attn_fp8_qk: bool = False
    attn_tail: bool = False
    alias_oag_f: bool = False
    vmem_limit_bytes: int = 60 * 2**20
    # SGLANG_TPU_MUSE_MK_QBLOCK: fp4 experts requantized to one bf16 scale per qblock K rows
    # (scale rows [0, K / qblock) of the slabs); the dots push raw codes to the MXU
    qblock: int = 0
    # dense weights left out of the ring (an FFN-section hook streams its own copies)
    dense_skip: tuple = ()

    @property
    def coll_row_limit(self) -> int:
        """Static row count transferred by row-major collectives (o_rs, o_ag, pool, f)."""
        if self.dead_row_trim <= 0:
            return self.rows
        live_max = self.n_req * self.rows_per_req
        if self.dead_row_trim == 1:
            # Align up to TPU's 8-sublane VREG/DMA granularity.
            return min(self.rows, -(-live_max // 8) * 8)
        return min(self.rows, live_max)

    @property
    def fold_row_chunk(self) -> int:
        """Rows per resident weight tile pass; zero keeps all rows together."""
        if self.rows < 256:
            return 0
        # BF16 communication pads leave less room for live fold accumulators.
        # At 256 rows, 64-row passes keep four ring slots under 63 MiB on TPU7x.
        return 64 if self.bf16_collectives else 128

    @property
    def g(self):
        return self.q_heads // self.kv_heads

    @property
    def hidden_local(self):
        return self.hidden // self.tp

    @property
    def expert_hidden_local(self):
        return self.expert_hidden // self.tp

    @property
    def n_experts_padded(self):
        return -(-self.n_experts // LANE) * LANE

    @property
    def pool_kv_heads(self):
        return 1 if self.packed_attn else self.kv_heads

    @property
    def packed_attn(self):
        # attention sees one key row per token with every local head side by side
        return self.kv_packed or self.kv_sal

    @property
    def attn_width(self):
        return self.kv_dim if self.packed_attn else self.pool_padded_head_dim

    @property
    def kv_dtype(self):
        return jnp.float8_e4m3fn if self.kv_sal_fp8 else jnp.bfloat16

    @property
    def sal_pack(self):
        return 4 if self.kv_sal_fp8 else 2

    @property
    def sal_words(self):
        # 32-bit word rows of one SAL page block: (slot, word) pairs
        return 2 * self.kv_heads * self.head_dim // self.sal_pack

    @property
    def sal_block(self):
        return (
            2 * self.kv_heads,
            self.head_dim // self.sal_pack,
            self.sal_pack,
            self.page_size,
        )

    @property
    def kv_ring(self):
        if self.kv_sal:  # every chunk the expert w13 slots hold (sal_kv_view)
            return (
                ((self.kv_ring_depth or self.expert_depth) + 1)
                * (self.expert_hidden // FP4_PACK)
                // self.sal_words
            )
        return 2 * self.kv_group

    @property
    def kv_ring_fp8(self) -> bool:
        """Global-layer SAL chunks in their own page-shaped fp8 ring (DMAs need no relayout).

        Needs the global geometry split from SWA; SWA stays on the w13 view (no gain there).
        """
        return self.allow_kv_ring_fp8 and self.kv_sal and self.swa_chunk_pages > 0

    @property
    def swa_kv_group(self):
        """SWA chunks per prefetch group: half the ring counted in SWA sub-slots."""
        return (
            self.kv_ring
            // 2
            * (self.chunk_pages // (self.swa_chunk_pages or self.chunk_pages))
        )

    @property
    def split_rows(self):
        """expert_split's bound on the few-row loop's experts: no larger than its arms."""
        return min(self.expert_split, self.compact_rows)

    @property
    def rows_per_dev(self):
        return self.rows // self.tp

    def _validate_qblock(self):
        if self.qblock not in QBLOCK_SIZES:
            raise ValueError(
                f"SGLANG_TPU_MUSE_MK_QBLOCK={self.qblock}: 0 or one of {QBLOCK_SIZES}"
            )
        for name, k in (
            ("w13 K (expert_hidden)", self.expert_hidden),
            ("w2 K per rank (inter_local)", self.inter_local),
        ):
            if k % self.qblock:
                raise ValueError(
                    f"SGLANG_TPU_MUSE_MK_QBLOCK={self.qblock}: {name}={k} is not a multiple"
                )

    def validate(self):
        assert self.rows % self.tp == 0 and self.rows >= self.tp
        self.validate_kv_maps()
        if self.qblock:
            self._validate_qblock()
        # windows are DMA'd in TABLE_ALIGN-entry units; only the SAL kv write reads them
        assert not self.swa_window_table or (
            self.kv_sal and table_entries_padded(self) >= swa_window_entries(self)
        )
        assert self.n_req * self.rows_per_req <= self.rows
        assert 1 <= self.stream_depth <= self.ring_slots - 1
        assert self.expert_depth >= 1
        assert 0 <= self.kv_ring_depth <= self.expert_depth
        assert self.compact_rows in (0, 1, 2, 4, 8)
        assert self.expert_split in (0, 1, 2, 4)
        assert not self.expert_split or self.vec_route
        arms = self.compact_arms
        assert all(1 <= a < b for a, b in zip(arms, arms[1:] + (1 << 30,)))
        # bf16-packed collective buffers are half the per-device width and must stay lane tiles
        assert (
            self.hidden_local % (2 * LANE) == 0
            and self.expert_hidden_local % (2 * LANE) == 0
        )
        assert (
            not self.kv_packed
            or self.kv_heads * self.head_dim == self.pool_padded_head_dim
        )
        assert not self.kv_sal or (
            not self.kv_packed
            and self.page_size % LANE == 0
            and self.head_dim % (8 * self.sal_pack) == 0
        )
        assert not self.kv_sal_fp8 or self.kv_sal
        # the SAL ring is a view of the expert w13 slots: [chunk, sal_words, chunk tokens]
        assert not self.kv_sal or (
            self.chunk_pages * self.page_size == 2 * self.inter_local
            and (self.expert_depth + 1)
            * (self.expert_hidden // FP4_PACK)
            % self.sal_words
            == 0
        )
        assert self.sal_fp8_dot == 0 or self.kv_sal_fp8
        assert not self.swa_chunk_pages or (
            self.kv_sal
            and 0 < self.swa_chunk_pages < self.chunk_pages
            and (self.chunk_pages % self.swa_chunk_pages == 0)
            and (self.swa_chunk_pages * self.page_size % LANE == 0)
        )
        assert not self.attn_col_mask or self.swa_chunk_pages
        assert not self.fold_attn_scale or math.frexp(self.attn_scale)[0] == 0.5
        # 1.02: bf16 rounding of q and k (1.07: fp8 k); exp(60) * 1M keys * |v| stays under f32 max
        assert not self.attn_unshifted or (
            (1.07 if self.kv_sal_fp8 else 1.02)
            * self.scale_query_by
            * self.head_dim
            * self.attn_scale
            <= UNSHIFTED_MAX
            and (self.attn_exp2 or math.frexp(self.attn_scale)[0] == 0.5)
        )
        assert not self.attn_exp2 or self.attn_unshifted
        assert not self.attn_pipe or (
            self.attn_unshifted
            and self.packed_attn
            and self.attn_streams % 2 == 0
            and self.kv_ring >= 2 * self.attn_streams
        )
        if self.attn_tail:
            assert (
                self.kv_sal
                and self.swa_chunk_pages > 0
                and self.attn_pipe
                and self.attn_opt in (3, 4, 5)
                and (
                    self.q_heads * self.rows_per_req <= 64
                    or (
                        self.attn_head_fp8 >= 1
                        and self.kv_sal_fp8
                        and self.sal_fp8_dot >= 2
                        and self.attn_exp2
                        and self.kv_heads == 2
                        and self.head_dim == 64
                        and self.rows_per_req * self.g <= 64
                        and self.chunk_pages * self.page_size == 1024
                    )
                )
                and self.attn_streams % 2 == 0
                and bool(self.global_layers)
            ), (
                "attn_tail needs the stack2 or joint-head pipelined_opt global-layer loop"
            )
        if self.ex_pair and "fp4" in self.expert_kinds and self.compact_rows > 0:
            assert not self.split_rows or self.split_rows in compact_buckets(self), (
                f"ex_pair: split_rows {self.split_rows} is not a compact bucket"
            )
            nslot = self.expert_depth + 1
            if self.row_tile:
                assert (
                    self.qblock
                    and self.tiled_vmem_y >= 1
                    and self.ex_opt
                    and nslot >= 4
                    and len(expert_units(self)) <= 8
                ), (
                    "ex_pair on row-tiled steps needs qblock, VMEM y and paired expert DMA issue"
                )
            else:
                assert self.qblock and self.ex_issue_pairs and nslot >= 4, (
                    "ex_pair needs qblock fp4 experts and paired expert DMA issue"
                )
        assert self.coll_order in ("ring", "xor")
        if self.fold_f or self.fold_o:
            # arrival-ordered K groups need xor peers; few-row steps gather rows, not blocks
            assert (
                self.tp > 1
                and self.tp & (self.tp - 1) == 0
                and self.coll_order == "xor"
            )
            few = (
                self.single_row_coll
                and self.n_req * self.rows_per_req <= self.few_rows_max
            )
            assert not few
            Hl = self.hidden_local
            for grp in fold_groups(self):
                tiles = [t for t in dense_tiles(self) if t[0] in grp]
                assert all(
                    t[3] % Hl == 0 and (t[3] // Hl) & (t[3] // Hl - 1) == 0
                    for t in tiles
                )
            assert fold_fits(self)
        # sliding-window layers never refill the KV ring: a window's chunks must fit it
        swa_cp = self.swa_chunk_pages or self.chunk_pages
        swa_cpt = swa_cp * self.page_size
        swa_kr = 2 * self.swa_kv_group if self.swa_chunk_pages else self.kv_ring
        assert (self.window + swa_cpt - 2) // swa_cpt + 1 <= swa_kr
        assert not self.row_tile or (
            self.rows % self.row_tile == 0
            and self.row_tile % 16 == 0
            and self.rows % self.tp == 0
            and owner_window_rows(self) <= self.rows
            and not ((self.fold_f or self.fold_o) and not self.tiled_vmem_pads)
            and not (
                self.single_row_coll
                and self.n_req * self.rows_per_req <= self.few_rows_max
            )
            # pair o_rs with streamed Y: one row off by ~25% at layer 3 of the 192- and
            # 256-row numerics cases (deterministic; VMEM Y and plain o_rs pass)
            and not (self.pair_o_rs and self.tiled_vmem_pads and self.tiled_vmem_y == 0)
            and not (
                self.pipe_ag
                and (
                    self.trim_sems
                    or not self.tiled_vmem_pads
                    or self.fold_o
                    or self.fold_f
                )
            )
            and self.expert_chunk % 8 == 0
            and self.expert_chunk >= self.compact_rows
            and self.vec_route
        )
        return self


# ---------------------------------------------------------------- prefill program
# The grid collectives (common.coll.GridColl) route over a 2x2 grid of two-core chips.
PREFILL_TP = 8
# the shared SP dense path's post-attention kernels tile 128 own rows per rank
ROW_ALIGN = 128 * PREFILL_TP


class PFConfig(MuseGeometry, frozen=True, kw_only=True):
    """Model geometry (per device) and chunk shape of one compiled prefill program."""

    # layers whose fp4 experts are block-requantized (SGLANG_TPU_MUSE_MK_QBLOCK): W4A16 MoE
    w4a16_layers: tuple = ()
    # sequence-parallel prefill with whole experts (prefill/spep, EP); else prefill/sptp (TP
    # experts)
    sp: bool = False
    # per layer "fp4" / "fp8": the SP program's expert dot kinds
    expert_kinds: tuple = ()
    # SGLANG_TPU_MUSE_MK_SP_EP_LAYOUT: experts / pool / unpool in decode EP's layout
    sp_ep_layout: bool = False

    def validate(self) -> "PFConfig":
        self.validate_kv_maps()
        if self.tp != PREFILL_TP:
            raise ValueError(
                f"the Muse prefill program runs at TP {PREFILL_TP}, got {self.tp}"
            )
        if self.rows % ROW_ALIGN:
            raise ValueError(
                f"{self.rows}-row extend step: the Muse prefill program needs multiples of "
                f"{ROW_ALIGN} (tpu_compile_tokens)"
            )
        return self
