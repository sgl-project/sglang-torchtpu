# Adapted from vllm-project/vllm-torchtpu (Apache-2.0), commit c78529c; modified.
# Source: src/vllm_torchtpu/megakernel/kimi_k3/config.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernel settings for the Kimi-K3 megakernels.

Kernel modules read their settings from :func:`active` when they are
imported (most settings are module constants), so a non-default config must
be installed with :func:`install` before the first kernel import. Serving and
the standalone tools install overrides before building the program.
"""

import dataclasses
import hashlib
import json
from typing import Any

from sglang_tpu.k3_programs.config import set_active_kernel_config


@dataclasses.dataclass(frozen=True)
class KernelConfig:
    # Decode context parallel attention.
    dcp_group: int = 32
    # Attention data parallelism of the decoder (TP32 / dp heads per DP group
    # of 32 / dp ranks, each with its own rows); needs dcp_group = 32 / dp.
    attention_dp: int = 1
    # Block tables: "local" (vLLM's rank-local DCP tables) or "global" (global
    # page ids).
    dcp_tables: str = "local"
    # MLA decode key tile (tokens per page fold). 2048 is opt-in and applies
    # only to FP8 plain decode at attention_dp=2, dcp_group=16 with 32 rows per
    # DP group (B64); everything else uses 1024.
    mla_decode_ktile: int = 1024
    # Routed experts and weight layout (the pre-shard format).
    expert_gate_up: str = "mxfp4"  # "mxfp4" or "fp8" (reblocked)
    mxfp4_block: int = 2048
    mxfp4_pair_tile: int = 512
    mxfp4_static_tile: int = 0
    # None: 1024 at B96, 512 at power-of-two B1-B128, else unsplit (0).
    mxfp4_dot_tile: int | None = None
    pooled_weights: bool = True
    shared_shards: bool | None = None  # None: at B128
    compact_only: bool = False
    singleton_block: bool | None = None  # None: at B16-B128
    stage_blocks: bool | None = None  # None: at B16-B128
    # 8-row steps: stage a singleton route's active row with one select over
    # the 8-row latent tile instead of a branch per row (the same bits).
    b8_singleton_select: bool = False
    # 8-row steps, grouped MXFP4 routes: an expert pair that is not two
    # singletons and whose experts have at most 4 rows each runs on compact
    # tiles of each expert's rows (both staged by one one-hot [16, 8] x [8, K]
    # product; the source rows without local routes are zeroed first): the
    # paired gate/up's register operands narrowed to 4 rows a tile (as B16's
    # capacity-4 pairs), then each expert's finish on its tile (block-major
    # down, a one-hot selector placing the BF16 rows) instead of the 8-row
    # pair. Busier pairs and the tail keep the 8-row path. Each row's
    # products, scale reductions and sums are unchanged (bit-identical when
    # the routed rows' latents are finite).
    b8_compact_experts: bool = False
    b16_compact_experts: bool = True
    # B16 compact experts: stage each tile's rows with a one-hot [8, 16] x
    # [16, K] product (as B64, B96 and B128 do) instead of a scalar scan of
    # the row bitmask. The source rows without local routes are zeroed first.
    b16_one_hot_staging: bool = False
    # B16-B128 grouped routed experts (compact tiles): one copy of the
    # eight-row passes serves an iteration's pair or tail of experts with more
    # rows than a compact tile (a loop over its one or two experts) instead
    # of three unrolled copies. The same products in the same order; the
    # B16 expert-loop overlay then fits beside the KDA layer's path.
    shared_expert_passes: bool = False
    shared_expert_finishers: bool = True
    compact_overflow: bool = True
    # Grouped routed experts at B8/B16: after routing, one SMEM table holds
    # the ascending expert schedule (ids, row counts, single rows, row masks);
    # the expert loop reads it with scalar loads instead of reducing the
    # pending routes every iteration.
    expert_schedule: bool = False
    b4_attention_gather: bool = True
    # Token-scattered decode attention output projection (attention DP1, 8+
    # rows): the cross-host round carries each host's four-pair FP32 sum
    # rounded to BF16 (half its bytes). Every rank rounds its own host's sum
    # too and adds the four hosts in the same order, so the host copies of a
    # row stay bitwise equal. Changes numerics: one more BF16 rounding.
    attention_host_bf16: bool = False
    # Steps with attention_rank_rows (below): the output projection starts its
    # cross-host round in the layer's KDA or MLA branch, and the decoder waits
    # for it, adds the four hosts' sums and stores the rank's rows after the
    # branches join. The instruction overlay of the post-join code (loaded on
    # demand in the first KDA layer after each MLA layer) then loads while the
    # round is in flight. The same sums in the same order (bit-identical).
    attention_host_round_after_join: bool = False
    # Token-scattered decode attention at 8 and 16 rows (attention DP1, four
    # row owners): each rank of a pair reduces its own half of the pair's rows
    # at full width (the local round gives each rank both column halves' pair
    # partials of its own rows), so the output projection ends without the
    # pair's half-swap. The post-attention mixture runs on those rows, the MoE
    # input gathers from all eight local ranks, and each rank's updated prefix
    # rows reach its pair peer before the MoE output is added. The same sums
    # in the same order (bit-identical).
    attention_rank_rows: bool = False
    # Steps with attention_rank_rows (8 and 16 rows, four row owners): both
    # ranks of a pair hold the same rows before attention, so the gathers of
    # those rows (each layer's attention input, the aux hidden capture and the
    # final norm's rows) take each other pair's rows from the core of the
    # other parity of its chip (rank ^ 2k ^ 1) instead of the same parity
    # (rank ^ 2k): every core-0 rank hears from core-1 ranks and vice versa
    # (in traces same-parity rounds add ~0.8 us to the core-0 ranks' lag
    # behind the core-1 ranks). The same slots and semaphores; the same bits.
    crossed_pair_gathers: bool = False
    # Steps with attention_rank_rows: each layer's gather of the attention
    # input rows (q2) starts its copies before the layer's KDA/MLA branch,
    # and each branch waits for them as its first work (the MLA branch once
    # its q/kv-up, gate and indexer weight copies have started). The MLA
    # branch's entry runs the instruction-overlay handler (its first overlay
    # and the next one's prefetch), which then overlaps the gather instead of
    # following it. The same rows (bit-identical).
    attention_input_gather_in_branches: bool = False
    # Token-scattered decode MoE with the routed and shared reduce-scatters
    # (B6-B28 rows, pooled weights): before the experts only the shared
    # expert's gate/up projection runs; its down projection and the start of
    # the shared reduce-scatter run after the routed send, in the routed
    # reduction's waits (the shared shards leave from spare rows of the
    # shared receive buffer), and the first two expert slots' gate/up copies
    # are issued before their down copies. The same products, sums and
    # rounding points (bit-identical).
    decode_late_shared_down: bool = False
    # Token-scattered decode MoE at 8 rows (rank-pair row owners, both
    # reduce-scatters, expert schedule, pooled weights): the routed
    # reduce-scatter gives each lane its rank pair's tokens, so the pair's two
    # cores on every host hold them after the host round, and rank (host h,
    # core c) projects them through latent-up lane block 2h + c and sends the
    # result straight to the tokens' other owners: no routed all-gather, and
    # the output round replaces the lane-to-owner transpose. The shared expert
    # reduce-scatters to the same (tokens, block) owners, and the latent-up
    # copy starts with the last expert pair. Programs that take it read
    # ``latent_up_tp`` (the latent_up blocks indexed by host and core). The
    # same products, sums and rounding points (bit-identical).
    moe_token_parallel_up: bool = False
    # Steps with moe_token_parallel_up: the expert stream, the expert steal's
    # combine and the routed send run in a loop of one trip (its count read
    # at run time), which the instruction overlays place as one region: the
    # combine and the sends end the expert loop's overlay, so its switch to
    # the next overlay runs while the routed sends are in flight. The same
    # operations in the same order (bit-identical).
    moe_routed_send_in_expert_region: bool = False
    # Steps with moe_token_parallel_up and attention_rank_rows (8 rows): a
    # layer's MoE ends once its output round's seven copies have started, and
    # the next layer's first code (the last layer's: the epilogue's) waits for
    # them, assembles the owned rows and runs the layer's finish (the
    # residual rows and the aux capture). The round's buffer and semaphores
    # are persistent. The loop's back-edge (its instruction-overlay call) and
    # the epilogue overlay's load then run while the round is in flight. The
    # same operations in the same order between the copies (bit-identical).
    moe_output_round_next_layer: bool = False
    # 8-row steps with attention_rank_rows that capture aux hidden states
    # (DSpark verifies): a capture copies the rank pair's rows straight into
    # the aux output of this rank and of its counterpart in each other local
    # pair (the capture gather's peers), staged in the mixture buffer these
    # steps leave unused, on semaphores of its own, instead of gathering the
    # batch's rows and copying them; its copies are waited at the next
    # capture (the last one's after the last layer). One capture block takes
    # the aux slot by layer. The same bytes in the same aux rows
    # (bit-identical).
    aux_capture_in_flight: bool = False
    # 8-row steps with moe_token_parallel_up: both cores of a chip hold the
    # same eight-lane routed sum of their pair's tokens, so only the core-1
    # rank sends it across hosts, to both cores of its chip on each other host
    # (six copies, their send waits after the latent-up product); the core-0
    # ranks only receive (in traces their own cross-host sends and the slower
    # core-0-to-core-0 delivery hold every token owner's output round). The
    # same bits in the same host slots (bit-identical).
    moe_host_round_odd_cores: bool = False
    # 8-row scheduled steal steps (expert_steal with decode_presorted_routing):
    # the second expert pair's initial slab copies start in the expert
    # stream's first iteration, once the first expert's gate/up slabs have
    # landed, instead of with the first pair's at routing, so the first
    # pair's slabs do not share the HBM with the second pair's (in traces the
    # first iteration waits ~0.8 us for its slabs, later ones ~0.2 us). The
    # same slabs into the same slots (bit-identical).
    moe_deferred_second_pair: bool = False
    # Steps with moe_token_parallel_up: the latent-up weight copy starts once
    # the last expert pair's first gate/up slabs have landed instead of at the
    # start of that pair's iteration, so it no longer competes with them (in
    # traces the last iteration waits ~0.8 us for its slabs, middle ones
    # ~0.2 us). The same bytes (bit-identical).
    moe_latent_up_after_slabs: bool = False
    # 8-row token-scattered steps (four rank-pair owners): layer 0's dense MLP
    # sums only each rank pair's two rows (_pair_reduce_rows: every lane sends
    # each local peer just that peer's pair's rows, then the host round on
    # the pair's rows) instead of all eight on every rank and then keeping
    # the pair's (in traces the sum takes ~25 us of the ~41 us dense MLP).
    # The same sums of the same BF16 terms in the same order (bit-identical).
    decode_dense_pair_rows: bool = False
    # Steps with decode_presorted_routing: the shared expert's gate/up product
    # (MXU weight pushes) runs inside the presorted top-k, after its first
    # selection, instead of after the routing: the instruction scheduler can
    # fill the top-k's chain of dependent lane reductions with it (in traces
    # the top-k and plan take ~2.1 us a layer, the product ~0.85 us after
    # them). The same product and activation (bit-identical).
    moe_shared_in_select: bool = False
    # 8-row steps with moe_token_parallel_up and attention_rank_rows (layer 0
    # in the stack): the MoE output round sends each rank's block of its pair's
    # rows with that block of the pair's prefix added (q0's sum) to one core of
    # every chip, core c finishing pairs 2c and 2c + 1 (the residual mixture,
    # snapshots and attention norm, as the owners did); the chip's two cores
    # exchange their four normalized rows, and the core that finished the
    # chip's own pair copies those prefix rows to the other. The attention
    # input gather across chips goes away. Replaces
    # attention_input_gather_in_branches, moe_output_round_next_layer and
    # aux_capture_in_flight on these steps. The same operations on the same
    # values (bit-identical).
    chip_finished_rows: bool = False
    # Serving batches beyond the powers of two, by request count: plain
    # decode and three-draft verifies (e.g. "48" / "12"; multiples of 16 rows
    # take the staged MoE paths).
    extra_plain_batches: tuple[str, ...] = ()
    extra_spec_batches: tuple[str, ...] = ()
    # MLA verify page plan overrides (pages a step, steps in flight; 0: the
    # kernel's choice), for verifies of more than four rows.
    verify_page_span: int = 0
    verify_page_buffers: int = 0
    # More DCP32 verify shapes (rows x rows per sequence, e.g. "16x4,48x4")
    # on the grouped FP8 QK/PV path (mla_dcp.GROUPED_SPEC_SHAPES).
    grouped_spec_extra: tuple[str, ...] = ()
    fused_cache_commit: bool = True
    decode_no_hlo_calls: bool = True  # no deduplicated HLO calls at B8..B128, DP B2/B4
    shard_routing: bool = False
    kda_staged: bool = False
    weight_streams: tuple[tuple[str, tuple], ...] = ()  # (weight, (axis, streams))
    # VMEM and compiler settings.
    vmem_limit_mb: int = 64
    vmem_spill_reserve_mb: float = 5.0
    internal_scratch_kb: int = 0
    bounds_checks: bool = False
    # Prefill attention.
    # Prefill MLA flash tiles (queries x keys per step).
    mla_flash_qtile: int = 1024
    mla_flash_ktile: int = 2048
    # Key/value tiles the prefill MLA flash kernel fetches ahead of the one it
    # folds (1: double buffering). A 512- or 1024-token window streams the
    # prefix in 512-key tiles whose fold is shorter than a DMA's latency; more
    # tiles in flight hide it. The same tiles in the same order (bit-identical).
    mla_flash_prefetch: int = 1
    # A window shorter than mla_flash_qtile (512 tokens) runs as one query
    # tile, so each head streams the prefix once instead of twice. Each query
    # folds the same key tiles in the same order; a stale-maximum rerun
    # (a key block 2**64 above the running maximum) then covers the whole
    # window rather than its half.
    mla_flash_whole_window: bool = False
    # The dense prefill MLA's shared projections (query and KV down
    # projections, their norms, the DSA index keys) on each rank's own rows of
    # the gathered window, then all-gathered, instead of on every row on every
    # rank. The same math for each token; the per-rank head projections and
    # the attention are unchanged.
    prefill_mla_local_projections: bool = False
    # The prefill KDA tile with its large values staged in VMEM: the
    # projections and gates, the conv window (convolved one 128-channel group
    # at a time) and the delta rule's per-chunk inputs, instead of
    # [tile, 3, 3, 128] values (fewer register spills and relayouts). Every
    # element sees the same operations in the same order.
    prefill_kda_tile_staging: bool = False
    # Kimi-K3.1: the prefill's MLA attends each token's DSA top-k (token-split
    # indexer, sparse MLA kernels) instead of every earlier token.
    prefill_sparse: bool = False
    # Kimi-K3.1 decode indexer: slots of its weight stream (wq_b / wk /
    # weights_proj, nine 128 KB chunks a layer; batches up to 8 rows); ten
    # issues every chunk when the MLA layer starts.
    dsa_weight_ring: int = 3
    # Kimi-K3.1 decode selection: once every row's threshold bin holds at most
    # 16 keys over the DCP group, gather them and finish the rounds locally
    # (batches up to 8 rows).
    dsa_gather_finish: bool = False
    # Kimi-K3.1 decode selection: 4-bit key rounds (8: the exact top-k). Fewer
    # select every key at or above the threshold bin's lower bound -- a
    # superset of the top-k, ~2048 + the bin's other keys.
    dsa_select_rounds: int = 8
    # Kimi-K3.1 decode selection, 5-round bin selection of up to 16 rows: the
    # first count round takes 63 coarse thresholds (2^26 apart) and 64 fine
    # ones (2^19 apart) centred on each row's threshold of the previous step
    # (per MLA layer, row and request, carried between steps by the decode
    # ops). When every row's top-k threshold lands in a fine bin one more
    # round finishes (two count exchanges instead of three); otherwise two
    # more rounds, as before. The same thresholds whatever the centres.
    dsa_seeded_window: bool = False
    # Kimi-K3.1 decode attention (grouped FP8 verifies): a step whose rows
    # select at most this many of its tokens (their union) attends only them,
    # gathered into that many slots by a one-hot matmul; busier steps run
    # dense with the mask. 0: always dense.
    dsa_compact_tokens: int = 0
    # Compact verify steps append their gathered tokens to a window of this
    # many slots, folded once when full and at each row's last step (instead
    # of one fold a step). 0: fold every compact step.
    dsa_compact_window: int = 0
    # Grouped FP8 verify folds (compact steps, window flushes, dense steps):
    # each query row's 96-row block of the four-row score tile is masked by
    # that row's own token mask, instead of a [4 x 96, tokens] mask built by
    # a select chain over the row index. The same masked scores.
    dsa_row_block_masks: bool = False
    # Kimi-K3.1 decode attention, DSA verifies of 8-row sequences (B1 x7 and
    # B2 x7: 8 and 16 rows): the DCP attention stages its pages as
    # [span * 512, 640] FP8 buffers in the MXU's native tile (each page DMA
    # retiles a pool block, as attention DP2's plain decode and
    # draft_native_pages do) instead of the pool's [span * 128, 4, 640]
    # blocks, whose loads relayout every tile (the compact steps' one-hot
    # gather, dense steps). The same FP8 bytes in the same token order reach
    # the same products (bit-identical).
    dsa_native_pages: bool = False
    # Kimi-K3.1 decode attention whose query gather leaves during the indexer
    # (unchunked DSA calls, up to 8 rows): the gather wait, the FP8 query
    # unpack and the softmax state reset run inside the selection's second
    # exchange round (between its sends and its wait; seeded window: the
    # round after the window round) instead of at the start of the
    # attention, and the first steps' key copies start once the keys scratch
    # is complete (dsa_exchange_fill: in the first exchange's wait). The same
    # values in the same buffers, earlier.
    dsa_prologue_in_select: bool = False
    # Kimi-K3.1 decode epilogue: commit the step's latent rows and DSA
    # index keys in one kernel (paged._commit_dsa_rows_fused) instead of the
    # latent commit kernel and 48 XLA scatters.
    dsa_fused_commit: bool = False
    # Kimi-K3.1 decode selection scoring loop: slots of the key stage ring
    # (each index page's keys reach the HBM keys scratch through it; a slot's
    # copy is waited this many pages after it starts, so two leave one page
    # step for a copy's latency).
    dsa_stage_slots: int = 2
    # Kimi-K3.1 decode selection scoring loop, selections of up to 8 rows:
    # index pages in flight (0: dsa_dcp.PAGE_SLOTS). The ring's first copies
    # start from a loop (one copy of the issue code whatever the depth).
    dsa_page_slots: int = 0
    # Kimi-K3.1 decode selection, up to 8 rows whose keys fit the count
    # passes' two resident chunks: the scoring loop writes each page's keys
    # straight into that buffer (no stage ring and no copy a page); the count
    # passes read them in place (the first pass copies nothing back from
    # HBM) and the HBM keys scratch is filled by one copy a row, in flight
    # under the exchange rounds. The same keys and thresholds.
    dsa_resident_keys: bool = False
    # Kimi-K3.1 decode selection scoring loop: score the in-flight tokens on
    # a page in one loop over the sequence's tokens (a row's update a step)
    # instead of a branch per (row, token): the same keys in less code.
    dsa_patch_loop: bool = False
    # Kimi-K3.1 decode indexer: plan the selection's steps and start the
    # scoring ring's first index-page copies while the index query/key gather
    # is in flight (neither needs the gathered queries) instead of after it.
    dsa_early_plan: bool = False
    # Kimi-K3.1 decode MLA layers, 8-row verify calls (B1 x7): the index
    # query/key gather leaves right after the indexer's own projections
    # (q-down and its norm, the index heads, the key dims), and the MLA's
    # kv-down projection and norm, q-up, the new row's hand-out and the
    # absorbed queries with their query packet run while it is in flight,
    # instead of before the indexer. The query packet's remote copies still
    # leave once the gather has landed. Numerics: q-down runs alone in a
    # block and sums as without the knob; the compiled kv-down sums its
    # second column tile (latent columns 256-511) as two chains on the two
    # MXUs instead of one, an f32 reassociation that changes about 4e-5 of
    # the new latent rows' BF16 values by one ulp. Other calls keep the
    # knob-off program.
    dsa_gather_overlap: bool = False
    # Kimi-K3.1 decode selection: the step activity writes only the entries
    # the attention reads -- each sequence's first row's steps, up to the
    # longest row's live steps and one more -- instead of every row's steps
    # of the whole block table (the scalar loop ran batch x the table's
    # steps a layer: 8 x 32 at a 1M-context table, for ~11 live steps at
    # 344k). The attention reads the same values (bit-identical).
    dsa_live_activity: bool = False
    # Kimi-K3.1 decode selection, grouped count passes (up to 8 rows a
    # group): the count buffer holds its rows' key chunks an odd number of
    # 8-row tiles apart (a chunk of an even number of tiles padded by 8
    # rows), so a key row's strided load of the 8 rows is two VMEM loads
    # instead of eight (a 1M-context table's 128-row chunk: 64 loads and 56
    # ORs a count block instead of 16 and 8). The same keys and counts.
    dsa_odd_stride: bool = False
    # Kimi-K3.1 decode selection: the first count exchange's wait (its remote
    # copies in flight) runs the work that needs no threshold instead of the
    # end of the rounds: the dense step activity's fill (every attention step
    # marked), each row's own in-flight key and the bin selection's p_tie
    # (lane extractions into SMEM) and the resident keys' copy wait (with
    # dsa_prologue_in_select, then the attention's first key copies). The
    # same SMEM values and copies (bit-identical).
    dsa_exchange_fill: bool = False
    # Kimi-K3.1 decode selection scoring loop: each in-flight token's keys go
    # into its page for all of the sequence's rows with one lane rotation and
    # a masked select (instead of a lane sum per row and token). The same
    # keys (bit-identical).
    dsa_vector_patch: bool = False
    # Kimi-K3.1 decode selection scoring loop, sequences of 4+ rows: on a page
    # holding the sequence's in-flight tokens only the products of its parts
    # (a subpage at 8 rows a sequence, two at 4) below the sequence's last
    # position run (one loop over them); the subpages past it take INT_MIN
    # keys, the value the masked products give them. Other pages keep one
    # straight-line body. The same keys (bit-identical).
    dsa_skip_empty_subpages: bool = False
    # Kimi-K3.1 window centres (dsa_seeded_window) of a one-request step (a
    # verify's rows share their slot): the step reads its centres as the
    # slot's slice of the slot array and writes the kernel's next centres back
    # as that slice in place (dsa_dcp.gather_centres_slot /
    # scatter_centres_slot), row-major in and out of the decode kernel (row
    # b's MLA layer m at b * 24 + m, the slot array's byte order), instead of
    # a per-row gather, two transposes and a scatter. The same values
    # (bit-identical).
    dsa_centres_slot_slice: bool = False
    # Kimi-K3.1 decode, the MLA DCP attention's query gather (sent during the
    # indexer: queries_sent) in two stages when > 0: each rank sends its query
    # slot to its lane on the three other hosts, and at this scoring step of
    # the indexer it forwards its lane's four slots to the host's seven other
    # lanes (DcpAttention.query_relay). Every slot crosses to each other host
    # once instead of to each of its eight ranks: the one-shot gather's
    # cross-host bytes, bound by the middle z cut, outlast the scoring and
    # slow the selection's first count exchange. The same slots
    # (bit-identical).
    dcp_query_relay_step: int = 0
    # MLA DCP combine of unchunked one-group calls with three heads a rank
    # (B1, B4, B8 and the 8-row verifies) in two stages: the chip's two
    # cores (members 2k, 2k + 1) first merge their partials on-chip, each
    # core for the owners of its parity, then send each owner one merged
    # partial per chip -- half the cross-chip combine bytes. Merged partials
    # round to BF16 once more.
    dcp_pair_combine: bool = False
    # dcp_pair_combine's stage two (the cross-chip sends): each merged
    # partial leaves as its 512 latent lanes plus two lse rows -- its packet
    # rows' log-sum-exp high and low BF16 parts lane-major in the first two
    # rows of lanes 512:640 -- two copies on the same semaphores, instead of
    # all 640 lanes (126 of them zero): at 24 packet rows (B1 x7) 784
    # instead of 960 granules a packet, 18% fewer cross-chip combine bytes.
    # The owner reads its partials' log-sum-exps from those rows. The same
    # values and merge order (bit-identical).
    dcp_pair_lse_rows: bool = False
    # DCP attention step loop: power-of-two divisions and remainders of
    # positions, pages and steps as arithmetic shifts and masks (floor
    # division for every int32, without the sign fixups), and the step that
    # writes a verify sequence's cached rows found once before the loop
    # instead of from its positions every step. Bit-identical.
    dcp_shift_scalars: bool = False
    # FP8 query packets (DCP query gather): unpack only the last 128-lane
    # tile through 32-bit lanes (the scale's bytes, the zeroed pad lanes);
    # lanes 0:512 pass through as bytes. The same query bytes and scale bits.
    dcp_query_tail_unpack: bool = False
    # Decode layer loop: test KDA first in the layer-type branch, so the
    # instruction overlays place the post-join code for the 68 KDA layers.
    decode_kda_branch_first: bool = True
    # Decode MLA layers with the DSA indexer (attention DP1): run the q/kv
    # projections, the new row's hand-out and the selection inside a loop of
    # one trip (the trip count is read at run time). The instruction overlays
    # then hold the MLA code in two overlays split at that loop, and the one
    # the KDA path prefetches fits in IMEM beside the KDA path's code. The
    # same operations run in the same order (bit-identical).
    decode_mla_prefix_region: bool = False
    # Decode MLA layers (attention DP1): the new rows' hand-out copies for the
    # cache commit start as soon as q6 has written the rows and are waited in
    # q8, after the attention, instead of starting and waiting back to back
    # there. Nothing writes the rows in between (bit-identical).
    decode_mla_early_handout: bool = False
    # 8- and 16-row decode steps: keep the small embedding all-reduce on the
    # TensorCore instead of the SparseCore collective offload.
    decode_tc_all_reduce: bool = False
    # Decode steps of up to 32 rows (the DSpark verifies included): the rank
    # holding a token's embedding row reads it and sends it to the other
    # ranks in one kernel (kernels.token_kernels.owner_embedding) instead of
    # the local gather and the FP32 psum of the rows. The psum adds the
    # owner's BF16 value to zeros, which only turns -0.0 into +0.0; the
    # kernel's one-hot row sum does the same (bit-identical).
    decode_embedding_broadcast: bool = False
    # Decode steps of up to 32 rows (the DSpark verifies included): every rank
    # holds the whole [V, hidden] BF16 embedding table (family
    # "embedding_full", all-gathered from the vocabulary shards once at load:
    # +2.19 GiB a rank) and reads its rows locally
    # (kernels.token_kernels.local_embedding): no barrier and no sends. Its
    # one-hot row sum turns -0.0 into +0.0, as the owner broadcast and the
    # psum do (bit-identical). Takes precedence over
    # decode_embedding_broadcast.
    decode_embedding_replicated: bool = False
    # DSpark verify ops: the greedy decisions (each row's vocabulary argmax,
    # the accepted count and the bonus token) in one kernel with a single
    # exchange of per-shard maxima (kernels.token_kernels.greedy_decisions)
    # instead of jnp.argmax, an all_gather and ~20 small XLA ops. The same
    # first-index maxima and lowest-rank ties, NaN counting as the maximum
    # (bit-identical decisions).
    verify_greedy_kernel: bool = False
    # Kimi-K3.1 DSpark verify ops (attention DP1, with dsa_fused_commit): the
    # accepted KDA states, latent rows and DSA index keys commit in one
    # kernel (paged.commit_verify_tail) instead of the KDA state commit and
    # the fused DSA commit. It builds the FP8 latent rows from the decoder's
    # BF16 handoff in VMEM (no XLA convert, slices and concatenation) and
    # runs the DSA commit under the first KDA post-state's reads. The same
    # bytes (bit-identical).
    verify_fused_tail: bool = False
    # With verify_fused_tail: the commit's copy of each accepted KDA post-state
    # (HBM -> VMEM -> HBM, 69 layers of [3, 128, 128] FP32 a bank) moves in this
    # many chunks along the layers, each written back once it has landed, so
    # the writes overlap the reads (0 or 1: one read, then one write). The
    # same bytes (bit-identical).
    verify_tail_state_chunks: int = 0
    # 16-row decode steps: records in the instruction-overlay allocation table
    # (XLA's xla_tpu_overlay_allocation_table_size; 0: the compiler's 10). At
    # 16 rows the KDA layers' overlays are larger than IMEM. With 2 records
    # the overlay handler skips the back-edge prefetch of the first MLA
    # overlay, so on KDA layers it prefetches the experts overlay while the
    # post-join code runs instead of loading it on demand. Only the prelude's
    # overlay handler changes; the program's code is the same.
    decode_b16_overlay_table: int = 0
    # MLA DSpark drafts with more than two heads a rank (Kimi-K3.1's): hold
    # o_proj whole in VMEM at up to 8 rows and down_proj at up to 16 (attention
    # DP1) instead of streaming them one 896-column chunk at a time.
    draft_whole_weights: bool = False
    # MLA DSpark single-request draft op (attention DP1): the fused draft
    # kernel reads the verify's packed ids and the decisions directly (scalar
    # prefetch) and the layer-norm stacks as [layers, width] (no relayout
    # copies); one commit kernel reads the rows' positions and block table
    # from the ids, writes each latent tile its rows touch once
    # (paged.commit_draft_rows) and computes the step's emitted tokens, next
    # ids and control state. The op runs two kernels and one convert instead
    # of ~35 small XLA ops. The same integers and cache bytes (bit-identical).
    draft_fused_epilogue: bool = False
    # draft_fused_epilogue's scalar copies (the output vector, the next ids'
    # block tables and the control state; all a request's table entries
    # whatever its context): this many words a loop iteration (0 or 1: one).
    # A word an iteration pays the loop's exit test and branch: 7-8 bundles a
    # word, ~7.2K a step at a 1M-context table (8 x 64 entries in the ids).
    # The same words.
    draft_epilogue_unroll: int = 0
    # DSpark verify operand packing (DecodeOps._build_verify_metadata: the
    # ids, the plan rows and the verify modes in one operand) folded into the
    # op before the verify: the MLA single-request draft op also returns the
    # next verify's packet with verify mode 1 (a continuing request whose
    # plan is unchanged and whose scheduler took all eight rows verifies
    # from it), and the batched enter op returns its packet beside the ids.
    # One small program fewer a step; the same packet (bit-identical).
    draft_verify_packet: bool = False
    # MLA DSpark single-request steps (attention DP1): the verify and the
    # draft after it run as one op, one program a step instead of two (no
    # program boundary between the verify's last kernel and the draft
    # kernel). The op takes both ops' operands (the target's LM head and
    # embedding once), packs the verify operand from the ids, the control and
    # the verify mode itself (no packing op, so draft_verify_packet acts on
    # the batched path only), donates both ops' pools and returns both ops'
    # outputs except the verify's logits, aux hidden states and decisions,
    # which stay inside (Kimi-K3.1's window centres, dsa_seeded_window, like
    # the verify's: operand, donated, output). First-step drafts still run
    # the draft op alone before a request's first verify. The same kernels
    # on the same operands (bit-identical).
    draft_with_verify: bool = False
    # MLA DSpark drafts' two-stage DCP combine (host merge, then cross-host;
    # mla_dcp.DcpAttention.host_combine) with a core-pair stage first on a
    # call's last chunk (an earlier chunk's stage one is in flight under the
    # next chunk's pages), as dcp_pair_combine does for the decoder: each
    # core sends its chip mate the partials of the owners on the mate's
    # parity's lanes (on-chip) and merges the two partials of each owner on
    # its own parity's, so stage one sends one merged partial a chip instead
    # of one a core -- half its cross-chip bytes within the host. The
    # pair-merged partials round to BF16 once more (numerics change).
    draft_pair_combine: bool = False
    # MLA DSpark drafts: the LM head streams through six chunk slots instead
    # of two -- the gate / up buffers' halves join the two scoped ones once
    # the last layer's gate and up products have read them, and the first
    # four chunks start right then (under the last down_proj all-reduce).
    # The same products in the same order (bit-identical).
    draft_lm_prefetch: bool = False
    # The Qwen3-style DSpark draft's RoPE tables in BF16 (kernels.dspark
    # DraftConfig.rope_bf16): the same drafts, half the tables' HBM.
    draft_rope_bf16: bool = False
    # First-step drafts (SGLANG_TPU_K3_PROGRAM_OPT_FIRST_STEP_DRAFTS) for the
    # Qwen3-style DSpark ring draft too: the prefill keeps each finishing
    # prompt's last-position aux streams beside the ring it writes.
    ring_draft_first_step: bool = False
    # KernelConfig.draft_with_verify for the ring draft too: its single-request
    # op runs inside the verify's (DecodeOps._build_verify_draft).
    ring_draft_with_verify: bool = False
    # The ring draft kernel starts its LM head's first chunk loads in its last
    # layer, under the down projection's reduction (DraftConfig.lm_prefetch).
    ring_draft_lm_prefetch: bool = False
    # The ring draft's q projection and head_place stored padded to 256 columns
    # per rank (DraftConfig.q_padded): no per-call relayout copies of them.
    ring_draft_q_padded: bool = False
    # The ring draft's single op builds its emitted tokens, next ids and control
    # state with one masked select each (draft.lean_epilogue).
    ring_draft_lean_epilogue: bool = False
    # The ring draft's per-layer norm weights uploaded [layers, width]
    # (DraftConfig.flat_norms): no per-call re-tiling copies of them.
    ring_draft_flat_norms: bool = False
    # The ring draft kernel writes the ring to a fresh output buffer instead of
    # its aliased input (DraftConfig.ring_fresh): no copies around the call.
    ring_draft_ring_fresh: bool = False
    # The ring draft kernel stops its Markov chain one slot early: that slot's
    # draft is never verified (DraftConfig.markov_trim).
    ring_draft_markov_trim: bool = False
    # The ring draft's single op inside the verify's (ring_draft_with_verify)
    # ends in one small kernel without collectives (dspark.single_epilogue):
    # the draft kernel reads the ring without writing it back and returns its
    # new context rows, which the epilogue writes into the donated ring with
    # their positions, in place, and it builds the emitted tokens, next ids and
    # control state (draft.lean_epilogue's values) instead of XLA's small ops.
    # XLA copies a collective kernel's outputs that are its op's, and the
    # donated ring and positions with them. The draft kernel also takes the
    # ids and the decisions as its scalar operands. The same ring, positions
    # and outputs (bit-identical).
    ring_draft_epilogue_kernel: bool = False
    # With ring_draft_epilogue_kernel: the verify-and-draft op runs no greedy
    # decisions kernel. The draft kernel already gathers every verify row's
    # target (its 31-peer argmax round); it matches the verify's draft tokens
    # against them (its count and bonus, sampling.verify_acceptance's greedy
    # decisions) and the KDA and cache commits follow it with its decisions.
    # Fixed counts (cold rows, synthetic draws) and sampled requests'
    # decisions reach the draft as before. The same decisions for finite
    # logits (bit-identical).
    ring_draft_decides: bool = False
    # The ring draft kernel's anchor rows: the owner of each request's anchor
    # (its vocabulary shard) sends the row to the 31 peers in the prologue and
    # waits for those sends at the kernel's end instead of right there (the
    # wait is a round trip to the farthest peer on the owner's path to the
    # fc all-reduce, which every rank then waits for). The same rows
    # (bit-identical).
    ring_draft_anchor_late_wait: bool = False
    # With decode_embedding_replicated and ring_draft_with_verify: the ring
    # draft kernel reads each request's anchor row from the decoder's
    # replicated [V, hidden] embedding (an operand of the verify's op), on
    # every rank, instead of the anchor's owner sending it to the 31 peers
    # (31 copies of its 14 KB row from one rank, on the path to the fc
    # all-reduce). The same rows (bit-identical).
    ring_draft_local_anchor: bool = False
    # MLA DSpark drafts with FP8 pools: the DCP attention stages its pages as
    # [span * 512, 640] in the MXU's native tile (each page DMA retiles a pool
    # block, as attention DP2's plain decode does) instead of the pool's
    # [span * 128, 4, 640] blocks, whose loads relayout every tile before QK.
    # The same FP8 bytes in the same token order reach the same products
    # (bit-identical).
    draft_native_pages: bool = False
    # MLA DSpark drafts: the DCP attention runs each sequence's page steps
    # but its last without the visibility mask and the stale-token zeroing
    # (every token of an earlier step is visible; the last step, peeled from
    # the loop, keeps both), and its probability-value products accumulate
    # without the 1/256 of their scaled FP8 probabilities, which is applied
    # once before the normalization (a power of two: the accumulator holds
    # exactly 256 times its value at every step). Bit-identical.
    draft_step_trims: bool = False
    # MLA DSpark drafts holding down_proj whole (draft_whole_weights: up to 16
    # rows at attention DP1; larger calls keep today's prologue, as VMEM
    # requires): the kernel prologue starts from the caller's forced
    # acceptance decisions (every serving path passes the verify's count and
    # bonus): the anchors' w1 / RoPE / embedding rows and the first layer's
    # q_b / w_uk are copied before the start barrier; then the anchor rows'
    # broadcast, the first layer's q_a | kv_a tile exchange and its queries
    # run first. The context path runs under the first layer's attention:
    # the fc products under its tile exchange and query gather, their host
    # reduction and gather under the query gather, and (one request) the
    # context rows' kv_a tile exchange, latents and keys once its partials
    # have left; later layers build their block keys under their query
    # gather. The first layer's other weight copies start once the fc halves
    # have landed. The Markov w2t moves into the down buffer after the last
    # layer's down products (its own buffer's VMEM holds the fc scope). The
    # acceptance exchange (only the output vector's target / margin lanes
    # then read it) runs on its own semaphores and is awaited at the LM head.
    # Calls whose decisions are not all forced run the acceptance first, as
    # before. The same operations on the same operands (bit-identical).
    draft_prologue_overlap: bool = False
    # MLA DSpark drafts holding o_proj whole (draft_whole_weights: up to 8
    # rows at attention DP1): after the last layer's o_proj products, this
    # rank's vocabulary rows of the Markov w1 are copied into the o buffer;
    # each Markov slot's exchange packet carries the rank's best token's w1
    # row, so the next slot's bias reads the winner's row from the packets
    # instead of copying it from HBM after the exchange (a slot without a
    # winner, NaN scores, copies token 0's row as before). The same w1 bits
    # in the same products (bit-identical).
    draft_markov_rows: bool = False
    # Decode MoE router (weight arena, unsharded top-k): every rank copies and
    # projects both router halves, its own and its pair peer's (14 MiB of
    # arena instead of 7), instead of exchanging score halves with the peer.
    decode_router_both_halves: bool = False
    # Decode MoE at 8 and 16 rows with both router halves (attention DP1):
    # the top-16 sorts each lane's seven candidates once and then takes one
    # cross-lane max per selection instead of an argmax and a lane gather
    # (any selection with an equal score, a NaN or a subnormal reruns
    # today's argmax loop, so the experts, probabilities and sum order stay
    # the same); the latent all-gather starts right after the router
    # products; with the expert steal the plan stays in vectors, its scalars
    # and the first experts move to the scalar unit in one batch and the
    # first pair's gate/up copies start right after the top-k. Bit-identical.
    decode_presorted_routing: bool = False
    # With decode_presorted_routing (8 and 16 rows, pooled weights, attention
    # DP1): each layer's latent-down copy starts during its attention, into
    # its region-B storage once that is free (KDA layers: after the state
    # reads start; MLA layers: after q-up, whose weight that storage held),
    # instead of at MoE entry, and the MoE runs the latent product and the
    # latent all-gather's 31 sends before the router products instead of
    # after them. The same bytes in the same products (bit-identical).
    decode_latent_down_prefetch: bool = False
    # Decode KDA input (q|k|v|g|b) and output projections as FP8 e4m3 with one
    # FP32 scale per output column (amax / 448), converted from the pre-shard
    # at load (attention DP1). The activations stay BF16; the products run on
    # the MXU's FP8 weight path. The decay-gate projections stay BF16. The
    # prefill keeps its own BF16 input projection (colocated programs no
    # longer share it). Changes numerics: weight quantization.
    kda_fp8_projections: bool = False
    # Decode MoE router as FP8 e4m3 with one FP32 scale per expert column
    # (amax / 448), converted from the pre-shard at load (attention DP1):
    # each router copy moves half the bytes (both halves: 7 MiB of arena
    # instead of 14) and each product runs on the MXU's FP8 weight path. The
    # activations stay BF16, the products accumulate in FP32 and the scales
    # multiply them before the sigmoid. The prefill keeps its own BF16 router
    # (colocated programs no longer share it). Changes numerics: weight
    # quantization, so near-tied experts can change places.
    decode_router_fp8: bool = False
    # Decode weights in shapes XLA passes to the megakernel without a relayout
    # copy (attention DP1), converted at load: the BF16 norm stacks
    # (attn_norm, ffn_norm, m_qnorm, m_knorm [layers, 1, width] and
    # final_norm) as FP32, and the KDA short-conv filter, decay rate and
    # time-step bias as FP32 [layers, 1, width] rows (filter: 4608 lanes in
    # (tap, q/k/v, head, channel) order; decay rate and bias: head h at lanes
    # 128 h.., the decay rate repeated over its head's lanes). XLA lays out a
    # BF16 [layers, 1, width] parameter with the layers as the tiled rows and
    # the other KDA shapes with their own tiled dims, so each of these 8
    # families was relaid out on every step (~23 us of an 8-row verify). The
    # norms multiply in FP32 either way and the KDA values are the same:
    # bit-identical. The prefill keeps its own BF16 copies.
    decode_copy_free_weights: bool = False
    # Prefill MoE expert parallelism: 8 (EP8/TP4, the pre-shard layout), 16
    # (EP16/TP2: 56 experts, TP2 within the chip) or 32 (28 whole experts);
    # 16 and 32 regroup the EP8 group's shards at load.
    prefill_expert_parallel: int = 16
    # Decode routed experts: 8 (EP8/TP4, the pre-shard layout) or 16 (the
    # prefill's EP16/TP2 regrouping, run as TP4-shaped half experts), so
    # colocated programs can share EP16 experts with the fused prefill MoE.
    decode_expert_parallel: int = 8
    # EP8/TP4 routed experts in the sibling-steal layout: the two cores of a
    # chip hold different expert groups with the same TP4 quarter (kernel rank
    # r: group 2 * (r // 8) + r % 2, quarter (r % 8) // 2, read from pre-shard
    # directory 4 * group + quarter; kernels.expert_steal). The decode router,
    # the rank loader and the EP8 prefill follow it. Numerics: each host's
    # eight-lane routed sum adds the same lane partials in another order.
    expert_steal: bool = False
    # Packed dispatch/shared overlap and fused down/combine/reduce-scatter.
    # EP16: FP32 at all serving windows, BF16 at 4K/8K only.
    # False: the unfused SparseCore gather/combine.
    prefill_fused_moe: bool = True
    # With prefill_expert_parallel=8 (and moe_reduce_dtype float32): the fused
    # MoE on the EP8/TP4 experts (112 a rank, a quarter of each intermediate;
    # expert_steal's group order when it is on), which colocated programs share
    # with the decode program in place, instead of the unfused SparseCore path.
    # The same products and roundings; each token's local experts add in expert
    # order (not top-k order) and the reduce-scatter ring runs another schedule,
    # so FP32 sums run in another order, and the router's sigmoid is the fused
    # kernel's (as at EP16).
    prefill_fused_moe_ep8: bool = False
    # The fused prefill MoE's routed pipelines with less code a step, so each
    # pipeline's step fits fewer instruction overlays: the FP32 accumulators
    # clear in a rolled loop and every gate/up expert tile runs the full-tile
    # product (rows past the expert's are masked as before). Each row's
    # products and sums are the same.
    prefill_moe_compact_code: bool = False
    # The fused prefill MoE's reduce-scatter on half rings: per cycle family,
    # one direction brings each owner the running sum of the 16 ranks behind
    # it and the other that of the 15 ahead, 17 ring steps instead of 32; the
    # owner adds its own partial, then the two sums. FP32 sums in another
    # order than the full ring's.
    prefill_moe_half_ring: bool = False
    # Both prefill MoE rings: BF16 halves transfer bytes, rounding every hop.
    moe_reduce_dtype: str = "float32"
    # The prefill embedding's reduce-scatter on the TP32 ring in BF16 instead
    # of XLA's FP32 psum_scatter: one rank holds each token's row and the
    # others add zeros, so every sum is the row itself (bit-identical).
    prefill_embedding_ring: bool = False
    # Layer 0's dense FFN reduce-scatter on the TP32 FP32 ring instead of
    # XLA's psum_scatter: the same FP32 partials, summed in the ring's order.
    prefill_dense_ring: bool = False
    # Layer 0's dense FFN all-gathers its rows on the TP32 ring and then runs
    # the plain matmul; under the serving LIBTPU flags XLA folds its own
    # all-gather and the matmul into a collective-matmul loop.
    prefill_dense_ring_gather: bool = False
    # Weight loading.
    read_streams: int = 4
    load_inflight_gb: float = 16.0
    # Diagnostics (off in serving): dcp_skip and debug_skip skip named work, so
    # results are invalid (timing or hang bisection only); the rest add trace
    # scopes, VMEM reports (logged at debug level) or VMEM padding.
    dcp_skip: tuple[str, ...] = ()
    debug_skip: tuple[str, ...] = ()
    phase_scopes: bool = False
    pool_report: bool = False
    vmem_report: bool = False
    vmem_pad_kb: int = 0

    def __post_init__(self) -> None:
        if self.prefill_expert_parallel not in (8, 16, 32):
            raise ValueError("prefill_expert_parallel is 8, 16 or 32")
        if self.decode_expert_parallel not in (8, 16):
            raise ValueError("decode_expert_parallel is 8 or 16")
        if self.expert_steal and self.decode_expert_parallel != 8:
            raise ValueError("expert_steal needs decode_expert_parallel=8")
        if self.expert_steal and self.attention_dp != 1:
            raise ValueError("expert_steal needs attention_dp=1")
        if self.kda_fp8_projections and self.attention_dp != 1:
            raise ValueError("kda_fp8_projections needs attention_dp=1")
        if self.decode_router_fp8 and self.attention_dp != 1:
            raise ValueError("decode_router_fp8 needs attention_dp=1")
        if self.decode_copy_free_weights and self.attention_dp != 1:
            raise ValueError("decode_copy_free_weights needs attention_dp=1")
        if self.moe_reduce_dtype not in ("float32", "bfloat16"):
            raise ValueError("moe_reduce_dtype is float32 or bfloat16")
        if not 1 <= self.mla_flash_prefetch <= 7:
            raise ValueError("mla_flash_prefetch is 1 to 7")
        if self.mla_decode_ktile not in (1024, 2048):
            raise ValueError("mla_decode_ktile supports 1024 or experimental 2048")
        if self.mla_decode_ktile == 2048 and (
            self.attention_dp != 2 or self.dcp_group != 16
        ):
            raise ValueError(
                "mla_decode_ktile=2048 requires attention_dp=2 and dcp_group=16"
            )

    def key(self) -> str:
        """A stable digest of every field, for caches of compiled kernels."""
        blob = json.dumps(dataclasses.asdict(self), sort_keys=True, default=list)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def replace(self, **fields: Any) -> "KernelConfig":
        return dataclasses.replace(
            self, **{name: _coerce(self, name, value) for name, value in fields.items()}
        )


def _coerce(config: KernelConfig, name: str, value: Any) -> Any:
    """Parse a command-line string into the field's type."""
    current = getattr(config, name)
    if not isinstance(value, str):
        return value
    if current is None:  # an optional override: parse by the declared type
        if value.lower() in ("", "none"):
            return None
        kind = str(KernelConfig.__dataclass_fields__[name].type)
        if kind.startswith("bool"):
            return value.lower() in ("1", "true", "yes", "on")
        if kind.startswith("int"):
            return int(value)
    if isinstance(current, bool):
        return value.lower() in ("1", "true", "yes", "on")
    if isinstance(current, int):
        return int(value)
    if isinstance(current, float):
        return float(value)
    if name == "weight_streams":
        return tuple(sorted((k, tuple(v)) for k, v in json.loads(value).items()))
    if isinstance(current, tuple):
        return tuple(filter(None, value.split(",")))
    return value


_ACTIVE: KernelConfig | None = None


def install(config: KernelConfig) -> KernelConfig:
    """Fix the process's kernel config. Kernel modules read it at import, so
    installing a different config after the first import is an error."""
    global _ACTIVE
    if _ACTIVE is not None and config != _ACTIVE:
        raise RuntimeError(
            f"K3 kernel config is already fixed ({_ACTIVE}); install {config} before "
            "the first kernel import"
        )
    _ACTIVE = config
    set_active_kernel_config(config)
    return config


def active() -> KernelConfig:
    """The installed config, or the defaults (installed on first use)."""
    return _ACTIVE if _ACTIVE is not None else install(KernelConfig())
