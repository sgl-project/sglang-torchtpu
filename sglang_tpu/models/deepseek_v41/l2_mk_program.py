# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 Layout-2 verify megakernel: the per-segment serving program (JAX side).

One program per (call, entry, verify-rows bucket), run as one custom op per
segment call (``l2_verify_mk``): per device, inside one ``shard_map`` over the
TP8 ("model",) mesh,

  1. ``segment_call`` of ``kernels/l2_mk_segment.py`` (or the unfused-chain stub
     ``kernels/l2_mk_unfused.py``): every layer of the call, the SWA pools read
     only, this step's SWA row of every layer returned;
  2. the local writer (``kernels/l2_mk_writer.py``): those rows into the donated
     pools. The kernel itself aliases nothing: XLA copies every operand a
     remote-DMA kernel aliases (F-0134), a pool copy per call. With the writer
     "pallas_rmw_once" the call returns the rows instead and donates nothing;
     the flush program (``build_flush_program``) writes every call's rows once
     after the layer stack.

Serving forms go in as they are, nothing is transposed or reshaped per call:
the router weight as nn.Linear's [384, 5120]; the small per-layer tensors
(norms, per-channel scales [N, 1], sinks, mHC scale / base, router bias) as one
f32 slab per call built at load (``SMALL_WEIGHTS``, the kernel's
``small_slab`` layout); a multi-layer call's routed-expert tables stacked once at
load on the expert axis. The step's own inputs (positions, RoPE rows, starts,
SWA metadata, the gather group's record scales and counts, the live-row count)
go through the kernel's ``prepare_step`` once per program, i.e. once per
segment call (each segment reads its own gather group).

Entry (``SegmentStatic.enter``):
  "residual"   the serving boundary at the end of the preceding index layer ran
               this segment's first K-9 seam and its qa epilogue (G-B-lite):
               the call takes the residual after it, its gate triplet and
               (q_lora, kv), and starts the first layer at wq_b;
  "attention"  the first layer is an index layer whose own pre-attention path
               (q, kv, compressor, indexer, SparseCore selection) and record
               gather ran in XLA (SGLANG_TPU_DSV41_L2_VERIFY_MK_INDEX): the call
               takes the residual, the gate triplet and (q, kv), and starts the
               first layer at its attention;
  "pending_y"  the kernel's shifted state (a pending MoE output ``y`` and its
               gates): later calls of a segment in "layer" mode, and the
               identity seam (y = 0, post = 0, comb = I) when the boundary left
               no qa results.
The call returns the last layer's shifted state, which the caller closes with
the serving boundary; with ``SegmentStatic.exit_layer`` (the next index layer)
it runs that boundary itself, the exit layer's K-9 seam and qa epilogue, and
returns its normed input (in ``y``), residual, gates, q_lora and kv.

Every operand is each device's local tensor (``P("model")`` on dim 0, as Muse's
program); the rank is an input, never ``lax.axis_index``. No torch import here,
so the program builds and exports on a CPU host.
"""

# PEP 563 stays off: the export path reads real jax.Array annotations elsewhere.

import functools
from typing import NamedTuple, Optional

WORLD = 8
HIDDEN = 5120
MULT = 4
HEAD_DIM = 512
Q_RANK = 1280
# The DSpark verify buckets (5 drafts + 1 per request, up to 8 requests).
VERIFY_ROWS = (6, 12, 18, 24, 36, 48)
# Up to here the recipes' record buffers and the L0 + L1 call fit the kernel's VMEM.
# More rows are opt-in (SGLANG_TPU_DSV41_L2_VERIFY_MK_MAX_ROWS).
FULL_ROWS = 24
MODES = ("off", "layer", "segment")
# SGLANG_TPU_DSV41_L2_VERIFY_MK_WRITER: kernels/l2_mk_writer.write_segment_rows's impl,
# or "pallas_rmw_once": the call returns its rows (KV_ROWS) and donates no pool;
# one flush program (build_flush_program) writes every call's rows after the stack.
WRITERS = ("xla", "sparsecore", "pallas_rmw", "pallas_rmw_once")
DEFERRED_WRITERS = ("pallas_rmw_once",)
# SGLANG_TPU_DSV41_L2_VERIFY_MK_INDEX: "post" an index layer's attention onward
# runs as the first layer of the next segment's call; "split" also ends the
# call before an index layer with that layer's K-9 seam and qa epilogue.
INDEX_MODES = ("off", "post", "split")

# Per-layer weights, kernels/l2_mk_segment.LAYER_WEIGHTS without "swa" (the pools
# travel separately: they are the donated operands), each the serving module's
# tensor as stored. The boot / per-segment gates check all of them; the op takes
# the large ones (BIG_WEIGHTS) per layer and the small ones packed in the slab.
LAYER_WEIGHTS = (
    "attn_mix",
    "attn_scale",
    "attn_base",
    "attn_norm",
    "qa_w",
    "qa_s",
    "q_norm",
    "kv_norm",
    "wq_b",
    "wq_b_s",
    "sink",
    "wo_a",
    "wo_a_s",
    "wo_b",
    "wo_b_s",
    "ffn_mix",
    "ffn_scale",
    "ffn_base",
    "ffn_norm",
    "gate_w",
    "gate_bias",
    "sh_w13",
    "sh_s13",
    "sh_w2",
    "sh_s2",
)
# kernels/l2_mk_segment._BIG without "swa": streamed from HBM, one operand per
# layer each, in the serving form (gate_w [384, 5120]).
BIG_WEIGHTS = (
    "attn_mix",
    "qa_w",
    "wq_b",
    "wo_a",
    "wo_b",
    "ffn_mix",
    "gate_w",
    "sh_w13",
    "sh_w2",
)
# kernels/l2_mk_segment._SMALL: (name, elements) in the per-layer f32 slab row,
# each entry at a 128-lane aligned offset (SMALL_LAYOUT); bf16 norms widen
# exactly, [N, 1] scales flatten.
SMALL_WEIGHTS = (
    ("qa_s", 1792),
    ("q_norm", 1280),
    ("kv_norm", 512),
    ("wq_b_s", 4096),
    ("sink", 8),
    ("wo_a_s", 1024),
    ("wo_b_s", 5120),
    ("attn_scale", 3),
    ("attn_base", 24),
    ("attn_norm", 5120),
    ("ffn_scale", 3),
    ("ffn_base", 24),
    ("ffn_norm", 5120),
    ("gate_bias", 384),
    ("sh_s13", 576),
    ("sh_s2", 5120),
)
LANE = 128


def _small_layout():
    out, offset = {}, 0
    for name, n in SMALL_WEIGHTS:
        out[name] = (offset, n)
        offset += -(-n // LANE) * LANE
    return out, offset


SMALL_LAYOUT, SMALL_LANES = _small_layout()
EXPERT_TABLES = ("w1", "w2", "s1", "s2")
# With mk_replicas in the knobs, after EXPERT_TABLES: the call's replica tables
# (the expert tables' forms, R rows per layer) and its flexible-slot table
# (kernels/l2_mk_segment.REPLICA_TABLES / REP_FLEX; built at load by
# l2_mk_replicas).
REPLICA_OPERANDS = ("rw1", "rw2", "rs1", "rs2", "rflex")
ENTRIES = ("residual", "pending_y", "attention")
# kernels/l2_mk_segment.EXIT_BIG: the exit layer's streamed weights (operands
# "x.<name>"); its small ones are the slab's row after the call's layers.
EXIT_WEIGHTS = ("attn_mix", "qa_w")
# With SegmentStatic.exit_engram, after the exit weights (operands "x.<name>"): the exit
# layer's Engram kv and q * k [4, 5120] f32. kv is [T, 5 * 5120] bf16 (whole rows on every
# rank), or with kv_world W > 1 this rank's engram_tp8_split slice [T, 5 * 5120 / W] (slice
# r of each 5120 block), which the program gathers into whole rows before the kernel.
EXIT_ENGRAM = ("engram_kv", "engram_w")
# With SegmentStatic.l01 (SGLANG_TPU_DSV41_L2_VERIFY_MK_L01: layers 0 + 1 in one call, layer 1's
# Engram applied in the kernel), after the layers' weights (operands "x.<name>"): layer 1's packed
# MXFP4 lookup rows [T * 816] i32, its gate weight q * k [4, 5120] f32, this rank's wkv split
# column scales [3200] (or [3200, 1]) f32 and its split slice in the kernel's K' layout
# [5 * 6144, 640] fp8 (l2_verify_mk builds it at load).
L01_ENGRAM = ("eg_rows", "eg_w", "eg_s", "eg_k")
L01_LAYERS = (0, 1)
# The call's kernel knobs: K-25 v24 OPT-101 V-534 as measured (V-434's set, mk_rec_bufs 1, the
# Engram GEMV under layer 0's o-proj reduce-scatter round). Not the knob strings: those keep
# setting the plain segments.
L01_KNOBS = (
    ("expert_loop_depth", 3),
    ("mk_att_pipe", 1),
    ("mk_combine1", 1),
    ("mk_dedup_vec", 1),
    ("mk_gates_late", 3),
    ("mk_l01", 1),
    ("mk_l01_eg_at", 1),
    ("mk_layer_loop", 0),
    ("mk_no_bounds", 1),
    ("mk_prefetch", 2),
    ("mk_rec_bufs", 1),
    ("mk_router_dots", 1),
    ("mk_shared_after_dedup", 1),
    ("mk_stage_par", 1),
)
L01_KNOBS_FP8 = tuple((k, 2 if k == "mk_l01" else v) for k, v in L01_KNOBS)
# Bitwise V-619 + V-631 parity for the L0 + L1 call (SGLANG_TPU_DSV41_L2_VERIFY_MK_L01_PARITY):
# sets mk_att_pipe=0 (L0/L1 are ratio-0 SWA-only and never use dec2), freeing VMEM so
# mk_stage_par=1 stays active at 12 rows alongside layer 2's exit seam (exit_mode="index_pre").
L01_KNOBS_PARITY = tuple(
    sorted(
        {
            **dict(L01_KNOBS),
            "mk_att_pipe": 0,
            "mk_slab_split": 1,
            "mk_ar1_topo": 1,
            "mk_c1_bf16": 1,
            "mk_trow_out": 1,
            "mk_drop_shw13t": 1,
            "mk_hide_cmeta": 1,
            "mk_hoist_cs": 1,
            "mk_att_flat_u32": 1,
        }.items()
    )
)
L01_KNOBS_PARITY_FP8 = tuple(
    (k, 2 if k == "mk_l01" else v) for k, v in L01_KNOBS_PARITY
)


def exit_engram_mode(exit_engram: Optional[tuple]) -> int:
    """In-kernel exit-Engram mode from SegmentStatic.exit_engram: 0 for None or
    legacy XLA eg_kv (kv_world int), 1 for fused MXFP4, 2 for fused FP8."""
    if exit_engram is None or len(exit_engram) < 3 or isinstance(exit_engram[2], int):
        return 0
    if exit_engram[2] == "mxfp4":
        return 1
    if exit_engram[2] == "fp8":
        return 2
    raise ValueError(f"unknown exit_engram descriptor {exit_engram!r}")


def l01_is_fp8(l01: Optional[tuple]) -> bool:
    """Whether a SegmentStatic.l01 descriptor selects FP8 Engram rows (mk_l01=2)."""
    return l01 is not None and len(l01) >= 3 and l01[2] == "fp8"


def l01_knobs(
    l01: Optional[tuple], *, parity: bool = False, trow: bool = False
) -> tuple:
    """The L0 + L1 call's kernel knobs for ``SegmentStatic.l01`` (MXFP4 or FP8)."""
    if not parity:
        return L01_KNOBS_FP8 if l01_is_fp8(l01) else L01_KNOBS
    base = L01_KNOBS_PARITY_FP8 if l01_is_fp8(l01) else L01_KNOBS_PARITY
    if trow:
        return tuple(sorted({**dict(base), "mk_trow_in": 1}.items()))
    return base

# Step operands, in op order. (residual, post, comb, pre) is the entry state
# (ENTRY_OPERANDS add the rest); ``swa_records`` [T] i32 are the rows' SWA slots
# (metadata.swa_write_records: -1 on padding rows), read by the writer;
# ``n_live`` [1] i32 the real verify rows (rows >= it route no expert).
STEP_OPERANDS = (
    "rank",
    "residual",
    "post",
    "comb",
    "pre",
    "positions",
    "rope_table",
    "inv_rope",
    "starts",
    "swa_meta",
    "main_words",
    "main_scales",
    "main_counts",
    "swa_records",
    "n_live",
)
ENTRY_OPERANDS = {
    "residual": ("q_lora", "kv"),
    "pending_y": ("y",),
    "attention": ("q", "kv"),  # q [T, 8 * 512] bf16 RoPE'd, kv [T, 512] bf16
}
OUTPUTS = ("y", "residual", "post", "comb", "pre")
# With SegmentStatic.captures, the op returns one more output after OUTPUTS:
# capture [T, len(captures) * 5120] bf16, the DSpark stream mean of the k-th
# listed call-local layer's attention-input residual at lanes k * 5120.
CAPTURE = "capture"
# With SegmentStatic.exit_layer, two more after those: the exit layer's
# q_lora [T, 1280] and kv [T, 512] bf16 (its SWA row, written by its own call).
EXIT_OUTPUTS = ("exit_q_lora", "exit_kv")
# With a DEFERRED_WRITERS writer, the last output in place of the new pools: the
# call's SWA rows [L, T, 512] bf16 (the kernel's ``kv``), for the flush program.
KV_ROWS = "kv_rows"
_ENTRY_TAGS = {"residual": "res", "pending_y": "y", "attention": "att"}


class SegmentStatic(NamedTuple):
    """Everything that selects one compiled program besides operand shapes."""

    layers: tuple  # layer ids, consecutive
    kinds: tuple  # compress ratio per layer (1 or 2)
    sm_scale: float
    rms_eps: float
    hc_eps: float
    sinkhorn: int
    norm_eps: float
    qa_eps: float
    # Model constants the stub needs; the kernel hard-codes them.
    logical_inter: int
    topk: int
    routed_scale: float
    moe_tp: int
    kernel: str  # "l2_mk_segment" | "stub"
    writer: str  # one of WRITERS
    enter: str = "residual"  # one of ENTRIES
    # The call's expert tables are its layers' stacked on the expert axis (a
    # multi-layer call); a one-layer call takes the layer's own tables.
    stacked: bool = False
    knobs: tuple = ()  # parse_knobs: the segment kernel's cfg
    # Call-local indices of the layers whose DSpark capture the call returns.
    captures: tuple = ()
    # The next layer, whose K-9 seam and qa epilogue the call runs after its
    # last layer (an index layer: SGLANG_TPU_DSV41_L2_VERIFY_MK_INDEX=split).
    exit_layer: Optional[int] = None
    # (eps, clamp_value, kv_world) of the exit layer's Engram, which the call applies
    # inside the exit seam (kernels/l2_mk_segment's exit_engram); kv_world: the ranks
    # its kv operand is split over (EXIT_ENGRAM). None: the exit layer has none.
    exit_engram: Optional[tuple] = None
    # (eps, clamp_value) of layer 1's Engram when the call is the L0 + L1 call
    # (L01_LAYERS, L01_KNOBS: entry from the embedding rows, the Engram applied in
    # the kernel, L01_ENGRAM operands). None: a plain-layer call.
    l01: Optional[tuple] = None

    @property
    def tag(self) -> str:
        """Stable across ranks and restarts: names the exported program."""
        knobs = "".join(f"_{name}{value}" for name, value in self.knobs)
        captures = "".join(f"_cap{i}" for i in self.captures)
        exit_pre = "" if self.exit_layer is None else f"_pre{self.exit_layer}"
        if self.exit_engram is not None:
            eg_mode = exit_engram_mode(self.exit_engram)
            if eg_mode == 1:
                exit_pre += "_eg_mxfp4"
            elif eg_mode == 2:
                exit_pre += "_eg_fp8"
            else:
                kv_world = self.exit_engram[2]
                exit_pre += "_eg" if kv_world == 1 else f"_eg{kv_world}"
        if self.l01 is not None:
            exit_pre += "_l01eg_fp8" if l01_is_fp8(self.l01) else "_l01eg"
        return (
            f"l{self.layers[0]}-{self.layers[-1]}_r{''.join(map(str, self.kinds))}"
            f"_{self.kernel}_{self.writer}_{_ENTRY_TAGS[self.enter]}"
            f"{knobs}{captures}{exit_pre}"
        )

    @property
    def replicas(self) -> bool:
        """The call takes REPLICA_OPERANDS (mk_replicas in its knobs)."""
        return bool(dict(self.knobs).get("mk_replicas", 0))

    @property
    def stack_96r(self) -> bool:
        """Replica rows interleaved in (96 + R) expert tables (mk_att_stack_96r with mk_replicas)."""
        return bool(dict(self.knobs).get("mk_att_stack_96r", 0)) and self.replicas

    @property
    def deferred(self) -> bool:
        """The call leaves its pools unwritten and returns KV_ROWS instead."""
        return self.writer in DEFERRED_WRITERS

    @property
    def outputs(self) -> tuple:
        """The named outputs; the new pools follow unless ``deferred``."""
        return (
            OUTPUTS
            + ((CAPTURE,) if self.captures else ())
            + (EXIT_OUTPUTS if self.exit_layer is not None else ())
            + ((KV_ROWS,) if self.deferred else ())
        )


# --------------------------------------------------------------------------- #
# Segments and gates (pure Python).
# --------------------------------------------------------------------------- #
def plain_segments(num_layers: int, index_layers) -> tuple:
    """The runs of consecutive non-index layers, as tuples of layer ids. DSv4.1
    Flash (40 layers, index layers 2/8/14/20/24/28/32/36): [0-1], [3-7], [9-13],
    [15-19], [21-23], [25-27], [29-31], [33-35], [37-39]."""
    index = set(index_layers)
    segments, run = [], []
    for layer in range(num_layers):
        if layer in index:
            if run:
                segments.append(tuple(run))
            run = []
        else:
            run.append(layer)
    if run:
        segments.append(tuple(run))
    return tuple(segments)


def index_segments(plain: tuple, index_layers) -> tuple:
    """``plain`` with each run that follows an index layer led by that layer
    (SGLANG_TPU_DSV41_L2_VERIFY_MK_INDEX): DSv4.1 Flash [0-1], [2-7], [8-13],
    [14-19], [20-23], [24-27], [28-31], [32-35], [36-39]."""
    index = set(index_layers)
    return tuple(((run[0] - 1,) + run) if run[0] - 1 in index else run for run in plain)


def parse_index(value: Optional[str]) -> str:
    index = (value or "off").strip().lower()
    if index not in INDEX_MODES:
        raise ValueError(
            f"SGLANG_TPU_DSV41_L2_VERIFY_MK_INDEX={value!r}: expected one of {INDEX_MODES}"
        )
    return index


def calls(segment: tuple, mode: str) -> tuple:
    """The kernel calls one segment runs as: the whole run ("segment") or one
    call per layer ("layer")."""
    if mode == "segment":
        return (segment,)
    if mode == "layer":
        return tuple((layer,) for layer in segment)
    raise ValueError(f"no calls in mode {mode!r}")


def parse_mode(value: Optional[str]) -> str:
    mode = (value or "off").strip().lower()
    if mode not in MODES:
        raise ValueError(
            f"SGLANG_TPU_DSV41_L2_VERIFY_MK={value!r}: expected one of {MODES}"
        )
    return mode


def parse_writer(value: Optional[str]) -> str:
    writer = (value or "xla").strip().lower()
    if writer not in WRITERS:
        raise ValueError(
            f"SGLANG_TPU_DSV41_L2_VERIFY_MK_WRITER={value!r}: expected one of {WRITERS}"
        )
    return writer


# kernels/l2_mk_segment.DEFAULT_CFG's keys (mk_vmem_mib: MiB, default the
# kernel's declared VMEM + 12 MiB). The K-25 ones (Perf Lab OPT-50), each off
# by default: mk_rec_bufs gathered-record rows in flight (default 3; V-264
# runs 12), mk_shared_after_dedup / mk_router_dots / mk_dedup_vec (v11 cuts),
# mk_combine1 (1-level MoE combine, v10), mk_ar_prefetch (v6), mk_k9_derep
# (v7), mk_entry_prefetch (v9); OPT-56's mk_gates_late (V-325, bitmask: 1 K-9,
# 2 K-10), mk_att_pipe (V-327) and mk_no_bounds (V-328, Mosaic DMA bounds
# checks off on HBM-pinned operands); mk_stage_par (V-323, a staging buffer
# per entry / exit stream); mk_trow_in (the entry rows and record scales at T
# rows, no XLA pads; SGLANG_TPU_DSV41_L2_MK_TROW_OPERANDS adds it to every call).
# Each moves DMA issue points, gate writes, operand padding or the dedup's
# vector form only: bit-identical outputs to the knob off. mk_replicas (OPT-82
# V-455: only SGLANG_TPU_DSV41_L2_MK_REPLICAS sets it, on every call, with the
# REPLICA_OPERANDS; l2_mk_replicas) is not bit-identical where an expert moves;
# mk_rep_probe 1 with it computes the plan and keeps every pick on its primary
# copy (bit-identical to mk_replicas 0).
KNOBS = (
    "expert_loop_depth",
    "mk_prefetch",
    "mk_layer_loop",
    "mk_strided",
    "mk_vmem_mib",
    "mk_rec_bufs",
    "mk_shared_after_dedup",
    "mk_router_dots",
    "mk_dedup_vec",
    "mk_combine1",
    "mk_ar_prefetch",
    "mk_k9_derep",
    "mk_entry_prefetch",
    "mk_gates_late",
    "mk_att_pipe",
    "mk_no_bounds",
    "mk_stage_par",
    "mk_trow_in",
    "mk_replicas",
    "mk_rep_probe",
    "mk_slab_split",
    "mk_att_entry_order",
    "mk_ar1_topo",
    "mk_c1_bf16",
    "mk_trow_out",
    "mk_drop_shw13t",
    "mk_hide_cmeta",
    "mk_hoist_cs",
    "mk_att_vreg_opt",
    "mk_att_flat_u32",
    "mk_att_stack_96r",
    "mk_exit_engram",
)


def parse_knobs(value: Optional[str]) -> tuple:
    """``"mk_strided=0,mk_vmem_mib=62"`` -> (("mk_strided", 0), ("mk_vmem_mib",
    62)), sorted; empty -> () (the kernel's defaults)."""
    out = {}
    for item in (value or "").split(","):
        if not item.strip():
            continue
        name, sep, number = (part.strip() for part in item.partition("="))
        if name not in KNOBS or not sep or not number.lstrip("-").isdigit():
            raise ValueError(
                f"SGLANG_TPU_DSV41_L2_VERIFY_MK_KNOBS={value!r}: expected "
                f"name=int pairs with names in {KNOBS}"
            )
        out[name] = int(number)
    return tuple(sorted(out.items()))


def parse_knobs_by_layers(value: Optional[str]) -> tuple:
    """``"3:mk_rec_bufs=6,mk_combine1=1;5:mk_rec_bufs=12"`` -> ((3, knobs), (5,
    knobs)) with each set as parse_knobs; empty -> ()."""
    out = {}
    for item in (value or "").split(";"):
        if not item.strip():
            continue
        length, sep, knobs = item.partition(":")
        if not sep or not length.strip().isdigit() or int(length) < 1:
            raise ValueError(
                f"SGLANG_TPU_DSV41_L2_VERIFY_MK_KNOBS_BY_LAYERS={value!r}: expected "
                "';'-separated 'layers:name=int,...' items such as 3:mk_rec_bufs=6"
            )
        out[int(length)] = parse_knobs(knobs)
    return tuple(sorted(out.items()))


def call_knobs(knobs: tuple, knobs_by_layers: tuple, n_layers: int) -> tuple:
    """The knob set of a call of ``n_layers`` layers: its length's set from
    parse_knobs_by_layers when there is one (it replaces ``knobs``), else
    ``knobs``."""
    return dict(knobs_by_layers).get(n_layers, knobs)


def call_captures(layer_ids: tuple, segment_first: int, captured) -> tuple:
    """Call-local indices of the DSpark capture layers the call must return: every
    listed layer of the call but the segment's first, whose capture the model
    loop takes from the real residual before the segment runs."""
    wanted = set(captured or ()) - {segment_first}
    return tuple(i for i, layer in enumerate(layer_ids) if layer in wanted)


def parse_segment_filter(value: Optional[str]) -> Optional[frozenset]:
    """``"3-7,21-23"`` -> {(3, 7), (21, 23)}; empty -> None (every segment)."""
    if not value or not value.strip():
        return None
    out = set()
    for item in value.split(","):
        first, sep, last = item.strip().partition("-")
        if not first.isdigit() or (sep and not last.isdigit()):
            raise ValueError(
                f"SGLANG_TPU_DSV41_L2_VERIFY_MK_SEGMENTS={value!r}: expected "
                "comma-separated first-last layer ranges such as 3-7,21-23"
            )
        out.add((int(first), int(last if sep else first)))
    return frozenset(out)


def segment_name(segment: tuple) -> str:
    return f"{segment[0]}-{segment[-1]}"


def boot_reason(
    *,
    mode: str,
    attn_tp: int,
    attn_dp: int,
    tp: int,
    pp: int,
    ep: int,
    local_expert_moe: bool,
    loop_max_rows: int,
    fused_ep: bool,
    tp8_layout: bool,
    device_kind: str,
) -> Optional[str]:
    """Why the process cannot engage the megakernel at all, or None. Equal on
    every rank (process-wide configuration)."""
    checks = (
        (mode != "off", "mode=off"),
        (attn_tp == WORLD, f"attn_tp={attn_tp}"),
        (attn_dp == 1, f"attn_dp={attn_dp}"),
        (tp == WORLD and pp == 1, f"tp={tp},pp={pp}"),
        (tp8_layout, "tp8_layout_off"),
        (local_expert_moe and not fused_ep, "local_expert_moe_off"),
        (ep == 4, f"ep={ep}"),
        (loop_max_rows >= FULL_ROWS, f"expert_loop_max_rows={loop_max_rows}"),
        (device_kind == "TPU7x", f"device={device_kind}"),
    )
    for ok, why in checks:
        if not ok:
            return why
    return None


def rows_reason(
    rows: int, loop_max_rows: int, max_rows: int = FULL_ROWS
) -> Optional[str]:
    """Why a verify of ``rows`` rows keeps the unfused path, or None."""
    if rows not in VERIFY_ROWS or rows > max_rows:
        return f"rows={rows}"
    if rows > loop_max_rows:
        return f"rows={rows}>expert_loop_max_rows={loop_max_rows}"
    return None


# --------------------------------------------------------------------------- #
# Operand layout.
# --------------------------------------------------------------------------- #
def step_names(enter: str) -> tuple:
    if enter not in ENTRIES:
        raise ValueError(f"entry {enter!r}: one of {ENTRIES}")
    return STEP_OPERANDS + ENTRY_OPERANDS[enter]


def weight_names(
    n_layers: int,
    exit_pre: bool = False,
    exit_engram: bool = False,
    replicas: bool = False,
    l01: bool = False,
    stack_96r: bool = False,
    exit_engram_fused: bool = False,
) -> tuple:
    """Per layer its large weights, the exit layer's (and its Engram operands) or the
    L0 + L1 call's L01_ENGRAM, then the call's slab and expert tables (and its
    REPLICA_OPERANDS, or rflex only when stack_96r)."""
    names = [f"l{layer}.{n}" for layer in range(n_layers) for n in BIG_WEIGHTS]
    names += [f"x.{n}" for n in EXIT_WEIGHTS] if exit_pre else []
    if exit_engram:
        names += [f"x.{n}" for n in (L01_ENGRAM if exit_engram_fused else EXIT_ENGRAM)]
    names += [f"x.{n}" for n in L01_ENGRAM] if l01 else []
    rep_tail = (("rflex",) if stack_96r else REPLICA_OPERANDS) if replicas else ()
    tail = EXPERT_TABLES + rep_tail
    return tuple(names) + ("slab",) + tail


def operand_names(
    n_layers: int,
    enter: str = "residual",
    exit_pre: bool = False,
    exit_engram: bool = False,
    replicas: bool = False,
    l01: bool = False,
    stack_96r: bool = False,
    exit_engram_fused: bool = False,
) -> tuple:
    """Flat op operand names: step, weights, then the per-layer SWA pools
    (donated)."""
    pools = tuple(f"l{layer}.swa" for layer in range(n_layers))
    weights = weight_names(
        n_layers, exit_pre, exit_engram, replicas, l01, stack_96r, exit_engram_fused
    )
    return step_names(enter) + weights + pools


def pool_argnums(
    n_layers: int,
    enter: str = "residual",
    exit_pre: bool = False,
    exit_engram: bool = False,
    replicas: bool = False,
    l01: bool = False,
    stack_96r: bool = False,
    exit_engram_fused: bool = False,
) -> tuple:
    n = len(
        operand_names(
            n_layers,
            enter,
            exit_pre,
            exit_engram,
            replicas,
            l01,
            stack_96r,
            exit_engram_fused,
        )
    )
    return tuple(range(n - n_layers, n))


# --------------------------------------------------------------------------- #
# The program.
# --------------------------------------------------------------------------- #
@functools.cache
def resolve_kernel(kernel: str):
    """``(segment_call, takes_stub_kwargs)`` for ``kernel``."""
    if kernel == "stub":
        from sglang_tpu.models.deepseek_v41.kernels import l2_mk_unfused

        return l2_mk_unfused.segment_call, True
    if kernel == "l2_mk_segment":
        from sglang_tpu.models.deepseek_v41.kernels import l2_mk_segment

        return l2_mk_segment.segment_call, False
    raise ValueError(f"unknown L2 verify megakernel {kernel!r}")


def kernel_available() -> bool:
    import importlib.util

    return (
        importlib.util.find_spec("sglang_tpu.models.deepseek_v41.kernels.l2_mk_segment")
        is not None
    )


def identity_seam(rows: int):
    """``(y, post, comb)`` of a seam that folds nothing, for a materialized
    residual: R'[i] = post[i] * y + sum_j comb[j][i] R[j] = R[i] bit for bit, so
    the kernel's first K-9 only computes the first layer's gates and input
    (l2_verify_mk builds the same in torch)."""
    import jax.numpy as jnp

    return (
        jnp.zeros((rows, HIDDEN), jnp.bfloat16),
        jnp.zeros((rows, MULT), jnp.float32),
        jnp.broadcast_to(jnp.eye(MULT, dtype=jnp.float32), (rows, MULT, MULT)),
    )


def gather_engram_kv(kv_slice, world: int):
    """Whole Engram kv rows [T, (MULT + 1) * HIDDEN] on every rank from each rank's
    engram_tp8_split slice [T, (MULT + 1) * HIDDEN / world] (slice r of every block,
    rank r = mesh position r): one all-to-all of copies over "model", the split
    gate's exchange idiom. Inside the program's shard_map."""
    import jax
    import jax.numpy as jnp

    rows, width = kv_slice.shape
    blocks = MULT + 1
    part = width // blocks
    if part * blocks != width or part * world != HIDDEN:
        raise ValueError(f"Engram kv slice width {width} is not {blocks} blocks of {HIDDEN}/{world}")
    copies = jnp.broadcast_to(kv_slice[None], (world, rows, width)).reshape(-1, width)
    every = jax.lax.all_to_all(copies, "model", 0, 0, tiled=True)
    every = every.reshape(world, rows, blocks, part)  # [source rank, row, block, lane]
    return jnp.transpose(every, (1, 2, 0, 3)).reshape(rows, blocks * HIDDEN)


# Above FULL_ROWS the per-row scratch leaves room for the kernel's default 3 record
# buffers only (48 rows: 52 to 55 of the 62 MiB VMEM limit).
WIDE_REC_BUFS = 3


def wide_cfg(cfg: dict, rows: int) -> dict:
    """The call's knobs, with at most WIDE_REC_BUFS record buffers above FULL_ROWS."""
    if rows > FULL_ROWS:
        cfg["mk_rec_bufs"] = min(int(cfg.get("mk_rec_bufs", 3)), WIDE_REC_BUFS)
    return cfg


def build_body(static: SegmentStatic):
    """The per-device program body: ``body(*operands) -> (y, residual, post,
    comb, pre, [capture,] [exit_q_lora, exit_kv,] *new_pools)`` in
    ``operand_names`` / ``static.outputs`` order; ``static.deferred``: the
    call's SWA rows (KV_ROWS) instead of the new pools."""
    from sglang_tpu.models.deepseek_v41.kernels.l2_mk_writer import write_segment_rows

    segment_call, stub = resolve_kernel(static.kernel)
    n_layers = len(static.layers)
    exit_pre = static.exit_layer is not None
    exit_engram = static.exit_engram is not None
    exit_eg_mode = exit_engram_mode(static.exit_engram)
    exit_engram_fused = exit_eg_mode > 0
    l01 = static.l01 is not None
    names = operand_names(
        n_layers,
        static.enter,
        exit_pre,
        exit_engram,
        static.replicas,
        l01,
        static.stack_96r,
        exit_engram_fused,
    )
    if static.replicas and stub:
        raise ValueError("mk_replicas runs in the segment kernel only, not the stub")
    if exit_engram_fused and (
        stub
        or not exit_pre
        or l01
        or dict(static.knobs).get("mk_exit_engram") != exit_eg_mode
    ):
        raise ValueError(
            "fused exit Engram runs in the segment kernel with exit_layer, no l01, "
            "and matching mk_exit_engram knob"
        )
    if l01 and (
        stub
        or static.layers != L01_LAYERS
        or static.enter != "pending_y"
        or exit_engram
        or static.captures
        or static.replicas
        or dict(static.knobs).get("mk_l01") != (2 if l01_is_fp8(static.l01) else 1)
    ):
        raise ValueError(
            "the L0 + L1 call runs layers 0 and 1 in the segment kernel, entered "
            "pending_y from the embedding rows, with mk_l01 and no exit_engram, "
            "captures or replicas"
        )

    def body(*xs):
        ops = dict(zip(names, xs, strict=True))
        pools = [ops[f"l{i}.swa"] for i in range(n_layers)]
        layers = []
        for i in range(n_layers):
            weights = {n: ops[f"l{i}.{n}"] for n in BIG_WEIGHTS}
            weights["swa"] = pools[i]
            layers.append(weights)
        step_inputs = tuple(
            ops[n]
            for n in (
                "positions",
                "rope_table",
                "inv_rope",
                "starts",
                "swa_meta",
                "main_words",
                "main_scales",
                "main_counts",
            )
        )
        n_live = ops["n_live"]
        if static.enter == "residual":
            first = dict(enter="residual", q_lora=ops["q_lora"], kv=ops["kv"])
            y = None
        elif static.enter == "attention":
            first = dict(enter="attention", q=ops["q"], kv=ops["kv"])
            y = None
        else:
            first = dict(enter="pending_y")
            y = ops["y"]
        if exit_pre:
            first["exit_layer"] = {n: ops[f"x.{n}"] for n in EXIT_WEIGHTS}
        if exit_engram:
            if exit_engram_fused:
                first["exit_engram"] = l01_engram_operands(
                    ops["x.eg_rows"], ops["x.eg_w"], ops["x.eg_s"], ops["x.eg_k"],
                    rows=ops["residual"].shape[0], eps_clamp=static.exit_engram,
                )  # fmt: skip
            else:
                eps, clamp, kv_world = static.exit_engram
                kv = ops["x.engram_kv"]
                if kv_world > 1:
                    kv = gather_engram_kv(kv, kv_world)
                first["exit_engram"] = dict(
                    kv=kv, weight=ops["x.engram_w"], eps=eps, clamp=clamp
                )
        if stub:
            extra = dict(
                n_live=n_live,
                swa_records=ops["swa_records"],
                logical_inter=static.logical_inter,
                topk=static.topk,
                routed_scale=static.routed_scale,
                moe_tp=static.moe_tp,
            )
        else:
            from sglang_tpu.models.deepseek_v41.kernels.l2_mk_segment import (
                EXPERTS,
                LANE,
                MAX_SELECTED,
                StepOperands,
                prepare_step,
            )

            positions, rope_table, inv_rope, starts, swa_meta, _, scales, counts = (
                step_inputs
            )
            trow = bool(dict(static.knobs).get("mk_trow_in", 0))
            t = positions.shape[0]
            g = -(-t // 16) * 16
            if rope_table.ndim == 2 and rope_table.shape == (g, 64):
                import jax.numpy as jnp

                i32 = jnp.int32
                pad = ((0, g - t),)
                live = (
                    starts[-1:]
                    if n_live is None
                    else jnp.asarray(n_live, i32).reshape(1)
                )
                scal = jnp.concatenate([
                    positions.astype(i32),
                    starts.astype(i32),
                    swa_meta.astype(i32).reshape(-1),
                    jnp.zeros((t,), i32) if counts is None else counts.astype(i32),
                    live.astype(i32),
                ])
                inv_padded = (
                    inv_rope.astype(jnp.float32)
                    if inv_rope.shape[0] == g
                    else jnp.pad(
                        inv_rope.astype(jnp.float32), (*pad, (0, 0), (0, 0))
                    )
                )
                mscale = (
                    scales.astype(jnp.float32).reshape(
                        t * (MAX_SELECTED // LANE), LANE
                    )
                    if trow
                    else jnp.pad(scales.astype(jnp.float32), (*pad, (0, 0)))
                )
                step = StepOperands(
                    scal=scal,
                    cos_sin=rope_table.astype(jnp.float32),
                    inv_rope=inv_padded,
                    mscale=mscale,
                    rbias=jnp.zeros((t, EXPERTS), jnp.float32),
                    counts_given=counts is not None,
                    swa_cols=swa_meta.shape[1] - 2,
                )
            else:
                step = prepare_step(
                    positions,
                    rope_table,
                    inv_rope,
                    starts,
                    swa_meta,
                    scales,
                    counts,
                    n_live=n_live,
                    trow=trow,
                )
            extra = dict(
                step=step,
                cfg=wide_cfg(dict(static.knobs), t),
            )
            if static.stack_96r:
                extra["replicas"] = (ops["rflex"],)
            elif static.replicas:
                extra["replicas"] = tuple(ops[n] for n in REPLICA_OPERANDS)
            if l01:
                extra["engram_l01"] = l01_engram_operands(
                    ops["x.eg_rows"], ops["x.eg_w"], ops["x.eg_s"], ops["x.eg_k"],
                    rows=ops["residual"].shape[0], eps_clamp=static.l01,
                )  # fmt: skip
        out = segment_call(
            y,
            ops["residual"],
            ops["post"],
            ops["comb"],
            ops["pre"],
            *step_inputs,
            layers,
            tuple(ops[n] for n in EXPERT_TABLES),
            ops["rank"],
            **first,
            slab=ops["slab"],
            experts_stacked=static.stacked,
            layer_kinds=static.kinds,
            swa_overlay=True,
            sm_scale=static.sm_scale,
            rms_eps=static.rms_eps,
            hc_eps=static.hc_eps,
            sinkhorn=static.sinkhorn,
            norm_eps=static.norm_eps,
            qa_eps=static.qa_eps,
            capture_layers=static.captures,
            **extra,
        )
        if static.deferred:
            new_pools = (out.kv,)
        else:
            new_pools = write_segment_rows(
                pools, ops["swa_records"], out.kv, impl=static.writer
            )
        captured = (out.capture,) if static.captures else ()
        exits = (out.exit_q_lora, out.exit_kv) if exit_pre else ()
        return (
            out.y, out.residual, out.post, out.comb, out.pre, *captured, *exits, *new_pools,
        )  # fmt: skip

    return body


def l01_engram_operands(eg_rows, eg_w, eg_s, eg_k, *, rows: int, eps_clamp: tuple) -> dict:
    """The kernel's ``engram_l01`` from the L01_ENGRAM operands (inside the shard_map):
    the packed rows ([T * 816] MXFP4 or [T * 1584] FP8) padded to whole [16, 128] tiles
    ([g, 896] or [g, 1664]: zero words after each row's words, zero rows from T), the
    column scales as one [1, 3200] row."""
    import jax.numpy as jnp

    from sglang_tpu.models.deepseek_v41.kernels import l2_mk_segment as mk

    g = -(-rows // 16) * 16
    fp8 = l01_is_fp8(eps_clamp)
    row_words = mk.EG_ROW_WORDS_FP8 if fp8 else mk.EG_ROW_WORDS
    payload = mk.EG_PAYLOAD_FP8 if fp8 else mk.EG_PAYLOAD
    packed = eg_rows.reshape(rows, row_words).astype(jnp.int32)
    egr = jnp.pad(packed, ((0, g - rows), (0, payload + mk.LANE - row_words)))
    eps, clamp = eps_clamp[0], eps_clamp[1]
    return dict(
        egr=egr,
        egw=eg_w.astype(jnp.float32),
        egs=eg_s.reshape(1, -1).astype(jnp.float32),
        egk=eg_k,
        eps=float(eps),
        clamp=float(clamp),
    )


def build_program(static: SegmentStatic, mesh):
    """``(jit_fn, n_args, donate_argnums, out_shardings)``: ``build_body`` under
    ``shard_map`` over ``mesh`` (axis "model"), jitted with the pools donated
    (none when ``static.deferred``)."""
    n_layers = len(static.layers)
    exit_pre = static.exit_layer is not None
    exit_engram = static.exit_engram is not None
    layout = (
        n_layers,
        static.enter,
        exit_pre,
        exit_engram,
        static.replicas,
        static.l01 is not None,
        static.stack_96r,
        exit_engram_mode(static.exit_engram) > 0,
    )  # fmt: skip
    n_args = len(operand_names(*layout))
    n_out = len(static.outputs) + (0 if static.deferred else n_layers)
    donate = () if static.deferred else pool_argnums(*layout)
    return _sharded_jit(build_body(static), mesh, n_args, n_out, donate)


def _sharded_jit(body, mesh, n_args: int, n_out: int, donate: tuple):
    """``(jit_fn, n_args, donate, out_shardings)``: ``body`` under ``shard_map``
    over ``mesh`` (every operand and output ``P("model")``), jitted."""
    import jax
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    sharded = jax.shard_map(
        body,
        mesh=mesh,
        in_specs=(P("model"),) * n_args,
        out_specs=(P("model"),) * n_out,
        check_vma=False,
    )

    def program(*xs):
        return tuple(sharded(*xs))

    out_shardings = tuple(NamedSharding(mesh, P("model")) for _ in range(n_out))
    jit_fn = jax.jit(
        program, donate_argnums=donate, keep_unused=True, out_shardings=out_shardings
    )
    return jit_fn, n_args, donate, out_shardings


# --------------------------------------------------------------------------- #
# The deferred writer's flush (writer "pallas_rmw_once").
# --------------------------------------------------------------------------- #
def flush_tag(blocks: tuple) -> str:
    """Names the flush program of calls of ``blocks`` layers each."""
    return f"swa_flush_L{sum(blocks)}_b{'.'.join(map(str, blocks))}"


def build_flush_body(blocks: tuple):
    """``body(records, *rows, *pools) -> new pools``: one [L_b, T, 512] rows
    operand per call (``blocks`` = each call's layer count, in pool order), then
    every one of their layers' pools, written by one stack writer."""
    from sglang_tpu.models.deepseek_v41.kernels.l2_mk_writer import write_stack_rows

    n_blocks = len(blocks)

    def body(records, *xs):
        rows, pools = xs[:n_blocks], xs[n_blocks:]
        return tuple(write_stack_rows(list(pools), records, list(rows)))

    return body


def build_flush_program(blocks: tuple, mesh):
    """``build_program``'s tuple for the flush of ``blocks``: the pools
    donated."""
    n_layers, n_blocks = sum(blocks), len(blocks)
    n_args = 1 + n_blocks + n_layers
    donate = tuple(range(1 + n_blocks, n_args))
    return _sharded_jit(build_flush_body(blocks), mesh, n_args, n_layers, donate)
