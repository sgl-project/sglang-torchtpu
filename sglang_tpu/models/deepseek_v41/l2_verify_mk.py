# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 Layout 2: a verify's plain layers through the segment
megakernel (SGLANG_TPU_DSV41_L2_VERIFY_MK = off | layer | segment).

A plain layer is neither a kv_source nor an index_source layer; the runs of them
between index layers are the segments (l2_mk_program.plain_segments). Index
layers stay unfused. With the flag on, the decoder's
``forward_hc_pre_from_prev`` of a segment's first layer runs the whole segment:

- entry: the boundary at the end of the preceding index layer already ran the
  first layer's K-9 seam and qa epilogue (G-B-lite, SGLANG_TPU_DSV41_MHC_QA_EPILOGUE
  with QA_KV_ROPE): the first call takes its residual, gate triplet and
  (q_lora, kv) and starts at wq_b (``enter="residual"``). Without them (other
  boundary paths) it enters with the identity seam (y = 0, post = 0, comb = I)
  and the kernel recomputes that seam;
- calls: one op per segment ("segment") or per layer ("layer"), each one
  program (l2_mk_program: the kernel, then the local writer of the new SWA rows
  into the donated pools); the caller copies the new pools back, as the unfused
  SWA publish does. With the writer "pallas_rmw_once" a call only returns its
  rows; after the layer stack (AROUND DeepseekV4Model's layer loop, same verify
  program) one flush op writes every call's rows and the caller copies those
  pools back. No reader of a fused layer's pool runs in between: the kernels
  overlay this step's rows themselves and other readers touch only their own
  layer's pool (Perf Lab A-812);
- the layers after the first return a stand-in state (no residual, so a reader
  fails loudly); the last one closes the pending (y, post, comb, pre) with the
  serving MoE post (``deepseek_v4_mhc.run_moe_post`` with its next boundary),
  exactly as the unfused layer ends;
- DSpark capture layers inside the segment (37-39 captures 38 and 39): the call
  returns their stream means (the kernel's ``capture_layers``), and the stand-in
  handed to the model loop before such a layer carries streams whose
  ``mhc_stream_mean`` is that capture bit for bit (``_capture_streams``). The
  segment's first layer is captured by the model loop from the real residual.

Index layers (SGLANG_TPU_DSV41_L2_VERIFY_MK_INDEX, default "off": they stay
unfused between the calls):
- "post": each run after an index layer is led by it ([2-7], [8-13], ...,
  [36-39]). At that layer the hook runs its own path up to CSA2 as the unfused
  layer does (attention input and gates, the attention module's
  ``_forward_prepare``: q, kv, compressor, index K, main-KV publish, indexer and
  SparseCore top-k), then its group's SparseCore record gather alone
  (``gather_main_group``), and the call enters at its attention
  (``enter="attention"``); its SWA row goes to the call's writer;
- "split": also, a segment followed by an index layer without Engram (8, 20,
  24, 28, 32, 36) runs that layer's K-9 seam and qa epilogue at the end of its
  call (``SegmentStatic.exit_layer``) and closes with the state the G-B-lite
  boundary into it returns (residual, normed input with (q_lora, kv) stashed,
  gate triplet), so that layer starts at its q whether it leads a call or runs
  unfused. With SGLANG_TPU_DSV41_L2_VERIFY_MK_ENGRAM_EXIT the call before index
  layer 14 (Engram) takes that exit too at verify rows <= 12: the hook runs the
  layer's Engram lookup and wkv before the call (the forward's hash ids come from
  stash_hash_ids), the call gates the folded residual inside the exit K-9 (a TP8
  split kv slice is gathered in the program), and the model loop's Engram on
  that layer passes the call's residual through (skip_applied_engram).

Load time (``prepare``, AFTER every other postprocess_weights hook, so after the
expert-layout router permutation): per call, one f32 slab of its layers' small
tensors (norms, per-channel scales, sinks, mHC scale / base, router bias) on
the call's first layer, a plain tensor attribute the direct tracer lifts as an
input, refreshed in place after weight updates; and for a multi-layer call its
layers' routed-expert tables moved into one stack per table
(local_expert_moe.stack_layers: no second copy, the layers' unfused MoE reads
its rows of the stack in place; the boot line logs the stacked total). Per
call the op takes the serving router weight as is, the slab, the tables and
n_live (the forward's MoE row bound). With SGLANG_TPU_DSV41_L2_MK_REPLICAS each
built call also gets its replica operands on its first layer (l2_mk_replicas,
one TP all-gather per layer; boot line ``site=l2_mk_replicas used=True``) and
every kernel call runs mk_replicas, except the L0 + L1 call (L01_KNOBS).

Engages only with attention TP 8, attention DP 1, the local EP4 expert loop,
TPU7x and verify rows 6/12/18/24 (36/48 too with
SGLANG_TPU_DSV41_L2_VERIFY_MK_MAX_ROWS=48; boot: ``site=l2_verify_mk used=...``);
per call it also needs a target-verify forward, one gathered main-KV group per
segment, no SWA window plan, and no Engram, decoder stop or loop end inside the
segment (logged once per segment, rows and reason). Everything
else keeps the original path. Kernel env flags are read through ``envs`` in
sglang_tpu, so compile_cache keys them (F-0086).

Layers 0 and 1 (SGLANG_TPU_DSV41_L2_VERIFY_MK_L01, l2_mk_l01): at layer 0 of a
verify the hook runs both as one call from the embedding rows, with layer 1's
Engram in the kernel; it returns a stand-in that the model loop's Engram on
layer 1 passes through (skip_applied_engram), and layer 1 closes the pending
MoE output with its serving boundary into layer 2, as the unfused layer does.
Its SWA rows go to the call writer. Logs site=l2_mk_l01 at boot, per rows
bucket and after warmup.

Expected engagement (SGLANG_TPU_DSV41_L2_VERIFY_MK_EXPECT, on by default with the
flag on): ``prepare`` fails the boot when its plan holds no built call of an
expected segment, and after warmup (``TpuGraphRunner._finish_warmup``) every rank
fails it when a verify rows bucket left one unfused; both name each missing
segment and its why. "none" turns the check off.
"""

import logging
import weakref
from threading import Lock
from typing import NamedTuple, Optional

import msgspec
import torch

from sglang_tpu.compilation import trace_notes
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import l2_mk_program as prog
from sglang_tpu.models.deepseek_v41 import publish_defer, topk_fill

logger = logging.getLogger(__name__)

SITE = "l2_verify_mk"
OP_NAME = "sglang_tpu_pallas::dsv41_l2_verify_mk"
_KERNEL = "l2_mk_segment"
_STUB = "stub"

_PLAN: list = []  # [Plan] once the boot gate passed
_MODEL: list = []  # [weakref to the target DeepseekV4Model]
_OP: list = []
_OP_LOCK = Lock()
_PROGRAMS: dict = {}
_STATICS: dict = {}  # layer ids of one call -> SegmentStatic
_SEGMENT_REASON: dict = {}  # segment -> structural reason or None (cached)
# Load-time buffers (plain tensor attributes of a call's first layer).
_SLAB_ATTR = "_tpu_dsv41_l2_mk_slab"
# Per fused layer: the TP8 shared w13 [5120, 576] FP8 zero-padded to 640 columns
# at load. 576 is not a multiple of 128 and the serving program copied the
# stored weight into the segment call's operand layout every call (A-473: 15 x
# 7.27 us per verify); the kernel reads columns 0-575 only (cp_shw13).
_SH13_ATTR = "_tpu_dsv41_l2_mk_sh13"
SH13_COLS = 640
_BUILT: list = []  # (layer ids, slab row layer ids) of every call whose buffers were built
# id(stand-in HcState) -> (the stand-in, _Pending). HcState takes no weak
# reference; a new segment drops what an aborted forward left behind.
_STAND_INS: dict = {}
_LOGGED: set = set()
# The expected-engagement check (SGLANG_TPU_DSV41_L2_VERIFY_MK_EXPECT).
_EXPECT: list = []  # [Expect] once prepare ran with the check on
_PLAN_WHY: dict = {}  # (first, last) -> why prepare left that segment out
# Per verify rows bucket the hook saw: segment -> None (engaged) or why not; a
# segment that missed in any trace of the bucket stays missed.
_ENGAGED: dict = {}
_EXITS: dict = {}  # (rows, segment) -> the exit layer its engaged call ran
# Writer "pallas_rmw_once": [_Deferred] while a forward's calls wait for the flush;
# per verify rows bucket, [calls deferred, calls flushed] over every trace.
_DEFERRED: list = []
_FLUSHED: dict = {}
FLUSH_OP_NAME = "sglang_tpu_pallas::dsv41_l2_verify_mk_swa_flush"
_FLUSH_OP: list = []
# SGLANG_TPU_DSV41_L2_VERIFY_MK_ENGRAM_EXIT: [(forward_batch, hash ids)] of the
# current target verify (stash_hash_ids), and [_EngramDone] from the call that
# applied its exit layer's Engram until that layer takes its state.
_HASH_IDS: list = []
_ENGRAM_DONE: list = []
_EXIT_ENGRAM_BUILT: list = []  # exit layer ids whose fused wkv slice was installed at boot


class Plan(msgspec.Struct, frozen=True):
    mode: str
    kernel: str
    writer: str
    segments: tuple
    # Segment filter (first, last) pairs; None = every segment.
    allowed: Optional[frozenset]
    loop_max_rows: int
    topk: int
    moe_tp: int
    max_rows: int = prog.FULL_ROWS  # SGLANG_TPU_DSV41_L2_VERIFY_MK_MAX_ROWS
    knobs: tuple = ()  # l2_mk_program.parse_knobs
    knobs_by_layers: tuple = ()  # l2_mk_program.parse_knobs_by_layers
    index: str = "off"  # l2_mk_program.INDEX_MODES
    index_layers: tuple = ()
    # ((segment first, last), exit layer): with index "split", the next index
    # layer whose K-9 seam and qa epilogue the segment's call runs.
    exits: tuple = ()
    # SGLANG_TPU_DSV41_L2_VERIFY_MK_ENGRAM_EXIT: an exit layer with Engram is
    # taken too, its gate applied in the call (rows <= ENGRAM_MAX_ROWS).
    engram_exit: bool = False
    # SGLANG_TPU_DSV41_L2_VERIFY_MK_ENGRAM_EXIT_FUSED: fuse an Engram exit layer
    # in-kernel (4-slab FP8 / 8-slab MXFP4 decode + RS-hidden wkv GEMV + TP8 AG).
    engram_exit_fused: bool = False
    # SGLANG_TPU_DSV41_L2_MK_TROW_OPERANDS: every kernel call adds mk_trow_in=1.
    trow: bool = False
    # SGLANG_TPU_DSV41_L2_MK_REPLICAS: every kernel call but the L0 + L1 one adds
    # mk_replicas=<this> (replica slots, l2_mk_replicas.HotSet.slots) and takes the
    # replica operands.
    replicas: int = 0
    # SGLANG_TPU_DSV41_L2_VERIFY_MK_L01: layers 0 + 1 run as one call (l2_mk_l01),
    # its load buffers built (False after prepare when the boot refused it).
    l01: bool = False
    # SGLANG_TPU_DSV41_L2_VERIFY_MK_L01_PARITY: V-619 + V-631 bitwise knob parity
    # on L01 (mk_att_pipe=0 restoring stage_par at 12 rows) and L2 _xpre exit under
    # index="split".
    l01_parity: bool = False
    l01_exit: Optional[int] = None


class Expect(NamedTuple):
    """What the boot must engage: ``segments`` (first, last) pairs, each in every
    verify rows bucket, or with ``count`` at least that many per bucket."""

    source: str  # the setting the expectation comes from
    segments: tuple = ()
    count: int = 0


class _Pending(NamedTuple):
    """The kernel's shifted outputs, carried across the segment's later layers."""

    next_layer: int
    last_layer: int
    y: torch.Tensor  # with ``exit``: the exit layer's normed attention input
    residual: torch.Tensor  # [T, 4, H]
    post: torch.Tensor
    comb: torch.Tensor
    pre: torch.Tensor
    captures: dict  # layer id -> [T, H] bf16 DSpark capture from the kernel
    # (exit layer, q_lora, kv, Engram applied) when the call ran its seam
    exit: Optional[tuple] = None


class _Deferred(NamedTuple):
    """One forward's calls under a deferred writer, waiting for the flush."""

    records: torch.Tensor  # [T] i32 swa_records, the same for every call
    pool: object  # the backend's token_to_kv_pool
    calls: list  # (layer ids, their SWA rows [L, T, 512] bf16), in layer order


# --------------------------------------------------------------------------- #
# Boot.
# --------------------------------------------------------------------------- #
def mode() -> str:
    return prog.parse_mode(tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK.get())


def index_layers(config) -> tuple:
    """Layers that publish main KV or select (they stay unfused)."""
    return tuple(
        sorted(set(config.kv_source_layer_ids) | set(config.index_source_layer_ids))
    )


def _kernel_choice() -> Optional[str]:
    if tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_STUB.get():
        return _STUB
    return _KERNEL if prog.kernel_available() else None


def _boot_reason(current_mode: str) -> Optional[str]:
    from sglang.srt.runtime_context import get_parallel
    from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled
    from sglang_tpu.models.deepseek_v41 import fused_ep_op, local_expert_moe
    from sglang_tpu.pallas_export import get_pallas_tpu_device_kind

    parallel = get_parallel()
    why = prog.boot_reason(
        mode=current_mode,
        attn_tp=parallel.attn_tp_size,
        attn_dp=parallel.attn_dp_size,
        tp=parallel.tp_size,
        pp=parallel.pp_size,
        ep=parallel.moe_ep_size,
        local_expert_moe=local_expert_moe.is_enabled(),
        loop_max_rows=local_expert_moe._loop_max_rows(),
        fused_ep=fused_ep_op.is_dsv41_fused_ep_enabled(),
        tp8_layout=dsv41_tp8_layout_enabled(),
        device_kind=get_pallas_tpu_device_kind(),
    )
    if why is not None:
        return why
    moe_tp = parallel.tp_size // parallel.moe_ep_size
    if parallel.moe_ep_rank != parallel.attn_tp_rank // moe_tp:
        # The kernel's EP rank is its mesh rank // moe-TP (EP groups by parity).
        return f"moe_ep_rank={parallel.moe_ep_rank}@tp_rank={parallel.attn_tp_rank}"
    if _kernel_choice() is None:
        return "no_kernel"
    return None


def build_plan(config, *, current_mode: str) -> Plan:
    from sglang.srt.runtime_context import get_parallel
    from sglang_tpu.models.deepseek_v41 import local_expert_moe

    parallel = get_parallel()
    index = prog.parse_index(tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_INDEX.get())
    return Plan(
        mode=current_mode,
        kernel=_kernel_choice(),
        writer=prog.parse_writer(tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_WRITER.get()),
        segments=_design_segments(config, index),
        allowed=prog.parse_segment_filter(
            tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_SEGMENTS.get()
        ),
        loop_max_rows=local_expert_moe._loop_max_rows(),
        max_rows=tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_MAX_ROWS.get(),
        topk=int(config.num_experts_per_tok),
        moe_tp=parallel.tp_size // parallel.moe_ep_size,
        knobs=prog.parse_knobs(tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_KNOBS.get()),
        knobs_by_layers=prog.parse_knobs_by_layers(
            tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_KNOBS_BY_LAYERS.get()
        ),
        index=index,
        index_layers=index_layers(config),
        engram_exit=bool(tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_ENGRAM_EXIT.get()),
        engram_exit_fused=bool(
            tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_ENGRAM_EXIT_FUSED.get()
        ),
        trow=bool(tpu_envs.SGLANG_TPU_DSV41_L2_MK_TROW_OPERANDS.get()),
        l01=bool(tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_L01.get()),
        l01_parity=bool(
            tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_L01_PARITY.get()
            or (
                not tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_L01_PARITY.is_set()
                and tpu_envs.SGLANG_TPU_DSV41_MEGA_V4_BITWISE_BUNDLE.get()
            )
        ),
    )


def _design_segments(config, index: str) -> tuple:
    """The plan's segments before resolve_index (its fallbacks)."""
    segments = prog.plain_segments(config.num_hidden_layers, index_layers(config))
    if index != "off":
        segments = prog.index_segments(segments, index_layers(config))
    return segments


def _leads(plan: Plan, segment: tuple) -> bool:
    """Whether the segment's first layer is an index layer (index "post" / "split")."""
    return plan.index != "off" and segment[0] in plan.index_layers


def resolve_index(model, plan: Plan) -> Plan:
    """The plan's segments against the model's layers: a segment led by an index
    layer the kernel cannot run, or that _SEGMENTS names by its plain run only
    ("3-7" instead of "2-7"), falls back to its plain run; with "split", the exit
    layer of each segment followed by an index layer without Engram."""
    if plan.index == "off":
        return plan
    segments = []
    for segment in plan.segments:
        if _leads(plan, segment):
            why = _layer_reason(model.layers[segment[0]], index_ok=True)
            plain_named = not _allowed(plan, segment) and _allowed(plan, segment[1:])
            if why is None and plain_named:
                why = "segments_filter"
            if why is not None:
                logger.info(
                    "[dsv41] site=%s segment=%s index=False why=%s",
                    SITE,
                    prog.segment_name(segment),
                    why,
                )
                _PLAN_WHY[(segment[0], segment[-1])] = f"index:{why}"
                segment = segment[1:]
        segments.append(segment)
    exits = []
    for segment in segments if plan.index == "split" else ():
        following = segment[-1] + 1
        if (
            following not in plan.index_layers
            or following >= len(model.layers)
            or not _allowed(plan, segment)
            or _buffer_reason(model, segment, index_ok=_leads(plan, segment))
        ):
            continue
        layer = model.layers[following]
        why = None
        if layer.engram is not None:
            if plan.engram_exit_fused:
                why = _engram_exit_fused_reason(plan, layer)
            elif plan.engram_exit:
                why = _engram_exit_reason(plan, layer)
            else:
                why = "engram"
        why = why or _layer_reason(layer, index_ok=True)
        if why is None:
            exits.append(((segment[0], segment[-1]), following))
        else:
            logger.info(
                "[dsv41] site=%s segment=%s exit=%d used=False why=%s",
                SITE,
                prog.segment_name(segment),
                following,
                why,
            )
    return msgspec.structs.replace(plan, segments=tuple(segments), exits=tuple(exits))


def _exit_layer(plan: Plan, segment: tuple) -> Optional[int]:
    return dict(plan.exits).get((segment[0], segment[-1]))


def prepare(result, model, target_device):
    """AFTER DefaultModelLoader.postprocess_weights: the boot gate, the plan, the
    op registration (before any trace) and the boot log line."""
    if target_device.type != "tpu" or type(model).__name__ != "DeepseekV4ForCausalLM":
        return result
    current_mode = mode()
    expect = expectation(model.model)
    _EXPECT[:] = [] if expect is None else [expect]
    why = _boot_reason(current_mode)
    if why is not None:
        logger.info(
            "[dsv41] site=%s used=False mode=%s why=%s", SITE, current_mode, why
        )
        check_boot(expect, None, (), boot_why=why)
        return result
    from sglang_tpu import twoshot_all_reduce
    from sglang_tpu.models.deepseek_v41.attention_tp import bind_local_attn_sinks

    twoshot_all_reduce._mesh_rank(prog.WORLD)
    twoshot_all_reduce._ensure_rank_tensors()
    _register_op()
    # The slab copies each layer's sink row, which the attention backend binds
    # only at its init, after load. Binding is idempotent: the backend's later
    # call keeps these buffers and re-copies the rows in place.
    # resolve_index's layer gate reads the row too: bind before it.
    bind_local_attn_sinks(model)
    plan = resolve_index(
        model.model, build_plan(model.model.config, current_mode=current_mode)
    )
    built, stacked_bytes = build_buffers(model.model, plan)
    _EXIT_ENGRAM_BUILT.clear()
    if plan.engram_exit_fused:
        _build_engram_exits(model.model, plan)
    hot = replica_hot_set(plan, [unit for unit, _ in _BUILT])
    if hot is not None:
        plan = msgspec.structs.replace(plan, replicas=hot.slots)
        _install_replicas(model.model, hot, plan)
    if plan.l01:
        l01_ok, l01_exit = _build_l01(model.model, plan)
        plan = msgspec.structs.replace(plan, l01=l01_ok, l01_exit=l01_exit)
    _PLAN[:] = [plan]
    _MODEL[:] = [weakref.ref(model.model)]
    logger.info(
        "[dsv41] site=%s used=True mode=%s kernel=%s writer=%s segments=%s "
        "buffers=%s stacked_experts_gib=%.2f knobs=%s knobs_by_layers=%s "
        "index=%s exits=%s trow=%s%s",
        SITE,
        plan.mode,
        plan.kernel,
        plan.writer,
        ",".join(prog.segment_name(s) for s in plan.segments if _allowed(plan, s)),
        ",".join(prog.segment_name(s) for s in built) or "none",
        stacked_bytes / 2**30,
        ",".join(f"{k}={v}" for k, v in plan.knobs) or "default",
        ";".join(
            f"{n}:" + ",".join(f"{k}={v}" for k, v in knobs)
            for n, knobs in plan.knobs_by_layers
        )
        or "none",
        plan.index,
        ",".join(
            f"{a}-{b}>{n}" + ("eg" if model.model.layers[n].engram is not None else "")
            for (a, b), n in plan.exits
        )
        or "none",
        plan.trow,
        (f" replicas={plan.replicas}" if plan.replicas else "")
        + (
            (
                f" l01=True"
                + ("(parity" + (f">pre{plan.l01_exit}" if plan.l01_exit is not None else "") + ")" if plan.l01_parity else "")
            )
            if plan.l01
            else ""
        ),
    )
    check_boot(expect, plan, built)
    return result


def _allowed(plan: Plan, segment: tuple) -> bool:
    return plan.allowed is None or (segment[0], segment[-1]) in plan.allowed


# --------------------------------------------------------------------------- #
# Expected engagement (SGLANG_TPU_DSV41_L2_VERIFY_MK_EXPECT): a boot whose plan
# or verify buckets leave out an expected segment fails instead of serving
# unfused (T-180; T-242 / T-243 booted used=True with an empty plan).
# --------------------------------------------------------------------------- #
_EXPECT_ENV = "SGLANG_TPU_DSV41_L2_VERIFY_MK_EXPECT"


def expectation(model) -> Optional[Expect]:
    """What this boot must engage, or None (_EXPECT "none"). Default: the
    _SEGMENTS list, else every segment of the plan before resolve_index whose
    layers the kernel covers (compress ratio 1 or 2, no Engram after the first
    layer: DSv4.1-Flash's 0-1 is neither)."""
    value = (tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_EXPECT.get() or "").strip()
    if value.lower() == "none":
        return None
    if value.isdigit():
        return Expect(f"{_EXPECT_ENV}={value}", count=int(value))
    if value:
        try:
            pairs = prog.parse_segment_filter(value)
        except ValueError:
            raise ValueError(
                f"{_EXPECT_ENV}={value!r}: expected none, a count, or first-last "
                "layer ranges such as 2-7,8-13"
            ) from None
        return Expect(f"{_EXPECT_ENV}={value}", segments=tuple(sorted(pairs)))
    allowed = prog.parse_segment_filter(
        tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_SEGMENTS.get()
    )
    if allowed is not None:
        return Expect("SGLANG_TPU_DSV41_L2_VERIFY_MK_SEGMENTS", tuple(sorted(allowed)))
    index = prog.parse_index(tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_INDEX.get())
    covered = tuple(
        (s[0], s[-1])
        for s in _design_segments(model.config, index)
        if all(model.layers[i].self_attn.compress_ratio in (1, 2) for i in s)
        and all(model.layers[i].engram is None for i in s[1:])
    )
    return Expect("default", covered)


def _expect_text(expect: Expect) -> str:
    if expect.count:
        return f"{expect.source} (at least {expect.count} per rows bucket)"
    names = ",".join(prog.segment_name(p) for p in expect.segments)
    return f"{expect.source}: {names or 'none'}"


def _engagement_error(expect: Expect, where: str, misses: list) -> RuntimeError:
    return RuntimeError(
        f"L2 verify megakernel: the {where} does not engage the expected segments "
        f"({_expect_text(expect)}). Missing: "
        + "; ".join(f"{name} why={why}" for name, why in misses)
        + f". {_EXPECT_ENV}=none boots without this check."
    )


def _plan_why(plan: Plan, pair: tuple) -> str:
    """Why prepare's plan holds no built call of the segment ``pair``."""
    if pair in _PLAN_WHY:
        return _PLAN_WHY[pair]
    planned = {(s[0], s[-1]): s for s in plan.segments}
    if pair not in planned:
        return f"no_such_segment@index={plan.index}"
    if not _allowed(plan, planned[pair]):
        return "not_in_segments_filter"
    return "not_built"


def check_boot(
    expect: Optional[Expect], plan: Optional[Plan], built, boot_why=None
) -> None:
    """At load (every rank): the boot plan holds a built call of each expected
    segment (with a count: that many), else raise naming each miss."""
    if expect is None or (not expect.segments and not expect.count):
        return
    if plan is None:  # the boot gate refused the megakernel
        names = [prog.segment_name(p) for p in expect.segments] or ["all"]
        raise _engagement_error(expect, "boot", [(n, boot_why) for n in names])
    built = {(s[0], s[-1]) for s in built}
    if expect.count:
        if len(built) >= expect.count:
            return
        misses = sorted(
            (prog.segment_name(pair), why) for pair, why in _PLAN_WHY.items()
        )
        raise _engagement_error(
            expect,
            "boot plan",
            misses or [("segments", f"built={len(built)}<{expect.count}")],
        )
    misses = [
        (prog.segment_name(pair), _plan_why(plan, pair))
        for pair in expect.segments
        if pair not in built
    ]
    if misses:
        raise _engagement_error(expect, "boot plan", misses)


# Trace-note kinds: the facts the after-warmup checks read, replayed for a
# verify graph bound without tracing it (lowered-graph store, shared compile).
_ENGAGED_NOTE = "dsv41.l2_verify_mk.engaged"
_DEFERRED_NOTE = "dsv41.l2_verify_mk.deferred"
_FLUSHED_NOTE = "dsv41.l2_verify_mk.flushed"


def _note_engagement(segment: tuple, rows: int, why, exit_layer) -> None:
    """The hook's decision for ``segment`` in a verify trace of ``rows`` rows."""
    _apply_engagement(segment, rows, why, exit_layer)
    trace_notes.record(_ENGAGED_NOTE, [list(segment), rows, why, exit_layer])


def _apply_engagement(segment: tuple, rows: int, why, exit_layer) -> None:
    bucket = _ENGAGED.setdefault(rows, {})
    if bucket.get(segment) is None:
        bucket[segment] = why
    if why is None and exit_layer is not None:
        _EXITS[(rows, segment)] = exit_layer


def _replay_engagement(note: list) -> None:
    segment, rows, why, exit_layer = note
    _apply_engagement(tuple(segment), rows, why, exit_layer)


trace_notes.register_replay(_ENGAGED_NOTE, _replay_engagement)


def check_engagement() -> None:
    """After warmup (every rank): each expected segment engaged in every verify
    rows bucket a warmup trace reached (with a count: that many per bucket).
    Logs the engaged segments per bucket on one line, then raises on a miss."""
    if not _EXPECT or not _PLAN:
        return
    expect, plan = _EXPECT[0], _PLAN[0]
    if not expect.segments and not expect.count:
        return
    buckets, misses = [], []
    for rows in sorted(_ENGAGED):
        decided = {(s[0], s[-1]): why for s, why in _ENGAGED[rows].items()}
        engaged = sorted(s for s, why in _ENGAGED[rows].items() if why is None)
        names = ",".join(
            prog.segment_name(s)
            + (f">{_EXITS[(rows, s)]}" if (rows, s) in _EXITS else "")
            for s in engaged
        )
        buckets.append(f"{rows}:{names or 'none'}")
        if expect.count:
            if len(engaged) < expect.count:
                misses += [
                    (f"rows={rows} {prog.segment_name(pair)}", why)
                    for pair, why in sorted(decided.items())
                    if why is not None
                ] or [(f"rows={rows}", f"engaged={len(engaged)}<{expect.count}")]
            continue
        for pair in expect.segments:
            if pair in decided and decided[pair] is None:
                continue
            why = decided.get(pair) or _plan_why(plan, pair)
            if why == "not_built":  # built at load, never reached at these rows
                why = "not_called"
            misses.append((f"rows={rows} {prog.segment_name(pair)}", why))
    if not _ENGAGED:
        misses.append(("verify", "no_verify_trace_reached_the_hook"))
    logger.info(
        "[dsv41] site=%s engaged rows=%s expect=%s missing=%s",
        SITE,
        ";".join(buckets) or "none",
        _expect_text(expect),
        ",".join(name.replace(" ", ":") for name, _ in misses) or "none",
    )
    if misses:
        raise _engagement_error(expect, "warmup", misses)


def after_warmup(result, runner, *_args, **_kwargs):
    """AFTER TpuGraphRunner._finish_warmup (on every rank, before the server
    reports ready): check_engagement for the target model's runner."""
    if type(runner.model).__name__ != "DeepseekV4ForCausalLM":  # the draft's runner
        return result
    model = _MODEL[0]() if _MODEL else None
    if model is not None and runner.model.model is model:
        check_engagement()
        check_writer()
        _check_l01()
    return result


# --------------------------------------------------------------------------- #
# Load-time buffers: the small-tensor slab and the stacked expert tables.
# --------------------------------------------------------------------------- #
def slab_rows(layers) -> torch.Tensor:
    """[L, SMALL_LANES] f32 on the host: each layer's small tensors at
    l2_mk_program.SMALL_LAYOUT (kernels/l2_mk_segment.small_slab's layout; bf16
    norms widen exactly, [N, 1] scales flatten)."""
    out = torch.zeros((len(layers), prog.SMALL_LANES), dtype=torch.float32)
    for row, layer in enumerate(layers):
        named = dict(zip(prog.LAYER_WEIGHTS + prog.EXPERT_TABLES, layer_weights(layer)))
        for name, (offset, n) in prog.SMALL_LAYOUT.items():
            value = named[name].detach().to("cpu").reshape(-1).to(torch.float32)
            if value.numel() != n:
                raise ValueError(
                    f"L2 verify megakernel slab: {name} of layer {layer.layer_id} has "
                    f"{value.numel()} elements, expected {n}"
                )
            out[row, offset : offset + n] = value
    return out


def _upload(host: torch.Tensor, device: torch.device) -> torch.Tensor:
    out = host.to(device)
    if device.type != "cpu":
        torch.accelerator.synchronize()  # a leaf device buffer before any trace
    return out


def _buffer_reason(model, segment: tuple, index_ok: bool = False) -> Optional[str]:
    """The per-layer gate of ``segment`` (no forward state): None when its load
    buffers are worth building. ``index_ok``: an index layer leads it."""
    layers = [model.layers[i] for i in segment]
    for position, layer in enumerate(layers):
        why = _layer_reason(layer, index_ok=index_ok and not position)
        if why is None and position and layer.engram is not None:
            why = "engram"
        if why is not None:
            return f"{why}@{layer.layer_id}"
    if len({layer.self_attn.compress_ratio for layer in layers}) != 1:
        return "ratios"
    return None


def build_buffers(model, plan: Plan) -> tuple:
    """Per call of every allowed segment the gate admits: the slab on its first
    layer (with a row for the segment's exit layer after its last call's), and,
    for a multi-layer call, its layers' expert tables moved into one stack
    (local_expert_moe.stack_layers). Returns (segments built, bytes per device
    now held in stacks: moved, not copied)."""
    from sglang_tpu.models.deepseek_v41 import local_expert_moe as lem

    built, slabs, stacked = [], [], 0
    for segment in plan.segments:
        if not _allowed(plan, segment):
            continue
        why = _buffer_reason(model, segment, index_ok=_leads(plan, segment))
        if why is not None:
            logger.info(
                "[dsv41] site=%s segment=%s buffers=False why=%s",
                SITE,
                prog.segment_name(segment),
                why,
            )
            _PLAN_WHY[(segment[0], segment[-1])] = f"buffers:{why}"
            continue
        units = prog.calls(segment, plan.mode)
        exit_layer = _exit_layer(plan, segment)
        for unit in units:
            layers = [model.layers[i] for i in unit]
            first = layers[0]
            device = first.input_layernorm.weight.device
            last = unit is units[-1] and exit_layer is not None
            rows = unit + ((exit_layer,) if last else ())
            slab = slab_rows([model.layers[i] for i in rows])
            setattr(first, _SLAB_ATTR, _upload(slab, device))
            for layer in layers:
                w13 = layer.mlp.shared_experts.gate_up_proj.weight
                to = w13.device if w13.device.type == "meta" else device
                setattr(layer, _SH13_ATTR, _upload(sh13_padded(w13), to))
            if len(unit) > 1:
                tables = lem.stack_layers([layer.mlp.experts for layer in layers])
                stacked += sum(t.numel() * t.element_size() for t in tables)
            slabs.append((unit, rows))
        built.append(segment)
    _BUILT[:] = slabs
    return built, stacked


def refresh_buffers(*_args, **_kwargs) -> None:
    """After a weight update or reset: rewrite every slab in place (compiled
    graphs read it by path). The stacked expert tables are the layers' local
    expert tables, which local_expert_moe converts once at load, so they stay."""
    model = _MODEL[0]() if _MODEL else None
    if model is None:
        return
    for unit, rows in _BUILT:  # rows: the call's layers, then its exit layer if any
        slab = getattr(model.layers[unit[0]], _SLAB_ATTR)
        slab.copy_(slab_rows([model.layers[i] for i in rows]).to(slab.device))
        for i in unit:
            layer = model.layers[i]
            padded = getattr(layer, _SH13_ATTR)
            w13 = layer.mlp.shared_experts.gate_up_proj.weight
            padded.copy_(sh13_padded(w13).to(padded.device))
    if _PLAN and _PLAN[0].l01:
        from sglang_tpu.models.deepseek_v41 import l2_mk_l01

        l2_mk_l01.refresh(model.layers[0], model.layers[1].engram)
    if _EXIT_ENGRAM_BUILT:
        from sglang_tpu.models.deepseek_v41 import l2_mk_l01

        for layer_id in _EXIT_ENGRAM_BUILT:
            l2_mk_l01.refresh(model.layers[layer_id], model.layers[layer_id].engram)


def call_buffers(model, layer_ids: tuple) -> list:
    """[slab, w1, w2, s1, s2] of the call over ``layer_ids``, read per call from
    the layer attributes (the direct tracer lifts them by path): the first
    layer's expert tables, which are the call's stack for a multi-layer call."""
    from sglang_tpu.models.deepseek_v41 import local_expert_moe as lem

    first = model.layers[layer_ids[0]]
    experts = first.mlp.experts
    return [getattr(first, _SLAB_ATTR), *(getattr(experts, n) for n in lem.TABLES)]


def replica_buffers(model, layer_ids: tuple) -> list:
    """The call's l2_mk_replicas operands (prog.REPLICA_OPERANDS), read per call
    from its first layer's attributes as call_buffers' are."""
    from sglang_tpu.models.deepseek_v41 import l2_mk_replicas

    return l2_mk_replicas.operands(model.layers[layer_ids[0]])


def _buffers_reason(plan: Plan, model, segment: tuple) -> Optional[str]:
    from sglang_tpu.models.deepseek_v41 import l2_mk_replicas
    from sglang_tpu.models.deepseek_v41 import local_expert_moe as lem

    for unit in prog.calls(segment, plan.mode):
        first = model.layers[unit[0]]
        stack_96r = bool(plan.replicas) and bool(
            dict(_call_knobs(plan, unit)).get("mk_att_stack_96r", 0)
        )
        stride = (
            l2_mk_replicas.N_LOCAL + plan.replicas // l2_mk_replicas.EP
            if stack_96r
            else None
        )
        if getattr(first, _SLAB_ATTR, None) is None or (
            len(unit) > 1
            and not lem.stacked_together(
                [model.layers[i].mlp.experts for i in unit], stride=stride
            )
        ):
            return f"no_buffers@{unit[0]}"
        if stack_96r:
            if (
                getattr(first.mlp.experts, lem.W1).shape[0] != len(unit) * stride
                or l2_mk_replicas.flex_operand(first) is None
            ):
                return f"no_replicas@{unit[0]}"
        elif plan.replicas and None in l2_mk_replicas.operands(first):
            return f"no_replicas@{unit[0]}"
    return None


# --------------------------------------------------------------------------- #
# SGLANG_TPU_DSV41_L2_MK_REPLICAS: the hot set and the replica operands.
# --------------------------------------------------------------------------- #
def replica_hot_set(plan: Plan, units):
    """The flag's l2_mk_replicas.HotSet for the calls over ``units`` (the layer
    ids of each call build_buffers built), or None (flag off). The flag set and
    unusable fails the boot: a trial would otherwise measure the kernel without
    replicas."""
    from sglang_tpu.models.deepseek_v41 import expert_layout, l2_mk_replicas

    path = l2_mk_replicas.file_path()
    if path is None:
        return None
    where = f"SGLANG_TPU_DSV41_L2_MK_REPLICAS={path}"
    if plan.kernel != _KERNEL:
        raise ValueError(f"{where} runs in the {_KERNEL} kernel, not {plan.kernel}")
    explicit = [plan.knobs, *(knobs for _, knobs in plan.knobs_by_layers)]
    if any("mk_replicas" in dict(knobs) for knobs in explicit):
        raise ValueError(f"{where}: mk_replicas comes from this flag, not the knob strings")
    for unit in units:
        if not dict(_call_knobs(plan, unit)).get("mk_dedup_vec"):
            raise ValueError(
                f"{where}: the call {prog.segment_name(unit)} needs mk_dedup_vec=1 "
                "(the replica slots are lanes of the vector dedup)"
            )
    layers = sorted({layer for unit in units for layer in unit})
    return l2_mk_replicas.load(path, layers, expert_layout.active_layout())


def build_replicas(
    model, hot, me: int, gather, upload, plan: Optional[Plan] = None
) -> tuple:
    """Each built call's replica operands on its first layer (after
    build_buffers stacked its tables); every rank enters ``gather`` alike.
    When a call's knobs enable mk_att_stack_96r, interleaves the R replica rows
    directly into the call's expert tables ([L * (96 + R), ...]) and stores only
    rflex. Returns (calls, bytes per device)."""
    from sglang_tpu.models.deepseek_v41 import l2_mk_replicas

    calls = held = 0
    for unit, _ in _BUILT:
        first = model.layers[unit[0]]
        stack_96r = plan is not None and bool(
            dict(_call_knobs(plan, unit)).get("mk_att_stack_96r", 0)
        )
        if stack_96r:
            held += l2_mk_replicas.install_stacked(
                [model.layers[i] for i in unit], unit, hot, me, gather, upload
            )
        else:
            held += l2_mk_replicas.install(
                first, first.mlp.experts, unit, hot, me, gather, upload
            )
        calls += 1
    return calls, held


def _install_replicas(model, hot, plan: Optional[Plan] = None) -> None:
    """build_replicas over the TP group (rank tables via one all-gather per layer)."""
    import time

    from sglang_tpu import twoshot_all_reduce
    from sglang_tpu.models.deepseek_v41 import l2_mk_replicas

    if not _BUILT:  # check_boot names the segments the plan left out
        logger.info("[dsv41] site=%s used=False why=no_calls", l2_mk_replicas.SITE)
        return
    start = time.perf_counter()
    me = twoshot_all_reduce._mesh_rank(prog.WORLD)
    device = model.layers[_BUILT[0][0][0]].input_layernorm.weight.device
    calls, held = build_replicas(
        model,
        hot,
        me,
        l2_mk_replicas.tp_gather(me, prog.WORLD, device),
        lambda host: _upload(host, device),
        plan=plan,
    )
    l2_mk_replicas.log_boot(hot, calls, held, time.perf_counter() - start)


# --------------------------------------------------------------------------- #
# SGLANG_TPU_DSV41_L2_VERIFY_MK_L01: layers 0 + 1 as one call (l2_mk_l01).
# --------------------------------------------------------------------------- #
_L01_NOTE = "dsv41.l2_verify_mk.l01"
_L01_SEEN: dict = {}  # rows -> why (None: engaged), this process's traces and replays


def _l01_layers_reason(plan: Plan, model) -> Optional[str]:
    """Why the boot cannot build the L0 + L1 call (load-time facts), or None."""
    from sglang_tpu.models.deepseek_v41 import l2_mk_l01

    if plan.kernel != _KERNEL:
        return f"kernel={plan.kernel}"
    if len(model.layers) < 3 or model.end_layer < 3:
        return "layers"
    l0, l1 = model.layers[0], model.layers[1]
    if l0.engram is not None or l1.engram is None:
        return "engram_layers"
    if (l0.self_attn.compress_ratio, l1.self_attn.compress_ratio) != (0, 0):
        return "ratios"
    for layer in (l0, l1):
        attn = layer.self_attn
        if layer.layer_id in plan.index_layers or (
            attn.compressor is not None or attn.indexer is not None
        ):
            return f"index_layer@{layer.layer_id}"
        why = _layer_form_reason(layer)
        if why is not None:
            return f"{why}@{layer.layer_id}"
    if _constants(l0) != _constants(l1):
        return "constants"
    if _rope_table(l0) is not _rope_table(l1):
        return "rope_tables"
    return l2_mk_l01.engram_reason(l1.engram, _serves_images())


def _l01_exit_layer(plan: Plan, model) -> Optional[int]:
    """With SGLANG_TPU_DSV41_L2_VERIFY_MK_L01_PARITY and index='split', layer 2
    when its K-9 seam + qa epilogue can run as the L0 + L1 call's exit."""
    if not plan.l01_parity or plan.index != "split":
        return None
    following = prog.L01_LAYERS[-1] + 1
    if following not in plan.index_layers or following >= len(model.layers):
        return None
    layer = model.layers[following]
    why = (
        "engram"
        if layer.engram is not None
        else _layer_reason(layer, index_ok=True)
        or _exit_structure_reason(model, prog.L01_LAYERS[0], following)
    )
    if why is None:
        return following
    logger.info(
        "[dsv41] site=l2_mk_l01 exit=%d used=False why=%s",
        following,
        why,
    )
    return None


def _build_l01(model, plan: Plan) -> tuple:
    """The L0 + L1 call's load buffers (build_buffers' slab, padded shared w13 and
    stacked expert tables for (0, 1), and layer 1's wkv slice in the kernel's
    layout), registered for refresh_buffers. Returns (built, exit_layer)."""
    import time

    from sglang_tpu.models.deepseek_v41 import l2_mk_l01
    from sglang_tpu.models.deepseek_v41 import local_expert_moe as lem

    why = _l01_layers_reason(plan, model)
    if why is not None:
        l2_mk_l01.log_boot(False, why)
        return False, None
    start = time.perf_counter()
    unit = prog.L01_LAYERS
    exit_layer = _l01_exit_layer(plan, model)
    slab_ids = unit + ((exit_layer,) if exit_layer is not None else ())
    layers = [model.layers[i] for i in unit]
    device = layers[0].input_layernorm.weight.device
    setattr(
        layers[0],
        _SLAB_ATTR,
        _upload(slab_rows([model.layers[i] for i in slab_ids]), device),
    )
    for layer in layers:
        w13 = layer.mlp.shared_experts.gate_up_proj.weight
        to = w13.device if w13.device.type == "meta" else device
        setattr(layer, _SH13_ATTR, _upload(sh13_padded(w13), to))
    lem.stack_layers([layer.mlp.experts for layer in layers])
    nbytes = l2_mk_l01.install(
        layers[0], layers[1].engram, lambda host: _upload(host, device)
    )
    _BUILT.append((unit, slab_ids))
    l2_mk_l01.log_boot(
        True,
        None,
        nbytes,
        time.perf_counter() - start,
        mxfp4=bool(getattr(layers[1].engram.embed, "mxfp4", False)),
        parity=plan.l01_parity,
        trow=plan.trow,
        exit_layer=exit_layer,
    )
    return True, exit_layer


def _l01_reason(plan: Plan, model, state, forward_batch, rows: int) -> Optional[str]:
    """Why this forward keeps layers 0 and 1 unfused, or None."""
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.model_executor.forward_context import get_attn_backend

    if not forward_batch.forward_mode.is_target_verify():
        return "not_verify"
    streams = state.streams
    if not isinstance(streams, torch.Tensor) or state.pre is not None:
        return "state"  # layer 0's entry: the broadcast embedding, no pre yet
    if (
        streams.device.type != "tpu"
        or streams.dtype != torch.bfloat16
        or tuple(streams.shape[1:]) != (prog.MULT, prog.HIDDEN)
    ):
        return "residual"
    why = prog.rows_reason(rows, plan.loop_max_rows)
    if why is not None:
        return why
    if is_batch_invariant_mode_enabled():
        return "batch_invariant"
    from sglang_tpu.models.deepseek_v41 import local_expert_moe as lem

    l0, l1 = (model.layers[i] for i in prog.L01_LAYERS)
    if l1.engram.image_token_id is not None:
        return "engram_image_tokens"  # the gate still masks them; the kernel has no mask
    if getattr(l0, _SLAB_ATTR, None) is None or not lem.stacked_together(
        [l0.mlp.experts, l1.mlp.experts]
    ):
        return "no_buffers"
    backend = get_attn_backend()
    stop = backend.decoder_stop_layer
    if stop is not None and stop <= prog.L01_LAYERS[-1]:
        return "decoder_stop"
    md = backend.get_or_create_metadata(forward_batch)
    if md.swa_window_plan is not None:
        return "swa_window_plan"
    if md.positions.shape[0] != rows:
        return f"metadata_rows={md.positions.shape[0]}"
    return None


def _log_l01(rows: int, why: Optional[str]) -> None:
    """The per-rows engagement line (first time per rows and reason)."""
    if why is None or rows not in _L01_SEEN:
        _L01_SEEN[rows] = why
    key = ("l01", rows, why)
    if key in _LOGGED:
        return
    _LOGGED.add(key)
    logger.info(
        "[dsv41] site=l2_mk_l01 rows=%d used=%s%s",
        rows,
        why is None,
        "" if why is None else f" why={why}",
    )


def _note_l01(rows: int, why: Optional[str]) -> None:
    _log_l01(rows, why)
    trace_notes.record(_L01_NOTE, [rows, why])


trace_notes.register_replay(_L01_NOTE, lambda note: _log_l01(*note))


def _check_l01() -> None:
    """After warmup (every rank): one line with each verify rows bucket's outcome."""
    if not _PLAN or not _PLAN[0].l01:
        return
    logger.info(
        "[dsv41] site=l2_mk_l01 warm rows=%s",
        ",".join(
            f"{rows}:{'used' if why is None else why}"
            for rows, why in sorted(_L01_SEEN.items())
        )
        or "none",
    )


def _try_l01(plan: Plan, layer, state, forward_batch):
    """At layer 0 of a verify: the L0 + L1 call, returning layer 1's stand-in (its
    Engram marked applied, so the model loop's is a pass-through); None to run
    layer 0 unfused."""
    from sglang.srt.models.deepseek_v4_mhc import HcState
    from sglang_tpu.models.deepseek_v41 import l2_mk_l01

    model = _MODEL[0]() if _MODEL else None
    if model is None or layer.layer_id != 0 or model.layers[0] is not layer:
        return None
    rows = (
        int(state.streams.shape[0]) if isinstance(state.streams, torch.Tensor) else 0
    )
    why = _l01_reason(plan, model, state, forward_batch, rows)
    operands = None
    if why is None:
        engram = model.layers[1].engram
        operands, why = l2_mk_l01.forward_operands(
            layer, engram, forward_batch, rows, _engram_gate_weight(engram)
        )
    if why != "not_verify":
        _note_l01(rows, why)
    if why is not None:
        return None
    _STAND_INS.clear()
    _ENGRAM_DONE.clear()
    shared, pool = _l01_step_inputs(
        model, forward_batch, rows, use_padded_rope=(plan.kernel != "stub")
    )
    streams = state.residual
    state.release()
    # The entry gates are unread (layer 0's K-9 writes them): the identity seam's.
    post = torch.zeros((rows, prog.MULT), dtype=torch.float32, device=streams.device)
    eye = torch.eye(prog.MULT, dtype=torch.float32, device=streams.device)
    carried = dict(
        y=streams[:, 0].contiguous(),  # hc_broadcast's copies: the embedding rows
        residual=streams.flatten(1),
        post=post,
        comb=eye.expand(rows, prog.MULT, prog.MULT).contiguous(),
        pre=torch.zeros_like(post),
    )
    exit_layer = plan.l01_exit
    if exit_layer is not None:
        from sglang.srt.model_executor.forward_context import get_attn_backend

        if (
            exit_layer >= model.end_layer
            or get_attn_backend().decoder_stop_layer == exit_layer
        ):
            exit_layer = None
    (y, flat, post, comb, pre), _, exits = _call(
        plan,
        model,
        prog.L01_LAYERS,
        "pending_y",
        shared,
        pool,
        carried,
        exit_layer=exit_layer,
        l01=operands,
    )
    pending = _Pending(
        next_layer=1,
        last_layer=1,
        y=y,
        residual=flat.view(rows, prog.MULT, prog.HIDDEN),
        post=post,
        comb=comb,
        pre=pre,
        captures={},
        exit=exits,
    )
    # Layer 1's Engram reads the stand-in's streams before layer 1 runs:
    # skip_applied_engram passes them through, forward_layer then takes the stand-in.
    stand_in = HcState(flat)
    _STAND_INS[id(stand_in)] = (stand_in, pending)
    _ENGRAM_DONE[:] = [_EngramDone(1, stand_in)]
    return stand_in


def _l01_step_inputs(
    model, forward_batch, rows: int, *, use_padded_rope: bool = False
):
    """_step_inputs for the L0 + L1 call: layer 0's RoPE table, no gathered group
    (ratio-0 layers read no records: placeholders the kernel never reads)."""
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang_tpu import twoshot_all_reduce
    from sglang_tpu.models.deepseek_v41 import local_expert_moe

    backend = get_attn_backend()
    md = backend.get_or_create_metadata(forward_batch)
    backend._swa_metadata(md)
    table = _rope_table(model.layers[0])
    rope_operand = table
    inv_operand = None
    if use_padded_rope:
        padded_fn = getattr(backend, "_shared_rope_rows_padded", None)
        if padded_fn is not None:
            padded_rope = padded_fn(table, md)
            if padded_rope is not None:
                rope_operand = padded_rope
                inv_pad_fn = getattr(backend, "_attention_cos_sin_padded", None)
                if inv_pad_fn is not None:
                    inv_operand = inv_pad_fn(table, md)
    if inv_operand is None:
        inv_operand = backend._attention_cos_sin(table, md)
    device = md.positions.device
    i32 = torch.int32
    live = local_expert_moe._moe_row_bound()
    if live is None:
        live = md.query_start_loc[-1:]
    step = {
        "rank": twoshot_all_reduce._rank_tensor(device),
        "positions": md.positions.to(i32),
        "rope_table": rope_operand,
        "inv_rope": inv_operand,
        "starts": md.query_start_loc.to(i32),
        "swa_meta": md.swa_meta.to(i32),
        "main_words": torch.zeros((1, 8, 128), dtype=i32, device=device),
        "main_scales": torch.zeros((rows, 512), dtype=torch.float32, device=device),
        "main_counts": torch.zeros((rows,), dtype=i32, device=device),
        "swa_records": md.swa_write_records.to(i32),
        "n_live": live.reshape(1).to(i32),
    }
    return step, backend.token_to_kv_pool


# --------------------------------------------------------------------------- #
# The forward hook.
# --------------------------------------------------------------------------- #
_ARGS = ("positions", "state", "input_ids", "forward_batch", "input_ids_global")


def forward_layer(original, layer, *args, **kwargs):
    """AROUND NonCudaDecoderMixin.forward_hc_pre_from_prev."""
    bound = dict(zip(_ARGS, args))
    bound.update(kwargs)
    state = bound["state"]
    pending = _take_stand_in(state)
    if pending is not None:
        return _continue(layer, pending)
    if _ENGRAM_DONE:
        state = _take_engram_exit(layer, state)
        # The L0 + L1 call's stand-in, back through layer 1's skipped Engram.
        pending = _take_stand_in(state)
        if pending is not None:
            return _continue(layer, pending)
        if "state" in kwargs:
            kwargs["state"] = state
        else:
            args = (*args[:1], state, *args[2:])
    if _PLAN:
        if _PLAN[0].l01:
            out = _try_l01(_PLAN[0], layer, state, bound["forward_batch"])
            if out is not None:
                return out
        out = _try_segment(
            _PLAN[0], layer, state, bound["forward_batch"], bound["positions"]
        )
        if out is not None:
            return out
    return original(layer, *args, **kwargs)


def _segment_of(plan: Plan, layer) -> Optional[tuple]:
    model = _MODEL[0]() if _MODEL else None
    if model is None:
        return None
    # Only the target decoder's own layers (the mixin also runs NextN layers).
    layer_id = layer.layer_id
    if not 0 <= layer_id < len(model.layers) or model.layers[layer_id] is not layer:
        return None
    for segment in plan.segments:
        if segment[0] == layer_id and _allowed(plan, segment):
            return segment
    return None


def _try_segment(plan: Plan, layer, state, forward_batch, positions):
    segment = _segment_of(plan, layer)
    if segment is None:
        return None
    rows = (
        int(state.residual.shape[0]) if isinstance(state.streams, torch.Tensor) else 0
    )
    why = _call_reason(plan, segment, state, forward_batch, rows)
    if why is not None:
        _log(segment, rows, why)
        return None
    exit_layer = _exit_of(plan, segment, forward_batch, rows)
    engram = None
    if exit_layer is not None and _MODEL[0]().layers[exit_layer].engram is not None:
        if plan.engram_exit_fused:
            engram = _engram_exit_fused_operands(segment, exit_layer, forward_batch, rows)
        else:
            engram = _engram_exit_operands(segment, exit_layer, forward_batch, rows)
        if engram is None:  # logged: the call closes before the Engram layer
            exit_layer = None
    if _leads(plan, segment):
        from sglang_tpu.models.deepseek_v41 import sc_wait_fills

        enter = "attention"
        fill = _topk_fill(plan, segment)
        with (
            topk_fill.armed(fill),
            sc_wait_fills.engram_exit_context(engram is not None),
        ):
            residual, entry = _index_entry(layer, state, positions, forward_batch)
        if fill is not None:
            _log_fill(segment, rows, fill.why)
    else:
        enter, entry = _entry(state)
        residual = state.residual
        state.release()
    _log(segment, rows, None, enter, exit_layer, engram is not None)
    if plan.trow:
        _log_trow(segment, rows, None if plan.kernel == _KERNEL else "kernel")
    if plan.replicas:
        _log_replicas(segment, rows, plan.replicas)
    return _run(
        plan, segment, residual, forward_batch, enter, entry, exit_layer, engram
    )


def _log(
    segment: tuple,
    rows: int,
    why: Optional[str],
    enter: str = "",
    exit_layer: Optional[int] = None,
    engram: bool = False,
) -> None:
    if why != "not_verify":
        _note_engagement(segment, rows, why, exit_layer)
    key = (segment, rows, why, enter, exit_layer, engram)
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(
            "[dsv41] site=%s segment=%s rows=%d used=%s%s%s",
            SITE,
            prog.segment_name(segment),
            rows,
            why is None,
            f" entry={enter}" if why is None else f" why={why}",
            (f" exit=pre{exit_layer}" + ("_eg" if engram else ""))
            if exit_layer is not None
            else "",
        )


def _call_reason(plan: Plan, segment, state, forward_batch, rows: int):
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    if not forward_batch.forward_mode.is_target_verify():
        return "not_verify"
    if not isinstance(state.streams, torch.Tensor) or state.pre is None:
        return "state"
    residual = state.residual
    if residual.device.type != "tpu" or residual.dtype != torch.bfloat16:
        return "residual"
    why = prog.rows_reason(rows, plan.loop_max_rows, plan.max_rows)
    if why is not None:
        return why
    if is_batch_invariant_mode_enabled():
        return "batch_invariant"
    model = _MODEL[0]()
    leads = _leads(plan, segment)
    why = segment_reason(model, segment, leads) or _buffers_reason(plan, model, segment)
    if why is not None:
        return why
    return _forward_reason(model, segment, forward_batch, rows, leads)


def _forward_reason(
    model, segment, forward_batch, rows: int, leads: bool = False
) -> Optional[str]:
    """Conditions of this forward (backend metadata, loop bounds, captures).
    ``leads``: the segment's first layer is its index layer, which gathers the
    group's records in the hook (``_index_entry``) instead of before it."""
    from sglang.srt.model_executor.forward_context import get_attn_backend

    first, last = segment[0], segment[-1]
    inner = set(segment[1:])
    if last >= model.end_layer:
        return "loop_end"
    backend = get_attn_backend()
    if backend.decoder_stop_layer is not None and backend.decoder_stop_layer in inner:
        return "decoder_stop"
    md = backend.get_or_create_metadata(forward_batch)
    group_map = backend.gather_groups_for(md)
    groups = {group_map.get(i, (i, i))[0] for i in segment}
    if leads:  # one group, which the leading index layer gathers
        grouped = groups == {first}
    else:  # one group, gathered before the segment
        grouped = len(groups) == 1 and min(groups) < first
    if not grouped:
        return f"gather_groups={sorted(groups)}"
    if md.swa_window_plan is not None:
        return "swa_window_plan"
    if md.positions.shape[0] != rows:
        return f"metadata_rows={md.positions.shape[0]}"
    if not leads and md.gathered_main.get(min(groups)) is None:
        return "no_gathered_main"
    return None


def _exit_of(plan: Plan, segment: tuple, forward_batch, rows: int) -> Optional[int]:
    """The plan's exit layer of the segment when this forward may run it in the
    call: not the layer decoder replay's bucket-0 loop stops before (nothing
    takes its stash), its K-9 constants and RoPE table the call's, and with
    Engram at most ENGRAM_MAX_ROWS rows (the kernel's kv tile)."""
    from sglang.srt.model_executor.forward_context import get_attn_backend

    exit_layer = _exit_layer(plan, segment)
    if exit_layer is None:
        return None
    model = _MODEL[0]()
    if exit_layer >= model.end_layer:
        why = "loop_end"
    elif get_attn_backend().decoder_stop_layer == exit_layer:
        why = "decoder_stop"
    elif model.layers[exit_layer].engram is not None and rows > _engram_max_rows():
        why = f"engram_rows>{_engram_max_rows()}"
    else:
        key = ("exit", segment[0], exit_layer)
        if key not in _SEGMENT_REASON:
            _SEGMENT_REASON[key] = _exit_structure_reason(model, segment[0], exit_layer)
        why = _SEGMENT_REASON[key]
    if why is None:
        return exit_layer
    if (segment, exit_layer, why) not in _LOGGED:
        _LOGGED.add((segment, exit_layer, why))
        logger.info(
            "[dsv41] site=%s segment=%s exit=%d used=False why=%s",
            SITE,
            prog.segment_name(segment),
            exit_layer,
            why,
        )
    return None


def _exit_structure_reason(model, first: int, exit_layer: int) -> Optional[str]:
    """The exit layer's K-9 runs on the call's constants and RoPE rows (its
    first layer's): they must be the exit layer's own."""
    call, seam = model.layers[first], model.layers[exit_layer]
    # (rms_eps, hc_eps, sinkhorn, norm_eps, qa_eps): what K-9 and qa read
    if _constants(call)[1:6] != _constants(seam)[1:6]:
        return "constants"
    if _rope_table(call) is not _rope_table(seam):
        return "rope_tables"
    return None


def _index_entry(layer, state, positions, forward_batch) -> tuple:
    """(residual, entry operands) of a call led by index layer ``layer``: its own
    path up to CSA2 as its unfused forward runs it (attention input and gate
    triplet as run_attn_hc / run_attn_post take them, the attention module's
    ``_forward_prepare``: q, kv, compressor, index K, main-KV publish, indexer,
    SparseCore selection), then its group's record gather, which the call
    attends with its own SWA window."""
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.models import deepseek_v4_mhc as mhc
    from sglang_tpu.models.deepseek_v41 import sc_wait_fills

    attn, hc = layer.self_attn, layer.attn_hc
    residual = state.residual
    x = mhc.combine(hc, state)
    stats = state.stats if state.stats is not None else mhc.mix_stats(hc, residual)
    state.release()
    backend = get_attn_backend()
    rows, mult = residual.shape[0], prog.MULT
    model = _MODEL[0]() if _MODEL else None
    plan = _PLAN[0] if _PLAN else None
    engram_exit_fused_active = bool(
        plan is not None
        and plan.engram_exit_fused
        and rows <= _engram_max_rows()
        and _EXIT_ENGRAM_BUILT
    )
    x, sc_fill = sc_wait_fills.before_index_prepare(
        model,
        layer,
        x,
        forward_batch,
        engram_exit_fused_active=engram_exit_fused_active,
    )
    with publish_defer.armed(layer.layer_id, rows) as pending:
        with attn.maybe_use_decode_attn_tp(forward_batch):
            q, kv = attn._forward_prepare(x, positions, forward_batch, backend)
    if sc_fill is not None:
        sc_fill.finish(backend, forward_batch, attn.compress_ratio)
    backend.gather_main_group(
        layer_id=layer.layer_id,
        compress_ratio=attn.compress_ratio,
        forward_batch=forward_batch,
    )
    if pending is not None and pending.taken:
        words, _, _ = backend.get_or_create_metadata(forward_batch).gathered_main[
            layer.layer_id
        ]
        # A candidate source's deferred publication starts after its gather.
        publish_defer.finish(pending, words)
    pre, post, comb = stats
    return residual, dict(
        post=post.reshape(rows, mult),
        comb=comb.reshape(rows, mult, mult),
        pre=pre.reshape(rows, mult),
        q=q.reshape(rows, -1),
        kv=kv.reshape(rows, prog.HEAD_DIM),
    )


# --------------------------------------------------------------------------- #
# Segment structure and weights (checked once per segment).
# --------------------------------------------------------------------------- #
def segment_reason(model, segment: tuple, leads: bool = False) -> Optional[str]:
    if segment not in _SEGMENT_REASON:
        _SEGMENT_REASON[segment] = _structural_reason(model, segment, leads)
    return _SEGMENT_REASON[segment]


def _structural_reason(model, segment: tuple, leads: bool = False) -> Optional[str]:
    """``leads``: an index layer leads the segment (index "post" / "split")."""
    layers = [model.layers[i] for i in segment]
    for position, layer in enumerate(layers):
        why = _layer_reason(layer, index_ok=leads and not position)
        if why is None and position and layer.engram is not None:
            why = "engram"
        if why is not None:
            return f"{why}@{layer.layer_id}"
    kinds = {layer.self_attn.compress_ratio for layer in layers}
    if len(kinds) != 1:
        return f"ratios={sorted(kinds)}"
    constants = {_constants(layer) for layer in layers}
    if len(constants) != 1:
        return "constants"
    tables = {id(_rope_table(layer)) for layer in layers}
    if len(tables) != 1:
        return "rope_tables"
    return None


def _layer_reason(layer, index_ok: bool = False) -> Optional[str]:
    """``index_ok``: the layer may be an index layer (it leads its call, which
    enters at its attention; its compressor and indexer run before the call)."""
    attn = layer.self_attn
    if attn.compress_ratio not in (1, 2):
        return f"ratio={attn.compress_ratio}"
    if not index_ok and (attn.compressor is not None or attn.indexer is not None):
        return "index_layer"
    return _layer_form_reason(layer)


def _layer_form_reason(layer) -> Optional[str]:
    """_layer_reason past the layer kind: mHC, attention path and weight forms."""
    from sglang_tpu.models.deepseek_v41 import local_expert_moe, tp8_wo_a

    attn, cfg = layer.self_attn, layer.hc_cfg
    if not cfg.pre_from_prev or (cfg.mult, cfg.hidden) != (prog.MULT, prog.HIDDEN):
        return "mhc"
    if attn.use_mega_attention or not attn.fuse_wqa_wkv:
        return "attention_path"
    if not getattr(attn, tp8_wo_a._ATTR, False):
        return "wo_a_not_fp8"
    if not getattr(layer.mlp.experts, local_expert_moe.READY_ATTR, False):
        return "local_experts"
    if layer.mlp.gate.e_score_correction_bias is None:
        return "router"
    try:
        weights = layer_weights(layer)
    except AttributeError as error:
        return f"missing:{error}"
    return _forms_reason(dict(zip(prog.LAYER_WEIGHTS + prog.EXPERT_TABLES, weights)))


_BF16, _F32 = torch.bfloat16, torch.float32
_FP8, _FP4 = torch.float8_e4m3fn, torch.float4_e2m1fn_x2
# name -> (dtype, rank); None rank: a per-channel scale, [N] or [N, 1].
_FORMS = {
    "attn_mix": (_BF16, 2),
    "attn_scale": (_F32, 1),
    "attn_base": (_F32, 1),
    "attn_norm": (_BF16, 1),
    "qa_w": (_FP8, 2),
    "qa_s": (_F32, None),
    "q_norm": (_BF16, 1),
    "kv_norm": (_BF16, 1),
    "wq_b": (_FP8, 2),
    "wq_b_s": (_F32, None),
    "sink": (_F32, 2),
    "wo_a": (_FP8, 2),
    "wo_a_s": (_F32, None),
    "wo_b": (_FP8, 2),
    "wo_b_s": (_F32, None),
    "ffn_mix": (_BF16, 2),
    "ffn_scale": (_F32, 1),
    "ffn_base": (_F32, 1),
    "ffn_norm": (_BF16, 1),
    "gate_w": (_BF16, 2),
    "gate_bias": (_F32, 1),
    "sh_w13": (_FP8, 2),
    "sh_s13": (_F32, None),
    "sh_w2": (_FP8, 2),
    "sh_s2": (_F32, None),
    "w1": (_FP4, 3),
    "w2": (_FP4, 3),
    "s1": (_F32, 2),
    "s2": (_F32, 2),
}
# Per-channel scale -> the FP8 weight whose output columns it scales.
_SCALE_OF = {
    "qa_s": "qa_w",
    "wq_b_s": "wq_b",
    "wo_a_s": "wo_a",
    "wo_b_s": "wo_b",
    "sh_s13": "sh_w13",
    "sh_s2": "sh_w2",
}


def _forms_reason(weights: dict) -> Optional[str]:
    for name, (dtype, rank) in _FORMS.items():
        t = weights[name]
        if t is None:
            return f"missing:{name}"
        if t.dtype != dtype:
            return f"dtype:{name}={t.dtype}"
        if rank is None:
            columns = weights[_SCALE_OF[name]].shape[1]
            if t.numel() != columns or t.dim() not in (1, 2) or t.shape[0] != columns:
                return f"shape:{name}={tuple(t.shape)}"
        elif t.dim() != rank:
            return f"shape:{name}={tuple(t.shape)}"
    hidden = weights["attn_norm"].shape[0]
    heads = weights["wq_b"].shape[1] // prog.HEAD_DIM
    if hidden != prog.HIDDEN or weights["sink"].shape != (1, heads):
        return f"shape:hidden={hidden},sink={tuple(weights['sink'].shape)}"
    return None


def layer_weights(layer) -> list:
    """The layer's live tensors in LAYER_WEIGHTS + EXPERT_TABLES order. Read per
    call from the modules (never cached), so the direct tracer sees the lifted
    parameters and buffers."""
    from sglang_tpu.models.deepseek_v41.attention_tp import SINK_ROW
    from sglang_tpu.models.deepseek_v41.ops.mhc import _PACKED

    attn, mlp = layer.self_attn, layer.mlp
    shared, experts = mlp.shared_experts, mlp.experts
    return [
        getattr(layer.input_layernorm, _PACKED, None),
        layer.hc_attn_scale,
        layer.hc_attn_base,
        layer.input_layernorm.weight,
        attn.wqkv_a.weight,
        attn.wqkv_a.weight_scale,
        attn.q_norm.weight,
        attn.kv_norm.weight,
        attn.wq_b.weight,
        attn.wq_b.weight_scale,
        getattr(attn.attn_mqa, SINK_ROW, None),
        attn.dsv41_tp8_wa,
        attn.dsv41_tp8_sa,
        attn.wo_b.weight,
        attn.wo_b.weight_scale,
        getattr(layer.post_attention_layernorm, _PACKED, None),
        layer.hc_ffn_scale,
        layer.hc_ffn_base,
        layer.post_attention_layernorm.weight,
        mlp.gate.weight,
        mlp.gate.e_score_correction_bias,
        shared.gate_up_proj.weight,
        shared.gate_up_proj.weight_scale,
        shared.down_proj.weight,
        shared.down_proj.weight_scale,
        experts._local_expert_w1,
        experts._local_expert_w2,
        experts._local_expert_w1_scale,
        experts._local_expert_w2_scale,
    ]


def big_weights(layer) -> list:
    """The layer's live large weights in l2_mk_program.BIG_WEIGHTS order, as
    stored (the router weight as nn.Linear's [384, 5120]); the shared w13 as its
    padded load copy when build_buffers made one."""
    named = dict(zip(prog.LAYER_WEIGHTS + prog.EXPERT_TABLES, layer_weights(layer)))
    padded = getattr(layer, _SH13_ATTR, None)
    if padded is not None:
        named["sh_w13"] = padded
    return [named[name] for name in prog.BIG_WEIGHTS]


def exit_weights(layer) -> list:
    """The exit layer's streamed K-9 weights in l2_mk_program.EXIT_WEIGHTS order
    (its small ones are the call's slab row after its layers)."""
    named = dict(zip(prog.LAYER_WEIGHTS + prog.EXPERT_TABLES, layer_weights(layer)))
    return [named[name] for name in prog.EXIT_WEIGHTS]


def sh13_padded(w13: torch.Tensor) -> torch.Tensor:
    """Host copy of the shared w13 [K, N] with zero columns up to SH13_COLS."""
    w13 = w13.detach()
    host = w13 if w13.device.type == "meta" else w13.cpu()
    out = host.new_zeros((host.shape[0], SH13_COLS))
    out[:, : host.shape[1]] = host
    return out


def _constants(layer) -> tuple:
    """(sm_scale, rms_eps, hc_eps, sinkhorn, norm_eps, qa_eps, logical_inter)."""
    from sglang_tpu.models.deepseek_v41 import local_expert_moe

    cfg = layer.hc_cfg
    _, logical = getattr(layer.mlp.experts, local_expert_moe._KEY_ATTR)
    return (
        float(layer.self_attn.attn_mqa.scaling),
        float(cfg.rms_eps),
        float(cfg.eps),
        int(cfg.sinkhorn_iters),
        float(layer.input_layernorm.variance_epsilon),
        float(layer.self_attn.eps),
        int(logical),
    )


def _rope_table(layer) -> torch.Tensor:
    from sglang_tpu.models.deepseek_v41.attention_backend import rope_table

    return rope_table(layer.self_attn.freqs_cis)


def _static(
    plan: Plan,
    model,
    layer_ids: tuple,
    enter: str,
    captures: tuple = (),
    exit_layer: Optional[int] = None,
    exit_engram: Optional[tuple] = None,
    l01: Optional[tuple] = None,
) -> prog.SegmentStatic:
    # The op selects its program by this key: an exit layer's Engram form is the
    # same in every forward of the boot (its rows bound drops the exit instead).
    # The L0 + L1 call (l01) is the only call over layers (0, 1).
    key = (layer_ids, enter, captures, exit_layer)
    static = _STATICS.get(key)
    if static is not None and (
        static.exit_engram != exit_engram or static.l01 != l01
    ):
        raise RuntimeError(
            f"L2 verify megakernel: call {prog.segment_name(layer_ids)} > {exit_layer} "
            f"with Engram {exit_engram} / L01 {l01}, built with {static.exit_engram} / "
            f"{static.l01}"
        )
    if static is None:
        layer = model.layers[layer_ids[0]]
        sm_scale, rms_eps, hc_eps, sinkhorn, norm_eps, qa_eps, logical = _constants(
            layer
        )
        knobs = (
            _call_knobs(plan, layer_ids)
            if l01 is None
            else prog.l01_knobs(l01, parity=plan.l01_parity, trow=plan.trow)
        )
        eg_mode = prog.exit_engram_mode(exit_engram)
        if eg_mode:
            knobs = tuple(sorted({**dict(knobs), "mk_exit_engram": eg_mode}.items()))
        static = prog.SegmentStatic(
            layers=layer_ids,
            kinds=tuple(model.layers[i].self_attn.compress_ratio for i in layer_ids),
            sm_scale=sm_scale,
            rms_eps=rms_eps,
            hc_eps=hc_eps,
            sinkhorn=sinkhorn,
            norm_eps=norm_eps,
            qa_eps=qa_eps,
            logical_inter=logical,
            topk=plan.topk,
            routed_scale=float(layer.mlp.routed_scaling_factor),
            moe_tp=plan.moe_tp,
            kernel=plan.kernel,
            writer=plan.writer,
            enter=enter,
            stacked=len(layer_ids) > 1,
            knobs=knobs,
            captures=captures,
            exit_layer=exit_layer,
            exit_engram=exit_engram,
            l01=l01,
        )
        _STATICS[key] = static
    return static


# --------------------------------------------------------------------------- #
# Running a segment.
# --------------------------------------------------------------------------- #
def _identity_seam(residual: torch.Tensor):
    """prog.identity_seam in torch: (y, post, comb) that fold nothing."""
    rows = residual.shape[0]
    eye = torch.eye(prog.MULT, dtype=torch.float32, device=residual.device)
    return (
        residual.new_zeros((rows, prog.HIDDEN)),
        torch.zeros((rows, prog.MULT), dtype=torch.float32, device=residual.device),
        eye.expand(rows, prog.MULT, prog.MULT).contiguous(),
    )


def _entry(state) -> tuple:
    """(enter, the entry operands) of the segment's first call.

    "residual": the boundary into this layer was the G-B-lite chain
    (qa_chain_op.try_boundary_qa) with kv RoPE in its epilogue: it stashed
    (q_lora, kv) under the normed input and put this layer's attention gates in
    ``state.stats``; the kernel takes those and skips the first K-9. Otherwise
    "pending_y" with the identity seam over the materialized residual (any
    stash is dropped: the kernel's K-9 recomputes it)."""
    from sglang.srt.models import deepseek_v4_mhc as mhc
    from sglang_tpu.models.deepseek_v41.qa_chain_op import take_precomputed

    taken = None
    if isinstance(state.input, mhc.HcNormed):
        taken = take_precomputed(state.input.rows, with_rope=True)
    rows = state.residual.shape[0]
    if taken is not None and taken[2] and state.stats is not None:
        pre, post, comb = state.stats
        q_lora, kv, _ = taken
        mult = prog.MULT
        if (
            tuple(post.shape) == (rows, mult)
            and tuple(comb.shape) == (rows, mult, mult)
            and tuple(pre.shape) == (rows, mult)
            and tuple(kv.shape) == (rows, prog.HEAD_DIM)
            and q_lora.shape[0] == rows
        ):
            return "residual", dict(post=post, comb=comb, pre=pre, q_lora=q_lora, kv=kv)
    y, post, comb = _identity_seam(state.residual)
    return "pending_y", dict(y=y, post=post, comb=comb, pre=state.pre)


def _step_inputs(
    model, segment: tuple, forward_batch, *, use_padded_rope: bool = False
):
    """The forward's operands every call of the segment shares, and the gathered
    group it consumes (released after its last reader, as _attend_main does)."""
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang_tpu import twoshot_all_reduce
    from sglang_tpu.models.deepseek_v41 import local_expert_moe

    backend = get_attn_backend()
    md = backend.get_or_create_metadata(forward_batch)
    backend._swa_metadata(md)
    first, last = backend.gather_groups_for(md)[segment[0]]
    words, scales, counts = md.gathered_main[first]
    if segment[-1] >= last:
        md.gathered_main.pop(first)
    table = _rope_table(model.layers[segment[0]])
    rope_operand = table
    inv_operand = None
    if use_padded_rope:
        padded_fn = getattr(backend, "_shared_rope_rows_padded", None)
        if padded_fn is not None:
            padded_rope = padded_fn(table, md)
            if padded_rope is not None:
                rope_operand = padded_rope
                inv_pad_fn = getattr(backend, "_attention_cos_sin_padded", None)
                if inv_pad_fn is not None:
                    inv_operand = inv_pad_fn(table, md)
    if inv_operand is None:
        inv_operand = backend._attention_cos_sin(table, md)
    i32 = torch.int32
    # The real verify rows: the forward's MoE row bound (what the unfused
    # LOCAL_EXPERT_LIVE_ROWS path masks with), else csa2's starts[-1].
    live = local_expert_moe._moe_row_bound()
    if live is None:
        live = md.query_start_loc[-1:]
    step = {
        "rank": twoshot_all_reduce._rank_tensor(words.device),
        "positions": md.positions.to(i32),
        "rope_table": rope_operand,
        "inv_rope": inv_operand,
        "starts": md.query_start_loc.to(i32),
        "swa_meta": md.swa_meta.to(i32),
        "main_words": words,
        "main_scales": scales,
        "main_counts": counts.to(i32),
        "swa_records": md.swa_write_records.to(i32),
        "n_live": live.reshape(1).to(i32),
    }
    return step, backend.token_to_kv_pool


def _run(
    plan: Plan,
    segment: tuple,
    residual: torch.Tensor,
    forward_batch,
    enter: str,
    entry: dict,
    exit_layer: Optional[int] = None,
    engram: Optional["_EngramExit"] = None,
):
    model = _MODEL[0]()
    _STAND_INS.clear()
    _ENGRAM_DONE.clear()
    shared, pool = _step_inputs(
        model, segment, forward_batch, use_padded_rope=(plan.kernel != "stub")
    )
    rows = residual.shape[0]
    carried = dict(entry, residual=residual.flatten(1))
    captured = model.dspark_layers_to_capture
    captures = {}
    units = prog.calls(segment, plan.mode)
    for index, layer_ids in enumerate(units):
        call_captures = prog.call_captures(layer_ids, segment[0], captured)
        last = index == len(units) - 1
        (y, flat, post, comb, pre), capture, exits = _call(
            plan,
            model,
            layer_ids,
            enter if index == 0 else "pending_y",
            shared,
            pool,
            carried,
            call_captures,
            exit_layer if last else None,
            engram if last else None,
        )
        carried = dict(y=y, residual=flat, post=post, comb=comb, pre=pre)
        for k, local in enumerate(call_captures):
            captures[layer_ids[local]] = capture[:, k * prog.HIDDEN : (k + 1) * prog.HIDDEN]
    pending = _Pending(
        next_layer=segment[0] + 1,
        last_layer=segment[-1],
        y=carried["y"],
        residual=carried["residual"].view(rows, prog.MULT, prog.HIDDEN),
        post=carried["post"],
        comb=carried["comb"],
        pre=carried["pre"],
        captures=captures,
        exit=exits,
    )
    if len(segment) == 1:
        return _close(model.layers[segment[0]], pending)
    return _stand_in(pending)


def _call(
    plan: Plan,
    model,
    layer_ids: tuple,
    enter: str,
    shared: dict,
    pool,
    state: dict,
    captures: tuple = (),
    exit_layer: Optional[int] = None,
    engram: Optional["_EngramExit"] = None,
    l01=None,
):
    """One op call over ``layer_ids``; writes the new SWA pages back (a deferred
    writer: hands its rows to the flush). Returns the shifted state
    (``prog.OUTPUTS``), the capture [T, len(captures) * H] (None without
    captures) and, with ``exit_layer``, (exit_layer, its q_lora, its kv, whether
    the call applied its Engram). ``l01``: the L0 + L1 call's
    l2_mk_l01.Operands."""
    exit_engram = None if engram is None else engram.static
    static = _static(
        plan,
        model,
        layer_ids,
        enter,
        captures,
        exit_layer,
        exit_engram=exit_engram,
        l01=None if l01 is None else l01.static,
    )
    by_name = dict(shared, **state)
    step = [by_name[name] for name in prog.step_names(enter)]
    weights = [t for i in layer_ids for t in big_weights(model.layers[i])]
    if exit_layer is not None:
        weights += exit_weights(model.layers[exit_layer])
    if engram is not None:  # prog.EXIT_ENGRAM or fused prog.L01_ENGRAM, after the exit weights
        if prog.exit_engram_mode(exit_engram) > 0:
            weights += list(engram.engram)
        else:
            weights += [engram.kv, engram.weight]
    if l01 is not None:  # prog.L01_ENGRAM, after the layers' weights
        weights += list(l01.engram)
    weights += call_buffers(model, layer_ids)
    # Keyed on the built program, not the plan: the L0 + L1 call's L01_KNOBS carry
    # no mk_replicas, and build_replicas leaves its layer 0 without replica tables.
    if getattr(static, "stack_96r", False):
        from sglang_tpu.models.deepseek_v41 import l2_mk_replicas

        weights += [l2_mk_replicas.flex_operand(model.layers[layer_ids[0]])]
    elif static.replicas:
        weights += replica_buffers(model, layer_ids)
    pages = [pool.get_swa_pages(i) for i in layer_ids]
    outs = _op()(
        step,
        weights,
        pages,
        list(layer_ids),
        enter,
        list(captures),
        _NO_EXIT if exit_layer is None else exit_layer,
    )
    n_out = len(static.outputs)
    named = dict(zip(static.outputs, outs[:n_out], strict=True))
    if static.deferred:
        _defer(layer_ids, named[prog.KV_ROWS], shared["swa_records"], pool)
    else:
        for page, new in zip(pages, outs[n_out:], strict=True):
            page.copy_(new)
    exits = None
    if exit_layer is not None:
        exits = (exit_layer, named["exit_q_lora"], named["exit_kv"], engram is not None)
    return tuple(named[n] for n in prog.OUTPUTS), named.get(prog.CAPTURE), exits


def _capture_streams(capture: torch.Tensor) -> torch.Tensor:
    """[T, 4, H] streams whose ``mhc_stream_mean`` (``x.mean(dim=1)``) is
    ``capture`` [T, H] bit for bit in any summation order and precision: 4 x
    capture in stream 0 (a power of two, exact) and zeros in the other three.
    The kernel's capture holds no -0.0 (its f32 sum starts from +0.0)."""
    rows, hidden = capture.shape
    zeros = capture.new_zeros((rows, prog.MULT - 1, hidden))
    return torch.cat([(capture * prog.MULT).unsqueeze(1), zeros], dim=1)


def _stand_in(pending: _Pending):
    """A state for the segment's later layers to pass on. It has no residual (a
    reader fails loudly), except before a DSpark capture layer: then its streams
    serve only the model loop's capture read (``_capture_streams``); Engram
    layers, the other reader, refuse the segment."""
    from sglang.srt.models.deepseek_v4_mhc import HcState

    capture = pending.captures.get(pending.next_layer)
    stand_in = HcState(None if capture is None else _capture_streams(capture))
    _STAND_INS[id(stand_in)] = (stand_in, pending)
    return stand_in


def _take_stand_in(state) -> Optional[_Pending]:
    entry = _STAND_INS.get(id(state))
    if entry is None or entry[0] is not state:
        return None
    del _STAND_INS[id(state)]
    return entry[1]


def _continue(layer, pending: _Pending):
    if layer.layer_id != pending.next_layer:
        raise RuntimeError(
            f"L2 verify megakernel: layer {layer.layer_id} got the stand-in state "
            f"meant for layer {pending.next_layer}"
        )
    if layer.layer_id == pending.last_layer:
        return _close(layer, pending)
    return _stand_in(pending._replace(next_layer=pending.next_layer + 1))


def _close(layer, pending: _Pending):
    """The segment's last MoE post, as the unfused layer ends: the serving
    boundary into the next layer (or the plain post before an Engram layer and
    at the model's end). With an exit the call ran that boundary itself."""
    from sglang.srt.models import deepseek_v4_mhc as mhc

    if pending.exit is not None:
        return _close_exit(pending)
    layer._init_boundaries()
    return mhc.run_moe_post(
        layer.ffn_hc,
        pending.y,
        pending.residual,
        stats_stream=None,
        next=layer.next_boundary,
        world_size=layer.mlp.tp_size,
        precomputed=(pending.pre, pending.post, pending.comb),
    )


def _close_exit(pending: _Pending):
    """What qa_chain_op.try_boundary_qa returns into the exit layer, from the
    call that ran its seam: the residual after it, the normed attention input
    with (q_lora, kv RoPE'd) stashed under it for the layer's prepare_mqa_qkv,
    and its gate triplet. ``pre`` is the exit layer's own (its input's collapse)."""
    from sglang.srt.models import deepseek_v4_mhc as mhc
    from sglang_tpu.models.deepseek_v41 import qa_chain_op

    exit_layer, q_lora, kv, engram_applied = pending.exit
    qa_chain_op.stash(pending.y, q_lora, kv, roped=True)
    state = mhc.HcState(
        pending.residual,
        pending.pre,
        mhc.HcNormed(pending.y),
        (pending.pre, pending.post, pending.comb),
    )
    if engram_applied:
        # The model loop runs the exit layer's Engram on state.residual first:
        # skip_applied_engram passes it through, _take_engram_exit restores this.
        _ENGRAM_DONE[:] = [_EngramDone(exit_layer, state)]
    return state


# --------------------------------------------------------------------------- #
# The exit layer's Engram (SGLANG_TPU_DSV41_L2_VERIFY_MK_ENGRAM_EXIT).
# --------------------------------------------------------------------------- #
class _EngramExit(NamedTuple):
    """One forward's Engram operands of a call's exit layer (prog.EXIT_ENGRAM)."""

    static: tuple  # SegmentStatic.exit_engram: (eps, clamp_value, kv_world)
    kv: torch.Tensor  # [T, 5 * 5120] bf16, or the rank's TP8 split slice
    weight: torch.Tensor  # [4, 5120] f32 q_weight * k_weight


class _EngramDone(NamedTuple):
    layer: int  # the exit layer, whose Engram the call applied
    state: object  # the HcState _close_exit handed the model loop
    skipped: bool = False  # the model loop's Engram.forward passed it through


def _engram_max_rows() -> int:
    from sglang_tpu.models.deepseek_v41.kernels.l2_mk_segment import ENGRAM_MAX_ROWS

    return ENGRAM_MAX_ROWS


def _engram_exit_reason(plan: Plan, layer) -> Optional[str]:
    """Why the call before ``layer`` (an index layer with Engram) cannot apply
    its Engram, or None."""
    engram = layer.engram
    if plan.kernel != _KERNEL:
        return f"engram_kernel={plan.kernel}"  # the stub has no exit_engram
    if engram.image_token_id is not None and _serves_images():
        return "engram_image_tokens"  # the kernel has no image-token mask
    if tuple(engram.q_weight.shape) != (prog.MULT, prog.HIDDEN):
        return f"engram_shape={tuple(engram.q_weight.shape)}"
    return None


def _engram_exit_fused_reason(plan: Plan, layer) -> Optional[str]:
    """Why an Engram exit layer cannot use in-kernel fused decode + wkv + AG."""
    from sglang_tpu.models.deepseek_v41 import l2_mk_l01

    if plan.kernel != _KERNEL:
        return f"engram_kernel={plan.kernel}"
    return l2_mk_l01.engram_reason(layer.engram, _serves_images(), require_hbm=False)


def _build_engram_exits(model, plan: Plan) -> None:
    """Install the laid-out wkv slice and column scales on each Engram exit layer."""
    import time

    from sglang_tpu.models.deepseek_v41 import l2_mk_l01

    seen = set()
    for _, exit_id in plan.exits:
        if exit_id in seen:
            continue
        layer = model.layers[exit_id]
        if layer.engram is None:
            continue
        seen.add(exit_id)
        start = time.perf_counter()
        device = layer.input_layernorm.weight.device
        nbytes = l2_mk_l01.install(
            layer, layer.engram, lambda host, d=device: _upload(host, d)
        )
        _EXIT_ENGRAM_BUILT.append(exit_id)
        mxfp4 = bool(getattr(layer.engram.embed, "mxfp4", False))
        logger.info(
            "[dsv41] site=%s_engram_exit_fused used=True exit=%d fmt=%s wkv_mib=%.2f build_s=%.1f",
            SITE,
            exit_id,
            "mxfp4" if mxfp4 else "fp8",
            nbytes / 2**20,
            time.perf_counter() - start,
        )


def _engram_exit_fused_operands(
    segment: tuple, exit_layer: int, forward_batch, rows: int
):
    """Fused in-kernel Engram exit operands (l2_mk_l01.Operands) for ``exit_layer``."""
    from sglang_tpu.models.deepseek_v41 import l2_mk_l01

    model = _MODEL[0]()
    layer = model.layers[exit_layer]
    engram = layer.engram
    if engram.image_token_id is not None:
        _log_engram_exit(segment, exit_layer, rows, "engram_image_tokens")
        return None
    operands, why = l2_mk_l01.forward_operands(
        layer,
        engram,
        forward_batch,
        rows,
        _engram_gate_weight(engram),
        require_hbm=False,
        as_exit=True,
    )
    if why is not None:
        _log_engram_exit(segment, exit_layer, rows, why)
        return None
    _log_engram_exit(segment, exit_layer, rows, None, operands.static[2])
    return operands


def _serves_images() -> bool:
    """Whether this boot serves multimodal prompts. The plan is built at load, while
    a V4.1 vision checkpoint's Engram layers still hold image_token_id; on a
    text-only boot DSV41TPUAttnBackend._drop_text_only_image_mask clears it at
    the backend's init, before any forward, so every Engram gate runs unmasked."""
    from sglang.srt.runtime_context import process_model_config

    return bool(process_model_config().is_multimodal)


def _engram_exit_operands(
    segment: tuple, exit_layer: int, forward_batch, rows: int
) -> Optional[_EngramExit]:
    """The exit layer's Engram operands for this forward, or None (logged): its
    lookup of the forward's hash ids (staged / HBM rows, the TP8 dedup lookup)
    and wkv (the TP8 split's slice when on), as Engram.forward runs them, moved
    before the call; the gate weight as tpu_dsv41_engram_gate takes it."""
    model = _MODEL[0]()
    engram = model.layers[exit_layer].engram
    stashed = _HASH_IDS[0] if _HASH_IDS else None
    why = None
    if engram.image_token_id is not None:
        # The plan took the exit for a text-only boot (_serves_images), but the
        # model's gate still masks image tokens and the kernel's has no mask.
        why = "engram_image_tokens"
    elif stashed is None or stashed[0] is not forward_batch:
        why = "engram_no_hash_ids"
    elif stashed[1].shape[0] != rows:
        why = f"engram_hash_rows={stashed[1].shape[0]}"
    if why is not None:
        _log_engram_exit(segment, exit_layer, rows, why)
        return None
    hash_ids = stashed[1][:, engram.layer_hash_index]
    emb = engram.embed_rows(hash_ids, forward_batch, False)
    kv, _ = engram.wkv(emb.flatten(-2))
    full = (prog.MULT + 1) * prog.HIDDEN
    kv_world = full // kv.shape[-1]
    if kv.dim() != 2 or kv_world not in (1, prog.WORLD) or kv_world * kv.shape[-1] != full:
        raise RuntimeError(
            f"L2 verify megakernel: layer {exit_layer}'s Engram kv {tuple(kv.shape)} is "
            f"neither whole rows nor a TP{prog.WORLD} split slice"
        )
    _log_engram_exit(segment, exit_layer, rows, None, kv_world)
    return _EngramExit(
        (float(engram.eps), float(engram.clamp_value), kv_world),
        kv.to(torch.bfloat16),
        _engram_gate_weight(engram),
    )


def _engram_gate_weight(engram) -> torch.Tensor:
    """q_weight * k_weight in f32: the module's load-time product buffer under
    SGLANG_TPU_DSV41_ENGRAM_GLUE_FUSE, as tpu_dsv41_engram_gate takes it."""
    from sglang_tpu.models.deepseek_v41 import engram_glue

    weight = None
    if engram_glue.enabled():
        weight = engram_glue.gate_weight_for(engram.q_weight, engram.k_weight)
    if weight is None:
        weight = engram.q_weight.float() * engram.k_weight.float()
    return weight.float().contiguous()


def _call_knobs(plan: Plan, layer_ids: tuple) -> tuple:
    """The kernel knobs of a call of ``layer_ids``; SGLANG_TPU_DSV41_L2_MK_TROW_OPERANDS
    adds mk_trow_in=1 to its set, SGLANG_TPU_DSV41_L2_MK_REPLICAS mk_replicas."""
    if plan.kernel != _KERNEL:
        return ()
    knobs = prog.call_knobs(plan.knobs, plan.knobs_by_layers, len(layer_ids))
    if plan.trow:
        knobs = tuple(sorted({**dict(knobs), "mk_trow_in": 1}.items()))
    if plan.replicas:
        knobs = tuple(sorted({**dict(knobs), "mk_replicas": plan.replicas}.items()))
    return knobs


def _log_trow(segment: tuple, rows: int, why: Optional[str]) -> None:
    key = ("trow", segment, rows, why)
    if key in _LOGGED:
        return
    _LOGGED.add(key)
    logger.info(
        "[dsv41] site=l2_mk_trow_operands segment=%s rows=%d used=%s%s",
        prog.segment_name(segment),
        rows,
        why is None,
        f" why={why}" if why is not None else "",
    )


def _log_replicas(segment: tuple, rows: int, slots: int) -> None:
    key = ("replicas", segment, rows)
    if key in _LOGGED:
        return
    _LOGGED.add(key)
    logger.info(
        "[dsv41] site=l2_mk_replicas segment=%s rows=%d used=True slots=%d",
        prog.segment_name(segment),
        rows,
        slots,
    )


def _log_engram_exit(segment, exit_layer, rows, why, kv_world=0) -> None:
    key = ("engram_exit", segment, exit_layer, rows, why)
    if key in _LOGGED:
        return
    _LOGGED.add(key)
    logger.info(
        "[dsv41] site=%s_engram_exit segment=%s exit=%d rows=%d used=%s%s",
        SITE,
        prog.segment_name(segment),
        exit_layer,
        rows,
        why is None,
        f" why={why}"
        if why is not None
        else (
            f" mode=fused_{kv_world}"
            if isinstance(kv_world, str)
            else f" kv={'whole' if kv_world == 1 else f'split{kv_world}'}"
        ),
    )


def stash_hash_ids(result, hasher, input_ids, forward_batch, *_args, **_kwargs):
    """AFTER EngramHasher.forward: a target verify's hash ids (a local of the
    model forward), for the call that applies an exit layer's Engram early. A
    forward starts here: what an aborted one left behind goes."""
    _HASH_IDS.clear()
    _ENGRAM_DONE.clear()
    if forward_batch is not None and forward_batch.forward_mode.is_target_verify():
        _HASH_IDS.append((forward_batch, result))
    return result


def skip_applied_engram(original, engram, x, *args, **kwargs):
    """AROUND Engram.forward: the exit layer's Engram that the call already
    applied (x is the residual _close_exit handed out) passes x through."""
    done = _ENGRAM_DONE[0] if _ENGRAM_DONE else None
    model = _MODEL[0]() if _MODEL else None
    if (
        done is None
        or x is not done.state.streams
        or model is None
        or model.layers[done.layer].engram is not engram
    ):
        return original(engram, x, *args, **kwargs)
    _ENGRAM_DONE[0] = done._replace(skipped=True)
    from sglang_tpu.models.deepseek_v41 import sc_wait_fills

    sc_wait_fills._ENGRAM_STASH.pop(id(engram), None)
    return x


def _take_engram_exit(layer, state):
    """At the exit layer whose Engram the call applied: the state _close_exit
    built (the model loop's Engram block rebuilt it without its normed input and
    gate triplet). A state that did not come through the skip fails loudly: its
    Engram would apply twice."""
    done = _ENGRAM_DONE[0]
    model = _MODEL[0]() if _MODEL else None
    if model is None or model.layers[done.layer] is not layer:
        return state
    _ENGRAM_DONE.clear()
    if not done.skipped or state.streams is not done.state.streams:
        raise RuntimeError(
            f"L2 verify megakernel: layer {done.layer}'s Engram ran in the call, but "
            "the model loop did not hand the call's residual through it unchanged"
        )
    return done.state


# --------------------------------------------------------------------------- #
# The deferred writer (SGLANG_TPU_DSV41_L2_VERIFY_MK_WRITER=pallas_rmw_once).
# --------------------------------------------------------------------------- #
def _defer(layer_ids: tuple, rows: torch.Tensor, records: torch.Tensor, pool) -> None:
    if not _DEFERRED:
        _DEFERRED.append(_Deferred(records, pool, []))
    _DEFERRED[0].calls.append((tuple(layer_ids), rows))
    _count_writer(_DEFERRED_NOTE, int(records.shape[0]), 1)


def flush_after_layers(original, model, *args, **kwargs):
    """AROUND DeepseekV4Model._forward_layers_hc_pre_from_prev (the deferred
    writer): after the layer loop, still in the verify program, one flush op
    writes every engaged call's rows (those no consumer's top-k flushed)."""
    from sglang_tpu.models.deepseek_v41.layer_split import SplitHeadDone

    _DEFERRED.clear()  # what a forward that raised left behind
    try:
        out = original(model, *args, **kwargs)
    except SplitHeadDone:
        # ENGRAM_SPLIT_CUT's head program ends its loop by raising: its calls'
        # rows are written in the head, the tail program never sees them.
        if _DEFERRED:
            _flush(_DEFERRED.pop())
        raise
    if _DEFERRED:
        _flush(_DEFERRED.pop())
    return out


def _topk_fill(plan: Plan, segment: tuple) -> Optional[topk_fill.Fill]:
    """SGLANG_TPU_DSV41_L2_VERIFY_MK_TOPK_FILL: the pending calls' flush, for a
    consumer's SparseCore top-k in the leading index layer's selection; None
    unless the flag lists the layer, the writer is deferred and calls pend."""
    layers = topk_fill.parse_layers(
        tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_TOPK_FILL.get()
    )
    if layers is None or (layers != "all" and segment[0] not in layers):
        return None
    if plan.writer not in prog.DEFERRED_WRITERS or not _DEFERRED:
        return None
    # The direct tracer only: the fenced op's log lines would break a Dynamo
    # fullgraph capture.
    if torch.compiler.is_dynamo_compiling():
        return None
    return topk_fill.Fill(lambda fence: _flush(_DEFERRED.pop(), fence))


def _log_fill(segment: tuple, rows: int, why: Optional[str]) -> None:
    key = (topk_fill.SITE, segment, rows, why)
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(
            "[dsv41] site=%s segment=%s rows=%d used=%s%s",
            topk_fill.SITE,
            prog.segment_name(segment),
            rows,
            why is None,
            "" if why is None else f" why={why}",
        )


def _flush(deferred: _Deferred, fence=None) -> None:
    """Writes ``deferred``'s calls' rows; ``fence(pool) -> pool`` (a consumer's
    fenced selection, topk_fill) takes the first new pool on its way back."""
    layer_ids = tuple(i for ids, _ in deferred.calls for i in ids)
    blocks = tuple(len(ids) for ids, _ in deferred.calls)
    pages = [deferred.pool.get_swa_pages(i) for i in layer_ids]
    new = _flush_op()(deferred.records, [rows for _, rows in deferred.calls], pages)
    if fence is not None:
        new = [fence(new[0]), *new[1:]]
    for page, value in zip(pages, new, strict=True):
        page.copy_(value)
    rows = int(deferred.records.shape[0])
    _count_writer(_FLUSHED_NOTE, rows, len(blocks))
    key = ("flush", rows, layer_ids, blocks)
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(
            "[dsv41] site=%s_writer used=True writer=%s rows=%d calls=%d layers=%d "
            "first=%d last=%d blocks=%s",
            SITE,
            _PLAN[0].writer,
            rows,
            len(blocks),
            len(layer_ids),
            layer_ids[0],
            layer_ids[-1],
            ",".join(map(str, blocks)),
        )


def _count_writer(kind: str, rows: int, calls: int) -> None:
    """Count ``calls`` deferred or flushed at ``rows`` for check_writer."""
    _apply_writer_count(kind, rows, calls)
    trace_notes.record(kind, [rows, calls])


def _apply_writer_count(kind: str, rows: int, calls: int) -> None:
    # _FLUSHED[rows] = [calls deferred, calls flushed]
    _FLUSHED.setdefault(rows, [0, 0])[1 if kind == _FLUSHED_NOTE else 0] += calls


trace_notes.register_replay(
    _DEFERRED_NOTE, lambda note: _apply_writer_count(_DEFERRED_NOTE, *note)
)
trace_notes.register_replay(
    _FLUSHED_NOTE, lambda note: _apply_writer_count(_FLUSHED_NOTE, *note)
)


def check_writer() -> None:
    """After warmup (every rank), with a deferred writer: every call that left
    its rows to the flush was flushed, in each verify rows bucket."""
    if not _PLAN or _PLAN[0].writer not in prog.DEFERRED_WRITERS:
        return
    counts = sorted(_FLUSHED.items())
    misses = [
        f"rows={rows} calls={deferred} flushed={flushed}"
        for rows, (deferred, flushed) in counts
        if flushed != deferred
    ]
    logger.info(
        "[dsv41] site=%s_writer writer=%s flushed rows=%s missing=%s",
        SITE,
        _PLAN[0].writer,
        ";".join(f"{rows}:{flushed}/{deferred}" for rows, (deferred, flushed) in counts)
        or "none",
        ",".join(misses) or "none",
    )
    if misses:
        raise RuntimeError(
            f"L2 verify megakernel: the {_PLAN[0].writer} writer left calls' SWA rows "
            "unwritten (no flush after the layer loop): " + "; ".join(misses)
        )


# --------------------------------------------------------------------------- #
# The op and its programs.
# --------------------------------------------------------------------------- #
_NO_EXIT = -1  # the op's exit_layer when the call has none


def _fake_outputs(
    step: list,
    pools: list,
    enter: str,
    captures: list,
    exit_layer: int = _NO_EXIT,
    deferred: bool = False,
) -> list:
    by_name = dict(zip(prog.step_names(enter), step, strict=True))
    residual, post, comb, pre = (
        by_name[n] for n in ("residual", "post", "comb", "pre")
    )
    rows = residual.shape[0]
    capture = [residual.new_empty((rows, len(captures) * prog.HIDDEN))] if captures else []
    exits = []
    if exit_layer != _NO_EXIT:
        exits = [
            residual.new_empty((rows, prog.Q_RANK)),
            residual.new_empty((rows, prog.HEAD_DIM)),
        ]
    if deferred:  # KV_ROWS [L, T, 512] instead of the pools
        written = [residual.new_empty((len(pools), rows, prog.HEAD_DIM))]
    else:
        written = [torch.empty_like(p) for p in pools]
    return [
        residual.new_empty((rows, prog.HIDDEN)),
        torch.empty_like(residual),
        torch.empty_like(post),
        torch.empty_like(comb),
        torch.empty_like(pre),
        *capture,
        *exits,
        *written,
    ]


def _register_op() -> None:
    """One generic op: the layer ids, the entry, the call-local capture layers
    and the exit layer select the static config, the operand shapes (rows
    bucket, requests, pages) the compiled variant."""
    if _OP:
        return
    with _OP_LOCK:
        if _OP:
            return

        @torch.library.custom_op(OP_NAME, mutates_args=())
        def op(
            step: list[torch.Tensor],
            weights: list[torch.Tensor],
            pools: list[torch.Tensor],
            layers: list[int],
            enter: str,
            captures: list[int],
            exit_layer: int,
        ) -> list[torch.Tensor]:
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export

            exit_id = None if exit_layer == _NO_EXIT else exit_layer
            key = (tuple(layers), enter, tuple(captures), exit_id)
            program = _program(_STATICS[key])
            with tpu_info_for_cpu_export():
                outs = program(*step, *weights, *pools)
            return list(outs)

        @op.register_fake
        def _(step, weights, pools, layers, enter, captures, exit_layer):
            exit_id = None if exit_layer == _NO_EXIT else exit_layer
            static = _STATICS.get((tuple(layers), enter, tuple(captures), exit_id))
            deferred = static is not None and static.deferred
            return _fake_outputs(step, pools, enter, captures, exit_layer, deferred)

        @torch.library.custom_op(FLUSH_OP_NAME, mutates_args=())
        def flush(
            records: torch.Tensor, rows: list[torch.Tensor], pools: list[torch.Tensor]
        ) -> list[torch.Tensor]:
            from sglang_tpu.pallas_export import tpu_info_for_cpu_export

            program = _flush_program(tuple(int(r.shape[0]) for r in rows))
            with tpu_info_for_cpu_export():
                outs = program(records, *rows, *pools)
            return list(outs)

        @flush.register_fake
        def _(records, rows, pools):
            return [torch.empty_like(p) for p in pools]

        _FLUSH_OP.append(flush)
        _OP.append(op)


def _op():
    _register_op()
    return _OP[0]


def _flush_op():
    _register_op()
    return _FLUSH_OP[0]


def _program(static: prog.SegmentStatic):
    """The exported program of ``static``: the jitted shard_map with the pools
    donated (functional: the caller copies the new pools back)."""
    program = _PROGRAMS.get(static)
    if program is not None:
        return program
    with _OP_LOCK:
        program = _PROGRAMS.get(static)
        if program is None:
            name = f"dsv41_l2_verify_mk_{static.tag}"
            program = _exported(name, lambda mesh: prog.build_program(static, mesh))
            _PROGRAMS[static] = program
            logger.info(
                "[dsv41] site=%s built program=%s layers=%d",
                SITE,
                name,
                len(static.layers),
            )
    return program


def _flush_program(blocks: tuple):
    """The deferred writer's exported flush of calls of ``blocks`` layers."""
    key = ("flush", blocks)
    program = _PROGRAMS.get(key)
    if program is not None:
        return program
    with _OP_LOCK:
        program = _PROGRAMS.get(key)
        if program is None:
            name = f"dsv41_l2_verify_mk_{prog.flush_tag(blocks)}"
            program = _exported(
                name, lambda mesh: prog.build_flush_program(blocks, mesh)
            )
            _PROGRAMS[key] = program
            logger.info(
                "[dsv41] site=%s built program=%s layers=%d", SITE, name, sum(blocks)
            )
    return program


def _exported(name: str, build):
    """``build(mesh)``'s jitted shard_map as the op's CPU-exported callable."""
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal.pallas import pallas as pallas_impl

    from sglang_tpu.pallas_jax_op import _CpuExportJaxCallable
    from sglang_tpu.twoshot_all_reduce import _get_mesh

    mesh = _get_mesh(prog.WORLD)
    jit_fn, n_args, donate, out_shardings = build(mesh)
    program = _CpuExportJaxCallable(
        name=f"jax_{name}",
        jit_fn=jit_fn,
        trace_key=pallas_impl._get_kernel_invocation_key(name, [], {"donate": donate}),
        mesh=mesh,
        input_partition_specs=(P("model"),) * n_args,
        static_argnums=(),
        donate_argnums=donate,
    )
    program.sglang_output_shardings = out_shardings
    return program


# --------------------------------------------------------------------------- #
# Hook registration.
# --------------------------------------------------------------------------- #
def hook_specs() -> list:
    """Only with SGLANG_TPU_DSV41_L2_VERIFY_MK != off; otherwise nothing is
    registered and the server boots unchanged."""
    from sglang.srt.plugins.hook_registry import HookType

    if mode() == "off":
        return []
    writer = prog.parse_writer(tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_WRITER.get())
    flush = []
    if writer in prog.DEFERRED_WRITERS:
        # The deferred writer's one flush, after every layer's call.
        flush = [
            (
                "sglang.srt.models.deepseek_v4.DeepseekV4Model"
                "._forward_layers_hc_pre_from_prev",
                flush_after_layers,
                HookType.AROUND,
            )
        ]
    engram = []
    skip = (
        "sglang.srt.layers.engram.Engram.forward",
        skip_applied_engram,
        HookType.AROUND,
    )
    if tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_ENGRAM_EXIT.get():
        # The call before an Engram exit layer looks up its rows early (the hash
        # ids), and the model loop's Engram on that layer is then a pass-through.
        engram = [
            (
                "sglang.srt.layers.engram.EngramHasher.forward",
                stash_hash_ids,
                HookType.AFTER,
            ),
            skip,
        ]
    elif (
        tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_L01.get()
        or tpu_envs.SGLANG_TPU_DSV41_L2_VERIFY_MK_ENGRAM_EXIT_FUSED.get()
    ):
        # The L0 + L1 or fused exit-Engram call applied Engram in-kernel: the model loop's is a pass-through.
        engram = [skip]
    wait_fills = []
    from sglang_tpu.envs import mega_v4_bitwise_flag

    if mega_v4_bitwise_flag(tpu_envs.SGLANG_TPU_DSV41_SC_WAIT_FILLS):
        from sglang_tpu.models.deepseek_v41 import sc_wait_fills

        wait_fills = [
            (
                "sglang.srt.layers.engram.Engram.forward",
                sc_wait_fills.engram_forward_hook,
                HookType.AROUND,
            ),
        ]
    return [
        (
            "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights",
            prepare,
            HookType.AFTER,
        ),
        (
            "sglang.srt.models.deepseek_v4_platform_stage.NonCudaDecoderMixin"
            ".forward_hc_pre_from_prev",
            forward_layer,
            HookType.AROUND,
        ),
        # The slab copies small weights: rewrite it where the packed mHC
        # buffers are refreshed (online loads, raw updates, weight-check reset).
        *((target, refresh_buffers, HookType.AFTER) for target in REFRESH_TARGETS),
        # Every verify bucket is traced by now: the expected-engagement check.
        (
            "sglang_tpu.graph_runner.tpu_graph_runner.TpuGraphRunner._finish_warmup",
            after_warmup,
            HookType.AFTER,
        ),
        *flush,
        *wait_fills,
        *engram,
    ]


REFRESH_TARGETS = (
    "sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM.post_load_weights",
    "sglang.srt.model_executor.model_runner_components.weight_updater"
    "._model_load_weights_direct",
    "sglang.srt.model_executor.weight_checker.WeightChecker._reset_tensors",
)
