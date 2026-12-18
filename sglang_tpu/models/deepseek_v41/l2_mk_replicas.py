# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_L2_MK_REPLICAS: expert replicas in the Layout-2 verify
megakernel (kernel knob mk_replicas; Perf Lab OPT-82 V-455, LF-0102).

The kernel's MoE waits for the EP rank with the most distinct experts. With the
flag, each EP rank h's R "flexible" experts of a layer (a hot set chosen from a
routing dump) also sit on EP rank h + 1, in its replica slots N_LOCAL + k, and
per layer the kernel plans which copy computes each hit flexible expert (the K3
two-sweep balance on the ranks' distinct counts), moving experts off a busier
rank. Not bitwise vs the flag off where an expert moves: its term lands in
another rank's f32 sum and bf16 partial.

Hot-set file (``SGLANG_TPU_DSV41_L2_MK_REPLICAS``: a path, or the file name of
one packaged in expert_layouts/)::

    {"per_rank": R, "ep": 4, "slots": 96,
     "layers": {"<layer id>": [[R logical expert ids of EP rank 0], ..., [EP rank 3]]}}

The ids map to each rank's local slots through the active expert layout
(expert_layout.active_layout; contiguous without one); an id that is not on
its rank there fails the boot. ``k`` order matters: the plan moves a rank's
first hit flexible experts first.

Load time (l2_verify_mk.build_buffers, after a call's tables are stacked): per
call, this rank's replica tables (REPLICA_TABLES: EP rank h - 1's flexible
experts of the call's layers, this rank's moe-TP half, in the expert tables'
forms, R expert rows per layer) and the flexible-slot table, as plain tensor
attributes of the call's first layer (ATTRS; the direct tracer lifts them as
inputs). The rows come from TP rank (r - 2) mod 8: one TP all-gather per layer
of every rank's own flexible rows, staged on the host.
"""

import hashlib
import json
import logging
from pathlib import Path
from typing import Callable, Optional

import msgspec
import torch

logger = logging.getLogger(__name__)

SITE = "l2_mk_replicas"
# The call's operands after its expert tables (l2_mk_program.REPLICA_OPERANDS order).
ATTRS = (
    "_tpu_dsv41_l2_mk_rw1",
    "_tpu_dsv41_l2_mk_rw2",
    "_tpu_dsv41_l2_mk_rs1",
    "_tpu_dsv41_l2_mk_rs2",
    "_tpu_dsv41_l2_mk_rflex",
)
# kernels/l2_mk_segment's CHIPS (EP ranks), N_LOCAL and REP_SLOTS (not imported:
# this module loads without JAX).
EP = 4
N_LOCAL = 96
PER_RANK = (4, 8)
# Gathered rows go through int32 words: every table's expert rows are whole words.
_WORD = 4


class HotSet(msgspec.Struct, frozen=True):
    per_rank: int
    # layer id -> per EP rank, its flexible experts' local slots in k order
    flex: dict
    path: str
    sha256: str

    @property
    def slots(self) -> int:
        """The kernel's mk_replicas: replica slots over the EP ranks."""
        return EP * self.per_rank


def file_path() -> Optional[str]:
    """The env's hot-set file: a path, or the name of a packaged file."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.expert_layout import PACKAGED_DIR

    value = (tpu_envs.SGLANG_TPU_DSV41_L2_MK_REPLICAS.get() or "").strip()
    if not value:
        return None
    if not Path(value).exists() and (PACKAGED_DIR / value).exists():
        return str(PACKAGED_DIR / value)
    return value


def load(path: str, layers, layout: Optional[dict]) -> HotSet:
    """``layers``' hot sets from ``path`` as local slots under ``layout``
    (expert_layout's {layer: [[logical ids of EP rank h], ...]}; None or an
    unlisted layer: contiguous). Raises on anything the kernel cannot take."""
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    per_rank = int(data["per_rank"])
    where = f"SGLANG_TPU_DSV41_L2_MK_REPLICAS={path}"
    if per_rank not in PER_RANK:
        raise ValueError(f"{where}: per_rank {per_rank}, expected one of {PER_RANK}")
    if int(data.get("ep", EP)) != EP or int(data.get("slots", N_LOCAL)) != N_LOCAL:
        raise ValueError(
            f"{where}: written for ep {data.get('ep')} x {data.get('slots')}"
        )
    flex = {}
    for layer in layers:
        ranks = data["layers"].get(str(layer))
        if ranks is None:
            raise ValueError(f"{where}: no hot set for layer {layer}")
        if len(ranks) != EP or any(
            len(set(map(int, ids))) != per_rank for ids in ranks
        ):
            raise ValueError(
                f"{where}: layer {layer} needs {EP} ranks of {per_rank} distinct experts"
            )
        shards = None if layout is None else layout.get(int(layer))
        slots = []
        for h, ids in enumerate(ranks):
            order = (
                shards[h]
                if shards is not None
                else range(h * N_LOCAL, (h + 1) * N_LOCAL)
            )
            local = {int(e): j for j, e in enumerate(order)}
            missing = [int(e) for e in ids if int(e) not in local]
            if missing:
                raise ValueError(
                    f"{where}: layer {layer} experts {missing} are not on EP rank {h} "
                    "of the active expert layout"
                )
            slots.append(tuple(local[int(e)] for e in ids))
        flex[int(layer)] = tuple(slots)
    return HotSet(per_rank, flex, str(path), hashlib.sha256(raw).hexdigest())


def flex_table(hot: HotSet, layer_ids) -> torch.Tensor:
    """[L * EP * R] int32: EP rank h's k-th flexible local slot of call layer l
    at (l * EP + h) * R + k (kernels/l2_mk_segment.REP_FLEX)."""
    return torch.tensor(
        [s for layer in layer_ids for slots in hot.flex[layer] for s in slots],
        dtype=torch.int32,
    )


def source_rank(me: int) -> int:
    """The TP rank whose own flexible rows this rank holds: EP rank h - 1 (ranks
    2h and 2h + 1 are EP rank h's two moe-TP halves), the same half."""
    return (me - 2) % (2 * EP)


def _rows_on_host(table: torch.Tensor, rows: list) -> torch.Tensor:
    """``table``'s ``rows`` (dim 0) picked where it lives, then on the host as
    uint8 (FP4 through its uint8 view, as local_expert_moe.stack_layers stages
    it; other dtypes keep their bytes). Only the picked rows leave the device."""
    if table.dtype == torch.float4_e2m1fn_x2:
        table = table.view(torch.uint8)
    index = torch.tensor(rows, dtype=torch.int64, device=table.device)
    host = table.detach().index_select(0, index).to("cpu").contiguous()
    return host if host.dtype == torch.uint8 else host.view(torch.uint8)


def own_rows(tables: list, layer_slots: list) -> list:
    """Per call layer l, per table, the host bytes of this rank's flexible
    experts ``layer_slots[l]`` (its EP rank's local slots, in k order). The
    tables hold the call's layers' experts, layer l's at expert rows
    [l * n, (l + 1) * n) (local_expert_moe.stack_layers). Each [R * rows per
    expert, ...] uint8."""
    n_layers = len(layer_slots)
    n_local = tables[0].shape[0] // n_layers
    if n_local * n_layers != tables[0].shape[0]:
        raise ValueError(
            f"expert table {tuple(tables[0].shape)}: not {n_layers} layers"
        )
    if any(not 0 <= s < n_local for slots in layer_slots for s in slots):
        raise ValueError(
            f"flexible slots {layer_slots} outside the {n_local} local experts"
        )
    out = [[] for _ in layer_slots]
    for table in tables:
        # Rows per expert: 1 for w1 / w2, several for the flat scales.
        per = table.shape[0] // (n_layers * n_local)
        experts = [
            layer * n_local + s
            for layer, slots in enumerate(layer_slots)
            for s in slots
        ]
        host = _rows_on_host(table, [e * per + i for e in experts for i in range(per)])
        for layer, part in enumerate(host.chunk(n_layers)):
            out[layer].append(part.clone())
    return out


def words(parts: list) -> torch.Tensor:
    """One layer's rows of every table as one flat int32 host tensor."""
    flat = [p.reshape(-1) for p in parts]
    if any(f.numel() % _WORD for f in flat):
        raise ValueError("expert rows are not whole int32 words")
    return torch.cat(flat).view(torch.int32)


def _unwords(packed: torch.Tensor, like: list) -> list:
    """words' inverse on another rank's words: uint8 tensors shaped as ``like``."""
    flat = packed.view(torch.uint8)
    if flat.numel() != sum(part.numel() for part in like):
        raise RuntimeError(
            f"gathered {flat.numel()} bytes for {[tuple(p.shape) for p in like]}"
        )
    out, at = [], 0
    for part in like:
        out.append(flat[at : at + part.numel()].reshape(part.shape))
        at += part.numel()
    return out


def replica_rows(
    tables: list,
    layer_ids,
    hot: HotSet,
    me: int,
    gather: Callable[[torch.Tensor, int], torch.Tensor],
) -> list:
    """The call's replica tables on the host (uint8, REPLICA_TABLES order): this
    rank (TP rank ``me``) gets EP rank h - 1's flexible experts of every call
    layer, R expert rows per layer in k order. ``gather(words, src)``, called
    once per call layer in order: rank ``src``'s words of the collective every
    rank enters with its own."""
    mine = own_rows(tables, [hot.flex[layer][me // 2] for layer in layer_ids])
    out = [[] for _ in tables]
    for parts in mine:
        theirs = _unwords(gather(words(parts), source_rank(me)), parts)
        for acc, part in zip(out, theirs):
            acc.append(part)
    return [torch.cat(parts) for parts in out]


def as_tables(rows: list, like: list) -> list:
    """Host uint8 rows back in the expert tables' dtypes (FP4 through its uint8
    view, others reinterpreted over the last dimension)."""
    out = []
    for raw, table in zip(rows, like):
        if table.dtype == torch.float4_e2m1fn_x2:
            out.append(raw.view(torch.float4_e2m1fn_x2))
        elif table.dtype == torch.uint8:
            out.append(raw)
        else:
            out.append(raw.view(table.dtype))
    return out


def tp_gather(me: int, world: int, device: torch.device) -> Callable:
    """replica_rows' gather in serving: one TP all-gather of every rank's words;
    a gather that does not hold this rank's own words at its index fails the
    boot (the ranks would compute other experts than they route)."""
    from sglang.srt.distributed import tensor_model_parallel_all_gather

    def gather(words: torch.Tensor, src: int) -> torch.Tensor:
        every = tensor_model_parallel_all_gather(words.to(device), 0).view(world, -1)
        own = every[me].to("cpu")
        if not torch.equal(own, words):
            raise RuntimeError(
                f"SGLANG_TPU_DSV41_L2_MK_REPLICAS: the all-gathered rows do not hold "
                f"rank {me}'s own rows at its index"
            )
        return every[src].to("cpu")

    return gather


def install(
    first_layer, experts, layer_ids, hot: HotSet, me: int, gather, upload
) -> int:
    """Build the call's replica operands and set them on its first layer (ATTRS);
    ``upload(host) -> device tensor``. Returns their bytes on the device."""
    tables = [getattr(experts, name) for name in _tables()]
    rows = replica_rows(tables, layer_ids, hot, me, gather)
    operands = [*as_tables(rows, tables), flex_table(hot, layer_ids)]
    held = 0
    for name, host in zip(ATTRS, operands):
        device_tensor = upload(host)
        setattr(first_layer, name, device_tensor)
        held += host.numel() * host.element_size()
    return held


def install_stacked(
    layers, layer_ids, hot: HotSet, me: int, gather, upload
) -> int:
    """Build the call's replicas interleaved into its layers' expert tables
    ([L * (96 + R), ...], mk_att_stack_96r) and set only rflex on the first
    layer. Updates STACK_BASE to i * (96 + R) on every layer so prefill /
    unfused local_expert_moe.apply keeps reading primary slots 0..95 in place.
    Frees the old primary stack buffers before uploading each merged table.
    Returns the added replica + rflex bytes on the device."""
    from sglang_tpu.models.deepseek_v41 import local_expert_moe as lem

    first = layers[0]
    experts_list = [layer.mlp.experts for layer in layers]
    tables = [getattr(experts_list[0], name) for name in lem.TABLES]
    n_layers = len(layer_ids)
    n_local = tables[0].shape[0] // n_layers
    rep_r = hot.slots // EP
    stride = n_local + rep_r
    key = getattr(experts_list[0], lem._KEY_ATTR, None)
    if key is not None and getattr(experts_list[0], lem.STACK_BASE, None) is None:
        # Build the stacked op before replacing tables (handles 1-layer calls too).
        lem._get_op(*key, stacked=True)
        if lem._prequant_enabled():
            lem._get_op(*key, stacked=True, prequant=True)
    rep_rows = replica_rows(tables, layer_ids, hot, me, gather)
    held = 0
    for name, table, rep_u8 in zip(lem.TABLES, tables, rep_rows):
        raw = table.dtype == torch.float4_e2m1fn_x2
        per = table.shape[0] // (n_layers * n_local)
        pri_u8 = (table.view(torch.uint8) if raw else table).detach().to("cpu").clone()
        tail = pri_u8.shape[1:]
        lem._free(table)
        pri_l = pri_u8.reshape(n_layers, n_local * per, *tail)
        rep_t = rep_u8 if raw else rep_u8.view(table.dtype)
        rep_l = rep_t.reshape(n_layers, rep_r * per, *tail)
        merged = torch.cat([pri_l, rep_l], dim=1).reshape(
            n_layers * stride * per, *tail
        ).contiguous()
        del pri_u8, pri_l, rep_t, rep_l
        dev_merged = upload(
            merged.view(torch.float4_e2m1fn_x2) if raw else merged
        )
        del merged
        for module in experts_list:
            setattr(module, name, dev_merged)
        held += rep_u8.numel()
    for i, module in enumerate(experts_list):
        base = upload(torch.tensor([i * stride], dtype=torch.int32))
        setattr(module, lem.STACK_BASE, base)
    rflex = flex_table(hot, layer_ids)
    setattr(first, ATTRS[-1], upload(rflex))
    held += rflex.numel() * rflex.element_size()
    return held


def operands(first_layer) -> list:
    """The call's replica operands as install left them, ATTRS order (None where missing)."""
    return [getattr(first_layer, name, None) for name in ATTRS]


def flex_operand(first_layer):
    """Only the call's rflex SMEM operand (used when mk_att_stack_96r merges tables)."""
    return getattr(first_layer, ATTRS[-1], None)


def _tables() -> tuple:
    from sglang_tpu.models.deepseek_v41 import local_expert_moe

    return local_expert_moe.TABLES


def log_boot(hot: HotSet, calls: int, held: int, seconds: float) -> None:
    logger.info(
        "[dsv41] site=%s used=True slots=%d per_rank=%d plan=%s file=%s sha=%s "
        "layers=%d calls=%d gib=%.2f build_s=%.1f",
        SITE,
        hot.slots,
        hot.per_rank,
        "vec",
        Path(hot.path).name,
        hot.sha256[:12],
        len(hot.flex),
        calls,
        held / 2**30,
        seconds,
    )
