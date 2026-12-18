# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 Layout 2: sequence-parallel prefill (SGLANG_TPU_DSV41_L2_SP_PREFILL,
default off).

Under the TP8 layout every rank holds every row of a prefill chunk: attention is
head-split (8 of 64 heads per rank, then an all-reduce after wo_b) and the MoE is
EP4 x TP2 on replicated rows (an all-reduce after the experts), so all eight ranks
repeat the per-row work (mHC, wqkv_a, the indexer, the router, the KV gathers).
With the flag on, a pure extend of ``ROWS`` rows (the 2048-row bucket) runs the
encoder layers ``[0, late_layer_start)`` with each rank owning ``ROWS / 8``
contiguous rows between layers:

- state: on entry to an encoder layer the mHC state (residual, gates, normed
  input) is narrowed to this rank's rows (``HcState.take_rows``); after the layer
  it stays narrowed unless the model loop reads the next layer's input at full
  rows, where it is all-gathered back (``full_rows_before``): an Engram layer
  (the loop adds Engram to the full residual), a DSpark capture layer (the loop
  captures full rows), and ``late_layer_start`` itself (the source-KV write, the
  decoder tail and the bucket-0 fast path all start from full rows there). Every
  layer from ``late_layer_start`` on, the head and the draft see exactly the rows
  they see today.
- attention (``sp_attention``): this rank's rows with all 64 heads. wqkv_a and
  the norms on the local rows; wq_b, wo_a and wo_b from every rank's TP8 shard,
  gathered once at load (``prepare``: +117 MB per layer per rank), so no
  attention all-reduce runs. The new kv rows are all-gathered and every rank
  publishes all of them into its replicated SWA pool, the compressor of a
  kv_source layer runs on the all-gathered attention input, so every rank writes
  the same SWA, main-KV and index-K records as today. The indexer and CSA2 run on
  the local rows over a row-narrowed view of the forward's metadata
  (``_Forward.local_metadata``: per-row fields narrowed, request boundaries
  shifted by the rank's row offset and clamped to its rows).
- MoE (``sp_moe``): the local rows all-gathered (bf16), today's MoE on every row
  with its all-reduce left out (``return_moe_output``), then a ppermute-ring
  reduce-scatter (``sp_collectives``) back to this rank's rows.

The scheduler's chunk stays 2048 global rows (a chunk under 384 rows per
attention-DP rank never admits an encoder-replay hit, Perf Lab LF-0114); only
the per-rank compute is split. Other buckets, verify, draft and mixed forwards
keep the TP8 path. Not bitwise to it (F-0136): the reductions sum in another
order, q is projected by the XLA FP8 linear instead of the fused qb_rope kernel.

Engagement: ``prepare`` (AFTER DefaultModelLoader.postprocess_weights) fails the
boot when the layout or a layer's weights do not fit and logs
``site=l2_sp_prefill used=True ...``; each traced extend logs
``site=l2_sp_prefill rows=... used=...`` once per row count. With the flag off
nothing here is imported or registered.
"""

import logging
import weakref
from typing import Callable, NamedTuple, Optional

import torch

from sglang_tpu.envs import envs as tpu_envs

logger = logging.getLogger(__name__)

SITE = "l2_sp_prefill"
WORLD = 8
# The served SP bucket: 256 rows per rank. Smaller buckets keep the TP8 path (at
# 1024 rows the boundary qa epilogue would engage on 128-row states).
ROWS = 2048
_OP_ALL_GATHER = "sglang_tpu_pallas::dsv41_sp_all_gather_tp8"
_OP_QUANT_ALL_GATHER_FP8 = "sglang_tpu_pallas::dsv41_sp_quant_all_gather_fp8_tp8"
_OP_REDUCE_SCATTER = "sglang_tpu_pallas::dsv41_sp_ring_reduce_scatter_tp8"
_OP_REDUCE_SCATTER_2LEVEL = "sglang_tpu_pallas::dsv41_sp_two_level_reduce_scatter_tp8"

# Load-time copies on each encoder layer's MQALayer (nn.Parameter, as the TP8 FP8
# wo_a): wq_b of every head [q_lora_rank, heads * head_dim] FP8 with its
# per-channel scale; every rank's wo_a [W, heads / W * head_dim, o_lora_rank] and
# wo_b [W, o_lora_rank, hidden] FP8 shards with their scales [W, N].
WQ_B, WQ_B_SCALE = "dsv41_sp_wq_b", "dsv41_sp_wq_b_scale"
WO_A, WO_A_SCALE = "dsv41_sp_wo_a", "dsv41_sp_wo_a_scale"
WO_B, WO_B_SCALE = "dsv41_sp_wo_b", "dsv41_sp_wo_b_scale"
SP_PARAMS = (WQ_B, WQ_B_SCALE, WO_A, WO_A_SCALE, WO_B, WO_B_SCALE)


class Collectives(NamedTuple):
    # [R, ...] -> [W * R, ...], every rank's rows in rank order
    all_gather: Callable[[torch.Tensor], torch.Tensor]
    # ([W * R, ...] partial, [1] int32 rank) -> [R, ...] this rank's sum
    reduce_scatter: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    # Optional [R, H] bf16 -> ([W * R, H] f8e4m3fn, [W * R, 1] f32)
    quant_all_gather_fp8: Optional[
        Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
    ] = None


class Plan(NamedTuple):
    model: "weakref.ref"  # the target DeepseekV4Model
    stop: int  # late_layer_start: the SP layers are [0, stop)
    extra_bytes: int  # the load-time copies, per rank


_PLAN: list = []  # [Plan] once the boot gate passed
_COLLECTIVES: list = []  # [Collectives]
_ACTIVE: list = []  # the _Forward of the traced extend
_LOGGED: set = set()


def enabled() -> bool:
    return bool(tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL.get())


def local_router_enabled() -> bool:
    return enabled() and bool(tpu_envs.SGLANG_TPU_DSV41_L2_SP_LOCAL_ROUTER.get())


def local_kv_comp_enabled() -> bool:
    return enabled() and bool(
        tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_LOCAL_KV_COMP.get()
    )


def local_engram_enabled() -> bool:
    return enabled() and bool(
        tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_LOCAL_ENGRAM.get()
    )


def defer_oproj_mask_enabled() -> bool:
    return enabled() and bool(
        tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_DEFER_OPROJ_MASK.get()
    )


def rs_2level_enabled() -> bool:
    return enabled() and bool(
        tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_RS_2LEVEL.get()
    )


def fp8_moe_ag_enabled() -> bool:
    return local_router_enabled() and bool(
        tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_FP8_MOE_AG.get()
    )


def fused_oproj_enabled() -> bool:
    return enabled() and bool(
        tpu_envs.SGLANG_TPU_DSV41_L2_SP_PREFILL_FUSED_OPROJ.get()
    )


def _log_once(key, message: str, *args) -> None:
    """Once per key, outside Dynamo (a logger call breaks a fullgraph capture)."""
    compiling = getattr(torch.compiler, "is_dynamo_compiling", None)
    if (compiling is not None and compiling()) or key in _LOGGED:
        return
    _LOGGED.add(key)
    logger.info(message, *args)


# =============================================================================
# The forward
# =============================================================================


class _Forward:
    """One traced extend in the SP layout: the rank as data, row narrowing and
    gathering, and the metadata view of this rank's rows."""

    def __init__(self, model, rows: int, rank: torch.Tensor, stop: int, coll):
        self.model = model
        self.rows = rows
        self.local = rows // WORLD
        self.stop = stop
        self.coll = coll
        # The lifted attention-TP rank (0-D int64 program input), never an int:
        # shared compilation ships one program to every rank.
        self.rank = rank.to(torch.int32).reshape(1)
        self.offset = (self.rank * self.local).reshape(())
        self.layer = None  # the encoder layer whose sublayers run SP
        self.full_rows_before = full_rows_before(
            model, stop, local_engram=local_engram_enabled()
        )
        self._metadata: dict = {}
        self.moe_reduce: Optional[str] = None
        self.precomputed_topk: Optional[tuple] = None
        self.prequant_moe: Optional[tuple] = None
        self.local_router: bool = False
        self.fp8_moe_ag: bool = False
        self.local_kv_comp: bool = False
        self.local_engram: bool = False
        self.defer_oproj_mask: bool = False
        self.fused_oproj: bool = False

    def rows_of(self, t: torch.Tensor) -> torch.Tensor:
        """This rank's rows of a full-row tensor."""
        blocks = t.reshape(WORLD, self.local, *t.shape[1:])
        return blocks.index_select(0, self.rank).reshape(self.local, *t.shape[1:])

    def all_gather(self, t: torch.Tensor) -> torch.Tensor:
        return self.coll.all_gather(t.contiguous())

    def quant_all_gather_fp8(
        self, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.coll.quant_all_gather_fp8 is not None
        return self.coll.quant_all_gather_fp8(t.contiguous())

    def reduce_scatter(self, t: torch.Tensor) -> torch.Tensor:
        return self.coll.reduce_scatter(t.contiguous(), self.rank)

    def narrow_state(self, state):
        """The full-row state of a layer input, narrowed to this rank's rows."""
        return state.take_rows(self.rows_of)

    def gather_state(self, state, *, residual_only: bool):
        """This rank's rows of a layer output, all-gathered back to full rows.
        ``residual_only``: the next reader rewrites the residual (Engram), which
        drops the normed input and the gate stats, so they are not gathered."""
        from sglang.srt.models.deepseek_v4_mhc import HcNormed, HcState

        if not isinstance(state.streams, torch.Tensor):
            raise RuntimeError(
                f"SGLANG_TPU_DSV41_L2_SP_PREFILL: cannot gather a "
                f"{type(state.streams).__name__} mHC state"
            )
        pre = None if state.pre is None else self.all_gather(state.pre)
        if residual_only:
            return HcState(self.all_gather(state.streams), pre)
        normed = None
        if isinstance(state.input, HcNormed):
            normed = HcNormed(self.all_gather(state.input.rows))
        stats = None
        if state.stats is not None:
            stats = tuple(self.all_gather(t) for t in state.stats)
        return HcState(self.all_gather(state.streams), pre, normed, stats)

    def local_metadata(self, metadata):
        """``metadata`` (the forward's, every row) narrowed to this rank's rows:
        per-row fields sliced, per-request tables kept, request boundaries
        shifted by the rank's first row and clamped to its rows (a request this
        rank does not reach is empty; rows past the last real row stay padding).
        Lazy per-forward fields start empty. Built once per forward."""
        cached = self._metadata.get(id(metadata))
        if cached is not None and cached[0] is metadata:
            return cached[1]
        from sglang_tpu.models.deepseek_v41.attention_backend import (
            DSV41TPUForwardMetadata,
            LowRatioMetadata,
        )

        rows = self.rows_of
        starts = metadata.query_start_loc
        local_starts = (starts - self.offset.to(starts.dtype)).clamp(0, self.local)
        low_ratio = {
            ratio: LowRatioMetadata(
                out_loc=rows(low.out_loc),
                lengths=rows(low.lengths),
                index_pages=low.index_pages,
            )
            for ratio, low in metadata.low_ratio.items()
        }
        local = DSV41TPUForwardMetadata(
            positions=rows(metadata.positions),
            query_start_loc=local_starts,
            token_rows=rows(metadata.token_rows),
            token_req_pool=rows(metadata.token_req_pool),
            valid=rows(metadata.valid),
            compress_valid=rows(metadata.compress_valid),
            out_cache_loc=rows(metadata.out_cache_loc),
            full_pages=metadata.full_pages,
            swa_pages=metadata.swa_pages,
            swa_minimum=metadata.swa_minimum,
            low_ratio=low_ratio,
            # Static aux data: picks the same main-KV gather groups as the full
            # forward (gather_groups_for).
            tail_rows=metadata.tail_rows,
        )
        self._metadata[id(metadata)] = (metadata, local)
        return local


def full_rows_before(
    model, stop: int, *, local_engram: Optional[bool] = None
) -> frozenset:
    """Layers in ``(0, stop]`` whose input the model loop reads at full rows: an
    Engram layer (unless ``local_engram`` runs it on local rows), a DSpark
    capture layer, and ``stop`` (the decoder start)."""
    if local_engram is None:
        local_engram = local_engram_enabled()
    capture = set(model.dspark_layers_to_capture or ())
    out = {stop}
    for i in range(1, stop):
        if (not local_engram and model.layers[i].engram is not None) or i in capture:
            out.add(i)
    return frozenset(out)


def _current() -> Optional[_Forward]:
    return _ACTIVE[-1] if _ACTIVE else None


def local_engram_forward(tokens: int) -> Optional[_Forward]:
    """The active SP forward when ``SGLANG_TPU_DSV41_L2_SP_PREFILL_LOCAL_ENGRAM``
    is running an Engram layer on ``tokens`` local rows, else None."""
    forward = _current()
    if forward is None or not local_engram_enabled() or tokens != forward.local:
        return None
    return forward


def _engage_reason(model, hidden_states, forward_batch) -> Optional[str]:
    """Why this layer loop keeps the TP8 path, or None to run it SP."""
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    plan = _PLAN[0] if _PLAN else None
    if plan is None or plan.model() is not model:
        return "not the prepared target model"
    if forward_batch.forward_mode != ForwardMode.EXTEND:
        return f"forward mode {forward_batch.forward_mode.name}"
    if getattr(forward_batch, "encoder_swa_replay", False):
        return "two-pass encoder SWA replay"
    if getattr(model, "layer_split", None) is not None:
        return "Engram split cut"
    if model.start_layer != 0 or model.end_layer < plan.stop:
        return f"layers [{model.start_layer}, {model.end_layer})"
    if hidden_states.shape[0] != ROWS:
        return f"rows {hidden_states.shape[0]} (SP serves {ROWS})"
    return None


def forward_layers(original, model, *args, **kwargs):
    """AROUND DeepseekV4Model._forward_layers_hc_pre_from_prev: runs the layer loop
    in the SP layout when the forward engages."""
    names = ("positions", "hidden_states", "forward_batch")
    bound = dict(zip(names, args))
    bound.update({k: v for k, v in kwargs.items() if k in names})
    hidden_states, forward_batch = bound["hidden_states"], bound["forward_batch"]
    why = _engage_reason(model, hidden_states, forward_batch)
    rows = int(hidden_states.shape[0])
    if why is not None:
        if _PLAN and _PLAN[0].model() is model:
            _log_once(
                ("skip", rows, why),
                "[dsv41] site=%s rows=%d used=False why=%s",
                SITE,
                rows,
                why,
            )
        return original(model, *args, **kwargs)
    from sglang.srt.layers import dp_attention

    rank = dp_attention._rank_tensor("attn_tp", hidden_states.device)
    forward = _Forward(model, rows, rank, _PLAN[0].stop, _COLLECTIVES[0])
    _ACTIVE.append(forward)
    try:
        out = original(model, *args, **kwargs)
    finally:
        _ACTIVE.remove(forward)
    _log_once(
        (
            "used",
            rows,
            forward.moe_reduce,
            forward.local_router,
            forward.fp8_moe_ag,
            forward.local_kv_comp,
            forward.local_engram,
            forward.defer_oproj_mask,
            forward.fused_oproj,
        ),
        "[dsv41] site=%s rows=%d used=True local_rows=%d layers=0-%d "
        "full_rows_before=%s moe=%s local_router=%s fp8_moe_ag=%s "
        "local_kv_comp=%s local_engram=%s defer_oproj_mask=%s fused_oproj=%s",
        SITE,
        rows,
        forward.local,
        forward.stop - 1,
        ",".join(str(i) for i in sorted(forward.full_rows_before)),
        forward.moe_reduce,
        forward.local_router,
        forward.fp8_moe_ag,
        forward.local_kv_comp,
        forward.local_engram,
        forward.defer_oproj_mask,
        forward.fused_oproj,
    )
    return out


_LAYER_ARGS = ("positions", "state", "input_ids", "forward_batch", "input_ids_global")


def _rows(state) -> int:
    return int(state.streams.shape[0])


def forward_layer(original, layer, *args, **kwargs):
    """AROUND NonCudaDecoderMixin.forward_hc_pre_from_prev: an encoder layer of an
    SP forward runs on this rank's rows; its output is gathered back to full rows
    before a layer the loop reads at full rows."""
    forward = _current()
    if forward is None:
        return original(layer, *args, **kwargs)
    layer_id = layer.layer_id
    model = forward.model
    # Only the target's own encoder layers (the mixin also runs NextN layers).
    if not 0 <= layer_id < forward.stop or model.layers[layer_id] is not layer:
        return original(layer, *args, **kwargs)
    bound = dict(zip(_LAYER_ARGS, args))
    bound.update(kwargs)
    state = bound["state"]
    rows = _rows(state)
    if rows == forward.rows:
        bound["state"] = forward.narrow_state(state)
    elif rows != forward.local:
        raise RuntimeError(
            f"SGLANG_TPU_DSV41_L2_SP_PREFILL: layer {layer_id} got a {rows}-row "
            f"state, neither {forward.rows} nor {forward.local}"
        )
    outer = forward.layer
    forward.layer = layer
    try:
        out = original(layer, **bound)
    finally:
        forward.layer = outer
    following = layer_id + 1
    if following in forward.full_rows_before:
        residual_only = (
            following < forward.stop
            and model.layers[following].engram is not None
            and following not in (model.dspark_layers_to_capture or ())
        )
        out = forward.gather_state(out, residual_only=residual_only)
    return out


def attention_forward(original, attn, *args, **kwargs):
    """AROUND MQALayer.forward: an SP layer's attention runs ``sp_attention``."""
    forward = _current()
    if forward is None or forward.layer is None or forward.layer.self_attn is not attn:
        return original(attn, *args, **kwargs)
    names = ("x", "positions", "forward_batch", "x_quant", "defer_all_reduce")
    bound = dict(zip(names, args))
    bound.update(kwargs)
    return sp_attention(
        forward, attn, bound["x"], bound["positions"], bound["forward_batch"]
    )


def moe_forward(original, layer, hidden_states, forward_batch, **kwargs):
    """AROUND NonCudaDecoderMixin._run_moe_ffn_dp_sync: an SP layer's MoE runs
    ``sp_moe``."""
    forward = _current()
    if forward is None or forward.layer is not layer:
        return original(layer, hidden_states, forward_batch, **kwargs)
    return sp_moe(forward, original, layer, hidden_states, forward_batch, **kwargs)


def engram_forward(original, engram, *args, **kwargs):
    """AROUND Engram.forward: with ``SGLANG_TPU_DSV41_L2_SP_PREFILL_LOCAL_ENGRAM``,
    run an encoder Engram layer directly on this rank's local residual rows by
    narrowing ``hash_ids`` and ``input_ids`` to this rank's rows (and slicing
    the HBM/host-staged packed words in ``engram_host.staged_lookup`` before
    ``unpack_rows``). Decode/verify and full-row forwards pass straight through."""
    forward = _current()
    if forward is None or not local_engram_enabled():
        return original(engram, *args, **kwargs)
    names = ("x", "hash_ids", "forward_batch")
    bound = dict(zip(names, args))
    bound.update(kwargs)
    x = bound.get("x")
    hash_ids = bound.get("hash_ids")
    if (
        x is None
        or hash_ids is None
        or x.shape[0] != forward.local
        or hash_ids.shape[0] != forward.rows
    ):
        return original(engram, *args, **kwargs)
    forward.local_engram = True
    bound["hash_ids"] = forward.rows_of(hash_ids)
    input_ids = bound.get("input_ids")
    if input_ids is not None and input_ids.shape[0] == forward.rows:
        bound["input_ids"] = forward.rows_of(input_ids)
    return original(engram, **bound)


# =============================================================================
# Sublayers
# =============================================================================


def sp_attention(forward: _Forward, attn, x, positions, forward_batch):
    """One encoder layer's attention on this rank's rows ``x`` [R, hidden] with
    every head: returns its wo_b output [R, hidden], complete (no all-reduce)."""
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang_tpu.models.deepseek_v41.attention_backend import apply_rope

    backend = get_attn_backend()
    metadata = backend.get_or_create_metadata(forward_batch)
    local = forward.local_metadata(metadata)
    rows = x.shape[0]
    pos = forward.rows_of(positions)

    # The serving path's qa (prepare_mqa_qkv without the boundary's precomputed
    # qa, which does not engage at these rows): wqkv_a, the norms, kv RoPE.
    qkv_a, _ = attn.wqkv_a(x)
    q_lora = attn.q_norm(qkv_a[..., : attn.q_lora_rank])
    kv = attn.kv_norm(qkv_a[..., attn.q_lora_rank :])
    kv = apply_rope(kv, pos, attn.freqs_cis)
    q = _fp8_linear(q_lora, attn.dsv41_sp_wq_b, attn.dsv41_sp_wq_b_scale)
    q = apply_rope(q.view(rows, attn.n_heads, attn.head_dim), pos, attn.freqs_cis)

    # Every rank writes every row: the replicated pools stay identical.
    kv_all = forward.all_gather(kv)
    if attn.compress_ratio in (1, 2):
        if attn.compressor is not None:
            if local_kv_comp_enabled():
                forward.local_kv_comp = True
                _compress_and_publish_local(
                    forward, backend, attn, x, local, metadata
                )
            else:
                backend._compress_and_publish(
                    layer=attn, x=forward.all_gather(x), metadata=metadata
                )
        if attn.indexer is not None:
            backend._select(layer=attn, x=x, q_lora=q_lora, metadata=local)
    _publish_swa(backend, attn.attn_mqa.layer_id, kv_all, metadata)

    defer_mask = defer_oproj_mask_enabled()
    if defer_mask:
        forward.defer_oproj_mask = True
    use_fused_oproj = fused_oproj_enabled() and attn.dsv41_sp_wo_a.ndim == 2
    if use_fused_oproj:
        forward.fused_oproj = True
    out = _attend(backend, attn, q, local, mask_output=not defer_mask)
    return _project_output(
        attn,
        out,
        local.valid,
        defer_mask=defer_mask,
        fused_oproj=use_fused_oproj,
    )


def _compress_and_publish_local(
    forward: _Forward, backend, attn, x: torch.Tensor, local, metadata
) -> None:
    """Run ``attn.compressor`` on this rank's local rows ``x`` [R, hidden]
    before all-gathering the smaller projected tensor, then publish the
    identical main-KV and index-K records on every rank. Bitwise to
    ``backend._compress_and_publish(layer=attn, x=forward.all_gather(x),
    metadata=metadata)`` for both ratio-1 and ratio-2 compressors."""
    from sglang_tpu.models.deepseek_v41.attention_backend import (
        _backend_rope,
        rope_table,
    )

    pool = backend.token_to_kv_pool
    ratio = attn.compress_ratio
    compressor = attn.compressor
    records = metadata.low_ratio[ratio].out_loc
    indexer = attn.indexer
    owns_k = indexer is not None and indexer.owns_k

    if ratio == 1:
        kv_local = torch.mm(x.float(), compressor.wkv.weight.float().t())
        latent_local = compressor.norm(kv_local.float()).to(torch.bfloat16)
        latent_roped_local = _backend_rope(
            backend, latent_local, local.positions, attn.freqs_cis, None
        )
        if owns_k:
            keys_local = _backend_rope(
                backend,
                indexer.k_norm(indexer.wk(latent_local)),
                local.positions,
                attn.freqs_cis,
                None,
            )
            d = int(latent_roped_local.shape[-1])
            packed_all = forward.all_gather(
                torch.cat((latent_roped_local, keys_local), dim=-1)
            )
            latent_all = packed_all[:, :d].contiguous()
            keys_all = packed_all[:, d:].contiguous()
            index_k = pool.get_index_k(attn.layer_id)
            index_k.copy_(
                backend.indexer_ops.write_index_k(
                    index_k, records, keys_all, pool.index_k_layout(attn.layer_id)
                )
            )
            metadata.prepared_candidates.pop(pool.index_source(attn.layer_id), None)
        else:
            latent_all = forward.all_gather(latent_roped_local)
        words, scales = pool.get_main_kv(attn.layer_id)
        new_words, new_scales = backend.csa2_ops.publish_main(
            words, scales, records, latent_all
        )
        words.copy_(new_words)
        scales.copy_(new_scales)
        return

    # ratio == 2: project local [R, hidden] -> 2 x f32[R, D], all-gather packed
    # f32[R, 2*D] -> f32[W*R, 2*D] (8 MB vs 20 MB bf16 x), then run pair
    # pooling (which updates the replicated pair-state ring) and publish.
    kv_local, score_local = compressor.project(x)
    d = int(kv_local.shape[-1])
    kv_score_all = forward.all_gather(torch.cat((kv_local, score_local), dim=-1))
    kv_all = kv_score_all[:, :d].contiguous()
    score_all = kv_score_all[:, d:].contiguous()
    pooled, group_pos = backend._pool_pairs(
        layer=attn, kv=kv_all, score=score_all, metadata=metadata
    )
    latent = compressor.norm(pooled.float()).to(torch.bfloat16)
    comp_rope_rows = (
        backend._shared_rope_rows_even(rope_table(attn.freqs_cis), metadata)
        if getattr(backend, "_verify_rope_dedup_on", False)
        else None
    )
    if owns_k:
        keys = _backend_rope(
            backend,
            indexer.k_norm(indexer.wk(latent)),
            group_pos,
            attn.freqs_cis,
            comp_rope_rows,
        )
        index_k = pool.get_index_k(attn.layer_id)
        index_k.copy_(
            backend.indexer_ops.write_index_k(
                index_k, records, keys, pool.index_k_layout(attn.layer_id)
            )
        )
        metadata.prepared_candidates.pop(pool.index_source(attn.layer_id), None)
    latent = _backend_rope(backend, latent, group_pos, attn.freqs_cis, comp_rope_rows)
    words, scales = pool.get_main_kv(attn.layer_id)
    new_words, new_scales = backend.csa2_ops.publish_main(
        words, scales, records, latent
    )
    words.copy_(new_words)
    scales.copy_(new_scales)


def _publish_swa(backend, layer_id: int, kv: torch.Tensor, metadata) -> None:
    """The SWA write of ``DSV41TPUAttnBackend._attention`` for every row of the
    forward (``metadata`` is the full one), including its request-window moves."""
    from sglang_tpu.models.deepseek_v41.request_window import WindowPageMoves

    backend._swa_metadata(metadata)
    swa = backend.token_to_kv_pool.get_swa_pages(layer_id)
    kv = kv.reshape(kv.shape[0], -1).contiguous()
    records = metadata.swa_write_records
    plan = metadata.swa_window_plan
    ops = backend.csa2_ops
    if isinstance(plan, WindowPageMoves):
        swa.copy_(ops.copy_swa_pages(swa, plan.history_src, plan.history_dst))
        swa.copy_(backend._publish_swa(metadata, swa, records, kv))
        swa.copy_(ops.copy_swa_pages(swa, plan.commit_src, plan.commit_dst))
        return
    if plan is not None:
        history = swa.reshape(-1, kv.shape[1])[plan.history_src]
        kv = torch.cat((kv, history, kv[plan.commit_token]))
        records = torch.cat((records, plan.history_dst, plan.commit_dst))
    swa.copy_(backend._publish_swa(metadata, swa, records, kv))


def _attend(
    backend, attn, q: torch.Tensor, local, *, mask_output: bool = True
) -> torch.Tensor:
    """CSA2 of this rank's queries over the published SWA pages (and the layer's
    selected main records): ``_attention`` after its write, on ``local``."""
    from sglang_tpu.models.deepseek_v41.attention_backend import rope_table

    layer = attn.attn_mqa
    backend._swa_metadata(local)
    swa = backend.token_to_kv_pool.get_swa_pages(layer.layer_id)
    sink = attn.attn_sink.detach().float()
    cos_sin = backend._attention_cos_sin(rope_table(attn.freqs_cis), local)
    if attn.compress_ratio:
        out = backend._attend_main(
            q=q.contiguous(),
            swa=swa,
            sink=sink,
            cos_sin=cos_sin,
            layer=layer,
            compress_ratio=attn.compress_ratio,
            metadata=local,
        )
    else:
        out = backend.csa2_ops.attention(
            q.contiguous(),
            swa,
            local.swa_meta,
            local.swa_bounds,
            local.query_start_loc,
            local.positions,
            sink,
            cos_sin,
            0,
            float(layer.scaling),
        )
    if not mask_output:
        return out
    return out.masked_fill(~local.valid[:, None, None], 0)


def _fp8_linear(x, weight, scale):
    from sglang_tpu.fp8_linear import apply_tpu_fp8_linear

    return apply_tpu_fp8_linear(x, weight, scale)


def _fused_oproj(
    x: torch.Tensor,
    wa: torch.Tensor,
    sa: torch.Tensor,
    wb: torch.Tensor,
    sb: torch.Tensor,
    valid: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run the single-core fused wo_a + wo_b Pallas op on ``x`` [R, 64, 512]."""
    from sglang_tpu.models.deepseek_v41 import output_projection as oproj

    x_bf16 = x.to(torch.bfloat16).contiguous()
    if valid is not None and oproj.row_mask_in_kernel_enabled():
        return oproj.register_masked_op()(
            x_bf16, wa, sa, wb, sb, valid.to(torch.int32)
        )
    out = oproj.register_op()(x_bf16, wa, sa, wb, sb)
    if valid is not None:
        out = out.masked_fill(~valid[:, None], 0)
    return out


def _project_output(
    attn,
    out: torch.Tensor,
    valid: torch.Tensor,
    *,
    defer_mask: bool = False,
    fused_oproj: bool = False,
) -> torch.Tensor:
    """wo_a then wo_b of every head group.

    Default path: group g is rank g's TP8 wo_a and wo_b shard, computed as rank
    g computes it today (FP8 wo_a on its 8 heads, FP8 wo_b on its o_lora slice),
    and the eight partials summed in f32 here instead of by the all-reduce.
    With ``fused_oproj=True`` (``SGLANG_TPU_DSV41_L2_SP_PREFILL_FUSED_OPROJ=1``):
    runs the existing single-core fused wo_a + wo_b kernel on all 64 heads in
    one tile (``R=256 <= MAX_TILE=320``). Padding rows are zero."""
    wa, sa = attn.dsv41_sp_wo_a, attn.dsv41_sp_wo_a_scale
    wb, sb = attn.dsv41_sp_wo_b, attn.dsv41_sp_wo_b_scale
    if fused_oproj:
        if defer_mask:
            return _fused_oproj(out, wa, sa, wb, sb, valid=valid)
        return _fused_oproj(
            out.masked_fill(~valid[:, None, None], 0), wa, sa, wb, sb, valid=None
        )
    rows = out.shape[0]
    if defer_mask:
        groups = out.reshape(rows, WORLD, -1)
    else:
        groups = out.masked_fill(~valid[:, None, None], 0).reshape(rows, WORLD, -1)
    total = None
    for g in range(WORLD):
        a = _fp8_linear(groups[:, g].to(torch.bfloat16).contiguous(), wa[g], sa[g])
        part = _fp8_linear(a, wb[g], sb[g]).float()
        total = part if total is None else total + part
    result = total.to(torch.bfloat16)
    return result.masked_fill(~valid[:, None], 0) if defer_mask else result


def _run_local_router(forward: _Forward, mlp, x_local: torch.Tensor, input_ids_global):
    """Run ``mlp``'s router (gate + top-k) on this rank's ``forward.local`` rows
    and all-gather the packed ``(topk_weights, topk_ids)`` pair back to full
    rows. Returns a ``StandardTopKOutput`` or ``None`` to fall back to the
    replicated full-row router."""
    if x_local.shape[0] != forward.local:
        return None
    if getattr(mlp, "is_hash", False) or getattr(
        mlp, "_fuse_shared_experts_inside_sbo", False
    ):
        return None
    gate = getattr(mlp, "gate", None)
    topk = getattr(mlp, "topk", None)
    experts = getattr(mlp, "experts", None)
    if gate is None or topk is None or experts is None:
        return None
    if not hasattr(topk, "routing_inputs"):
        return None

    from sglang.srt.eplb.expert_distribution import (
        get_global_expert_distribution_recorder,
    )
    from sglang.srt.layers.moe.topk import StandardTopKOutput, TopKOutputChecker

    if get_global_expert_distribution_recorder().recording:
        return None
    bound, dispatch_info = topk.routing_inputs()
    if dispatch_info is not None:
        return None
    local_non_padded = (
        None
        if bound is None
        else (bound - forward.offset.to(bound.dtype)).clamp(0, forward.local)
    )
    local_logits = gate(x_local)
    use_vision_topk = getattr(gate, "e_score_correction_bias_vl", None) is not None
    if use_vision_topk:
        from sglang.srt.multimodal.dsv41.vl_routing import vision_topk

        local_ids_arg = (
            None if input_ids_global is None else forward.rows_of(input_ids_global)
        )
        local_out = vision_topk(
            mlp,
            local_logits,
            local_ids_arg,
            num_token_non_padded=local_non_padded,
        )
    else:
        local_out = topk(
            x_local,
            local_logits,
            num_token_non_padded=local_non_padded,
        )
    if not TopKOutputChecker.format_is_standard(local_out):
        return None
    local_w = local_out.topk_weights.to(torch.float32).contiguous()
    local_ids = local_out.topk_ids.to(torch.int32).contiguous()
    k = int(local_ids.shape[1])
    # Single packed s32[local, 2*k] all-gather preserves exact IEEE-754 weight bits.
    packed = torch.cat((local_w.view(torch.int32), local_ids), dim=-1)
    gathered = forward.all_gather(packed)
    all_w = gathered[:, :k].contiguous().view(torch.float32)
    all_ids = gathered[:, k:].contiguous()
    return StandardTopKOutput(all_w, all_ids, local_logits)


def moe_forward_normal(original, mlp, hidden_states, *args, **kwargs):
    """AROUND DeepseekV2MoE.forward_normal: consume the all-gathered precomputed
    ``topk_output`` from ``_run_local_router`` instead of repeating ``gate`` and
    ``topk`` on all 2048 rows. Decode/verify (no active SP forward) passes
    straight through to ``original``."""
    forward = _current()
    if (
        forward is None
        or forward.precomputed_topk is None
        or forward.precomputed_topk[0] is not mlp
        or hidden_states.shape[0] == 0
    ):
        return original(mlp, hidden_states, *args, **kwargs)
    names = (
        "gemm_output_zero_allocator",
        "input_ids",
        "input_ids_global",
        "skip_shared_experts",
        "use_vision_topk",
        "return_moe_output",
        "leave_output_sum",
    )
    bound = dict(zip(names, args))
    bound.update(kwargs)
    return_moe_output = bound.get("return_moe_output", False)
    leave_output_sum = bound.get("leave_output_sum", False)
    skip_shared_experts = bound.get("skip_shared_experts", False)
    gemm_alloc = bound.get("gemm_output_zero_allocator", None)
    if not (return_moe_output or leave_output_sum):
        return original(mlp, hidden_states, *args, **kwargs)
    if getattr(mlp, "_fuse_shared_experts_inside_sbo", False):
        return original(mlp, hidden_states, *args, **kwargs)

    from sglang.srt.layers.moe.kt_ep_wrapper import KTEPWrapperMethod
    from sglang.srt.models.deepseek_v2 import MoEOutput

    _, topk_output = forward.precomputed_topk
    prequant = (
        (forward.prequant_moe[1], forward.prequant_moe[2])
        if (forward.prequant_moe is not None and forward.prequant_moe[0] is mlp)
        else None
    )
    defer_shared = not mlp.experts.moe_runner_config.inplace
    shared_output = None
    if not defer_shared and not skip_shared_experts:
        if prequant is not None:
            shared_output = mlp._forward_shared_experts(
                hidden_states, gemm_alloc, pre_quant_input=prequant
            )
        else:
            shared_output = mlp._forward_shared_experts(hidden_states, gemm_alloc)
    if prequant is not None:
        final_hidden_states = mlp.experts(
            hidden_states, topk_output, pre_quant_input=prequant
        )
    else:
        final_hidden_states = mlp.experts(hidden_states, topk_output)
    if (
        not mlp.experts.should_fuse_routed_scaling_factor_in_topk
        or isinstance(mlp.experts.quant_method, KTEPWrapperMethod)
    ):
        final_hidden_states = final_hidden_states * mlp.routed_scaling_factor
    if defer_shared and not skip_shared_experts:
        if prequant is not None:
            shared_output = mlp._forward_shared_experts(
                hidden_states, gemm_alloc, pre_quant_input=prequant
            )
        else:
            shared_output = mlp._forward_shared_experts(hidden_states, gemm_alloc)
    return MoEOutput(
        routed=final_hidden_states,
        shared=shared_output,
        experts=mlp.experts,
        routed_scaling_factor=mlp.routed_scaling_factor,
        shared_is_replicated=mlp._shared_expert_tp1,
    )


def _fp8_moe_ag_eligible(forward: _Forward, mlp, x: torch.Tensor) -> bool:
    """Whether ``mlp`` can consume pre-quantized ``(f8e4m3fn, f32 scale)`` rows
    from ``quant_all_gather_fp8`` instead of all-gathering bf16 rows."""
    if not fp8_moe_ag_enabled() or forward.coll.quant_all_gather_fp8 is None:
        return False
    if x.ndim != 2 or x.dtype != torch.bfloat16 or x.shape[0] != forward.local:
        return False
    from sglang_tpu.models.deepseek_v41 import local_expert_moe

    experts = getattr(mlp, "experts", None)
    if not getattr(experts, local_expert_moe.READY_ATTR, False):
        return False
    if forward.rows <= local_expert_moe._loop_max_rows():
        return False
    if getattr(mlp, "num_fused_shared_experts", 0) == 0:
        shared = getattr(mlp, "shared_experts", None)
        if shared is not None:
            gate_up = getattr(shared, "gate_up_proj", None)
            weight = getattr(gate_up, "weight", None)
            if (
                weight is None
                or weight.dtype != torch.float8_e4m3fn
                or getattr(gate_up, "weight_scale", None) is None
                or getattr(gate_up, "weight_block_size", None) is not None
            ):
                return False
    return True


def sp_moe(forward: _Forward, original, layer, x, forward_batch, **kwargs):
    """One encoder layer's MoE for this rank's rows ``x`` [R, hidden]: every rank's
    rows gathered, today's routed and shared experts on all of them without the
    all-reduce, then the ring (or 2-level) reduce-scatter back to this rank's rows.

    With SGLANG_TPU_DSV41_L2_SP_LOCAL_ROUTER=1, the router (gate + top-k) runs
    on this rank's local rows ``x`` before the gather and only the packed
    (topk_weights, topk_ids) pair is all-gathered. With
    SGLANG_TPU_DSV41_L2_SP_PREFILL_FP8_MOE_AG=1 as well, ``x`` is row-quantized
    locally before the all-gather and ``(f8e4m3fn, f32 scale)`` is gathered and
    fed directly into local_expert_moe and the FP8 shared expert."""
    from sglang.srt.models.deepseek_v2 import MoEOutput

    if kwargs.get("return_moe_output"):
        raise RuntimeError(
            "SGLANG_TPU_DSV41_L2_SP_PREFILL: a deferred MoE output was asked for"
        )
    kwargs["return_moe_output"] = True
    precomputed = None
    if local_router_enabled():
        precomputed = _run_local_router(
            forward, layer.mlp, x, kwargs.get("input_ids_global")
        )
    if precomputed is not None:
        forward.local_router = True
        prev_topk = forward.precomputed_topk
        prev_prequant = forward.prequant_moe
        forward.precomputed_topk = (layer.mlp, precomputed)
        try:
            if _fp8_moe_ag_eligible(forward, layer.mlp, x):
                forward.fp8_moe_ag = True
                q_all, scale_all = forward.quant_all_gather_fp8(x)
                forward.prequant_moe = (layer.mlp, q_all, scale_all)
                out = original(layer, q_all, forward_batch, **kwargs)
            else:
                out = original(layer, forward.all_gather(x), forward_batch, **kwargs)
        finally:
            forward.precomputed_topk = prev_topk
            forward.prequant_moe = prev_prequant
    else:
        out = original(layer, forward.all_gather(x), forward_batch, **kwargs)
    if isinstance(out, MoEOutput):
        forward.moe_reduce = (
            "two_level_reduce_scatter"
            if rs_2level_enabled()
            else "ring_reduce_scatter"
        )
        return forward.reduce_scatter(out.get_merged())
    # The MoE reduced its rows itself: keep this rank's (correct, but the
    # all-reduce runs).
    forward.moe_reduce = "allreduce_rows"
    return forward.rows_of(out)


# =============================================================================
# Load
# =============================================================================


def _unwrap(linear):
    """A RowParallelLinear behind the two-shot all-reduce wrapper, or itself."""
    return getattr(linear, "linear", linear)


def layer_problems(layer) -> list:
    """Why an encoder layer cannot run SP (empty when it can)."""
    attn, mlp = layer.self_attn, layer.mlp
    out = []
    if type(attn).__name__ != "MQALayer" or not attn.is_dsv41:
        return ["not a V4.1 MQALayer"]
    if attn.use_mega_attention:
        out.append("mega attention")
    if attn.n_local_heads * WORLD != attn.n_heads or attn.n_local_groups != 1:
        out.append(
            f"heads {attn.n_heads} / local {attn.n_local_heads} / local groups "
            f"{attn.n_local_groups}"
        )
    if not attn.fuse_wqa_wkv:
        out.append("wq_a and wkv not fused")
    w = attn.wq_b.weight
    if w.dtype != torch.float8_e4m3fn or w.dim() != 2:
        out.append("wq_b must be FP8 [q_lora_rank, local heads * head_dim]")
    elif tuple(w.shape) != (attn.q_lora_rank, attn.n_local_heads * attn.head_dim):
        out.append(f"wq_b shape {tuple(w.shape)}")
    elif attn.wq_b.weight_scale.numel() != w.shape[1]:
        out.append("wq_b scale is not per output channel")
    # Set only by the TP8 FP8 wo_a prepare (tp8_wo_a.prepare_model).
    wa = getattr(attn, "dsv41_tp8_wa", None)
    if wa is None:
        out.append("no TP8 FP8 wo_a (SGLANG_TPU_DSV41_TP8_WO_A_FP8=1)")
    wo_b = _unwrap(attn.wo_b)
    wb = wo_b.weight
    if wb.dtype != torch.float8_e4m3fn or wb.dim() != 2:
        out.append("wo_b must be FP8 [o_lora_rank, hidden]")
    elif wa is not None and wb.shape[0] != wa.shape[1]:
        out.append(f"wo_b {tuple(wb.shape)} does not take wo_a {tuple(wa.shape)}")
    elif wo_b.weight_scale.numel() != wb.shape[1]:
        out.append("wo_b scale is not per output channel")
    if fused_oproj_enabled():
        from sglang_tpu.models.deepseek_v41 import output_projection as oproj

        if (attn.n_heads, attn.head_dim, attn.o_lora_rank) != (
            oproj.HEADS,
            oproj.HEAD_DIM,
            oproj.RANK,
        ):
            out.append(
                "fused o-proj heads/head_dim/rank "
                f"{(attn.n_heads, attn.head_dim, attn.o_lora_rank)} != "
                f"{(oproj.HEADS, oproj.HEAD_DIM, oproj.RANK)}"
            )
        if wb.dim() == 2 and wb.shape[1] != oproj.HIDDEN:
            out.append(f"fused o-proj wo_b hidden {wb.shape[1]} != {oproj.HIDDEN}")
    if attn.attn_sink.numel() != attn.n_heads:
        out.append("attention sinks are not per head")
    if type(mlp).__name__ != "DeepseekV2MoE":
        out.append(f"MoE {type(mlp).__name__}")
    else:
        if not mlp.reduce_results:
            out.append("the MoE does not reduce its own output")
        if mlp._shared_expert_tp1:
            out.append("replicated (TP1) shared expert")
        if mlp.dp_local_forward is not None:
            out.append("a DP-local MoE seam is set")
    return out


def _gather_shards(t: torch.Tensor, group, *, on_cpu: bool = False) -> torch.Tensor:
    """[W, *t.shape]: every rank's ``t`` in rank order, on t's device (or CPU
    when ``on_cpu`` is True). Through the TP group's gloo group at load (eager,
    outside any trace), as bytes."""
    import torch.distributed as dist

    host = t.detach().to("cpu", copy=True).contiguous()
    data = host.reshape(-1).view(torch.uint8)
    parts = [torch.empty_like(data) for _ in range(WORLD)]
    dist.all_gather(parts, data, group=group)
    stacked = torch.stack(parts).view(host.dtype).reshape(WORLD, *host.shape).clone()
    return stacked if on_cpu else stacked.to(t.device)


def _set_param(module, name: str, value: torch.Tensor) -> None:
    setattr(module, name, torch.nn.Parameter(value, requires_grad=False))


def _to_base_device(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Return a fresh contiguous base tensor on ``device`` (no deferred view
    history over another device buffer, avoiding eager ``execute_as_strided``
    reformatting launches before compiled SP prefill chunks)."""
    if t.device.type != "cpu":
        t = t.detach().to("cpu", copy=True)
    return t.contiguous().clone().to(device)


def _pack_fused_oproj_weights(
    wa_host: torch.Tensor,
    sa_host: torch.Tensor,
    wb_host: torch.Tensor,
    sb_host: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack gathered TP8 shards ``wa [W, k_a, rank]``, ``sa [W, rank]``,
    ``wb [W, rank, hidden]``, ``sb [W, hidden]`` into the single-core fused
    o-proj contract: ``wa [k_a, W * rank]``, ``sa [W * rank]``,
    ``wb [W * rank, hidden]``, ``sb [hidden]``.

    ``wa`` / ``sa`` are reshaped bit-exact (output channels per group are
    independent). For ``wb`` / ``sb``, if every TP8 shard already shares one
    per-channel scale tensor, ``wb`` is reshaped bit-exact; otherwise (TP8
    per-shard channelwise quantization), ``wb`` is dequantized on CPU with each
    shard's ``sb[g]`` and requantized with one global per-output-channel FP8
    scale matching DP8's ``SGLANG_TPU_DSV41_FUSED_OPROJ=1``."""
    w, k_a, rank = wa_host.shape
    hidden = wb_host.shape[2]
    wa = wa_host.permute(1, 0, 2).reshape(k_a, w * rank).contiguous()
    sa = sa_host.to(torch.float32).reshape(w * rank).contiguous()
    sb_f32 = sb_host.to(torch.float32).reshape(w, hidden)
    if torch.equal(sb_f32, sb_f32[:1].expand_as(sb_f32)):
        wb = wb_host.reshape(w * rank, hidden).contiguous()
        sb = sb_f32[0].contiguous()
    else:
        fp8_max = float(torch.finfo(wb_host.dtype).max)
        w_f32 = (wb_host.float() * sb_f32[:, None, :]).reshape(w * rank, hidden)
        sb = torch.clamp(w_f32.abs().amax(dim=0) / fp8_max, min=1e-12).contiguous()
        wb = (
            torch.clamp(w_f32 / sb.unsqueeze(0), -fp8_max, fp8_max)
            .to(wb_host.dtype)
            .contiguous()
        )
    return wa, sa, wb, sb


def build_layer_copies(
    attn, gather, *, fused_oproj: Optional[bool] = None
) -> int:
    """Every rank's wq_b, wo_a and wo_b shard on this rank (``gather(t)`` ->
    [W, *t.shape]); returns their bytes.

    All transposes and reshapes run on CPU before uploading to the parameter's
    device so every SP parameter is a plain contiguous base buffer (no deferred
    view over a device tensor).
    """
    use_fused = fused_oproj_enabled() if fused_oproj is None else bool(fused_oproj)
    device = attn.wq_b.weight.device
    wq_b_host = gather(attn.wq_b.weight.data).detach().to("cpu")
    wq_b_s_host = (
        gather(
            attn.wq_b.weight_scale.data.detach()
            .to("cpu", torch.float32, copy=True)
            .reshape(-1)
        )
        .detach()
        .to("cpu")
    )
    wo_b = _unwrap(attn.wo_b)
    wa_host = gather(attn.dsv41_tp8_wa.data).detach().to("cpu")
    sa_host = (
        gather(
            attn.dsv41_tp8_sa.data.detach()
            .to("cpu", torch.float32, copy=True)
            .reshape(-1)
        )
        .detach()
        .to("cpu")
    )
    wb_host = gather(wo_b.weight.data).detach().to("cpu")
    sb_host = (
        gather(
            wo_b.weight_scale.data.detach()
            .to("cpu", torch.float32, copy=True)
            .reshape(-1)
        )
        .detach()
        .to("cpu")
    )
    if use_fused:
        wa_val, sa_val, wb_val, sb_val = _pack_fused_oproj_weights(
            wa_host, sa_host, wb_host, sb_host
        )
    else:
        wa_val, sa_val, wb_val, sb_val = wa_host, sa_host, wb_host, sb_host
    copies = {
        # Rank r's columns are heads [r * H/W, (r + 1) * H/W): concatenated in
        # rank order they are wq_b of every head. Permute/reshape on CPU so
        # the uploaded device tensor is a plain contiguous base buffer.
        WQ_B: _to_base_device(
            wq_b_host.permute(1, 0, 2).reshape(wq_b_host.shape[1], -1), device
        ),
        WQ_B_SCALE: _to_base_device(wq_b_s_host.reshape(-1), device),
        WO_A: _to_base_device(wa_val, device),
        WO_A_SCALE: _to_base_device(sa_val, device),
        WO_B: _to_base_device(wb_val, device),
        WO_B_SCALE: _to_base_device(sb_val, device),
    }
    for name, value in copies.items():
        _set_param(attn, name, value)
    attn._derived_weight_cache_error = (
        "Online weight updates are not supported with "
        "SGLANG_TPU_DSV41_L2_SP_PREFILL=1: the SP attention weights are load-time "
        "copies."
    )
    return sum(v.numel() * v.element_size() for v in copies.values())


def _resolve_chip_grid_2x2():
    """Resolve the runtime's 2x2x2 whole-chip grid ``grid[gx][gy] = (c0, c1)``
    for ``SGLANG_TPU_DSV41_L2_SP_PREFILL_RS_2LEVEL=1`` at load time."""
    from sglang_tpu.models.deepseek_v41 import sp_collectives as sc
    from sglang_tpu.pp_stage_chips import _stage_core_locations

    locs = [
        ((loc.slice_index, loc.coords), loc.core_on_chip)
        for loc in _stage_core_locations(range(WORLD))
    ]
    return sc.chip_grid_2x2(locs)


def _build_collectives() -> Collectives:
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal.pallas import get_pallas_mesh

    from sglang_tpu.models.deepseek_v41 import sp_collectives as sc
    from sglang_tpu.models.deepseek_v41.fused_ep_mesh_check import check_pallas_mesh
    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    rs_2level = rs_2level_enabled()
    mesh = get_pallas_mesh((sc.AXIS,), (WORLD,))
    # Mesh position = rank: the ring / 2-level tables and the rank input assume it.
    check_pallas_mesh(mesh, site=SITE, whole_chips=rs_2level)
    all_gather = cpu_export_jax_op(
        _OP_ALL_GATHER,
        sc.all_gather_op_body(mesh),
        mesh=mesh,
        input_partition_specs=(P(sc.AXIS),),
        output_partition_specs=(P(),),
    )
    if rs_2level:
        chip_grid = _resolve_chip_grid_2x2()
        reduce_scatter = cpu_export_jax_op(
            _OP_REDUCE_SCATTER_2LEVEL,
            sc.two_level_reduce_scatter_op_body(mesh, chip_grid=chip_grid),
            mesh=mesh,
            input_partition_specs=(P(sc.AXIS), P(sc.AXIS)),
            output_partition_specs=(P(sc.AXIS),),
        )
        logger.info(
            "[dsv41] site=%s rs_2level=True chip_grid=%s",
            SITE,
            chip_grid,
        )
    else:
        reduce_scatter = cpu_export_jax_op(
            _OP_REDUCE_SCATTER,
            sc.reduce_scatter_op_body(mesh, world=WORLD),
            mesh=mesh,
            input_partition_specs=(P(sc.AXIS), P(sc.AXIS)),
            output_partition_specs=(P(sc.AXIS),),
        )
    quant_ag = None
    if fp8_moe_ag_enabled():
        quant_ag = cpu_export_jax_op(
            _OP_QUANT_ALL_GATHER_FP8,
            sc.quant_all_gather_fp8_op_body(mesh),
            mesh=mesh,
            input_partition_specs=(P(sc.AXIS),),
            output_partition_specs=(P(), P()),
        )
    return Collectives(all_gather, reduce_scatter, quant_ag)


def boot_problems(model) -> list:
    """Process-wide conditions (empty when all hold)."""
    from sglang.srt.runtime_context import get_parallel
    from sglang_tpu.attn_tp_runtime import dsv41_tp8_layout_enabled

    parallel = get_parallel()
    out = []
    if not dsv41_tp8_layout_enabled():
        out.append("the TP8 layout (SGLANG_TPU_DSV41_TP8_LAYOUT=1, tp 8, attn_dp 1)")
    if (parallel.tp_size, parallel.attn_tp_size) != (WORLD, WORLD):
        out.append(f"tp {parallel.tp_size} / attention tp {parallel.attn_tp_size}")
    if parallel.pp_size != 1:
        out.append("pipeline parallelism")
    if not model.late_layer_start:
        out.append("decoder SWA bounded replay (late_layer_start)")
    if getattr(model, "layer_split", None) is not None:
        out.append("the Engram split cut")
    return out


def prepare(result, model, target_device):
    """AFTER DefaultModelLoader.postprocess_weights: the boot gate, the load-time
    weight copies, the ops (registered before any trace), the boot log line."""
    if target_device.type != "tpu" or type(model).__name__ != "DeepseekV4ForCausalLM":
        return result
    _PLAN.clear()
    _COLLECTIVES.clear()
    inner = model.model
    problems = boot_problems(inner)
    stop = inner.late_layer_start or 0
    for layer_id in range(stop):
        problems += [f"layer {layer_id}: {p}" for p in layer_problems(inner.layers[layer_id])]
    if problems:
        raise RuntimeError(
            "SGLANG_TPU_DSV41_L2_SP_PREFILL=1 needs: " + "; ".join(problems)
        )
    if fused_oproj_enabled():
        from sglang_tpu.models.deepseek_v41 import output_projection as oproj

        if not oproj._on_kernel_tpu("SGLANG_TPU_DSV41_L2_SP_PREFILL_FUSED_OPROJ"):
            raise RuntimeError(
                "SGLANG_TPU_DSV41_L2_SP_PREFILL_FUSED_OPROJ=1 requires TPU v7"
            )
        oproj.register_op()
        if defer_oproj_mask_enabled() and oproj.row_mask_in_kernel_enabled():
            oproj.register_masked_op()
    from sglang.srt.distributed.parallel_state import get_tp_group
    from sglang_tpu import twoshot_all_reduce

    # TP rank = global rank = mesh position (checked; the ring assumes it).
    twoshot_all_reduce._mesh_rank(WORLD)
    twoshot_all_reduce._ensure_rank_tensors()
    group = get_tp_group().cpu_group
    extra = 0
    for layer_id in range(stop):
        extra += build_layer_copies(
            inner.layers[layer_id].self_attn,
            lambda t: _gather_shards(t, group, on_cpu=True),
        )
    _COLLECTIVES.append(_build_collectives())
    _PLAN.append(Plan(weakref.ref(inner), stop, extra))
    logger.info(
        "[dsv41] site=%s used=True rows=%d local_rows=%d layers=0-%d "
        "extra_weight_bytes=%d (%.2f GiB per rank)",
        SITE,
        ROWS,
        ROWS // WORLD,
        stop - 1,
        extra,
        extra / 2**30,
    )
    return result


def hook_specs() -> list:
    """Only with SGLANG_TPU_DSV41_L2_SP_PREFILL=1; otherwise nothing is registered
    and the server boots unchanged."""
    from sglang.srt.plugins.hook_registry import HookType

    if not enabled():
        return []
    specs = [
        (
            "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights",
            prepare,
            HookType.AFTER,
        ),
        (
            "sglang.srt.models.deepseek_v4.DeepseekV4Model"
            "._forward_layers_hc_pre_from_prev",
            forward_layers,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.deepseek_v4_platform_stage.NonCudaDecoderMixin"
            ".forward_hc_pre_from_prev",
            forward_layer,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.deepseek_v4.MQALayer.forward",
            attention_forward,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.deepseek_v4_platform_stage.NonCudaDecoderMixin"
            "._run_moe_ffn_dp_sync",
            moe_forward,
            HookType.AROUND,
        ),
    ]
    if local_router_enabled():
        specs.append(
            (
                "sglang.srt.models.deepseek_v2.DeepseekV2MoE.forward_normal",
                moe_forward_normal,
                HookType.AROUND,
            )
        )
    if local_engram_enabled():
        specs.append(
            (
                "sglang.srt.layers.engram.Engram.forward",
                engram_forward,
                HookType.AROUND,
            )
        )
    return specs
