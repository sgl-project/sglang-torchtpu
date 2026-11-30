# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1's DSA indexer inside the decode megakernel's MLA layers.

Per MLA layer, before the DCP attention:

1. Projections. DCP member ``d`` computes index heads ``d * per .. (d + 1) *
   per - 1`` (``per = 32 / group``: one head over DCP32; ``d_wqb`` is
   head-sharded and ranks load their weights by mesh position) of every row's
   query from the normalized q-latent, and with them its share of the rows'
   new index keys (``wk``: dims ``d * 128 / group ..``, ``d_wks``,
   ``key_weight``) in its own lanes of a ``[B, 128]`` slab, into slot ``d`` of
   every peer (remote copies, as the DCP query gather). The slabs' sum over
   the group is every row's whole key, then the key LayerNorm. Every rank
   computes the head gates (``weights_proj``, transposed: ``d_wpt``,
   ``gate_weight``). Rounding follows sglang's native indexer: BF16 linear outputs,
   ``bf16(LN(bf16 key))``, gate ``bf16(bf16(g) * bf16(32^-0.5))``, query
   heads FP8 at their UE8M0 scales, ``w = gate * 2^e_q * 128^-0.5``
   (``sglang_tpu/k3_megakernel/kernel/stages/dsa.py``).
2. Selection (``dsa_dcp.IndexSelect``): each rank scores its own index pages
   and the ranks agree on every row's top-k threshold.
3. The rows' new key records go out with the layer's latents (``records``,
   committed after the step by ``dsa_dcp.commit_index_rows``), and the DCP
   attention takes the selection (``mla_dcp.DcpSelection``).
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.k3_programs.kimi_k3.kernels import dsa_dcp, mla_dcp

HEADS = 32
DIM = 128
Q_LORA = 1536
FAMILIES = ("d_wqb", "d_wks", "d_wpt", "d_knorm")
WEIGHT_SCALE = DIM**-0.5  # the indexer's softmax scale on the head weights
# torch multiplies a BF16 tensor by a Python float in BF16: gate * bf16(32^-0.5).
HEAD_GATE_SCALE = float(np.float32(ml_dtypes.bfloat16(HEADS**-0.5)))
FP8_MAX = 448.0
CHUNK = 512  # rows of a streamed weight chunk (wq_b's contraction rows, d_wks / d_wpt blocks)


def ring(batch: int = 1) -> int:
    """Chunk slots of the weight stream: ``KernelConfig.dsa_weight_ring`` up to 8
    rows, else 3 (the wider verifies' decode VMEM is full)."""
    from sglang_tpu.k3_programs.kimi_k3.config import active

    config = active()
    if config is None or batch > 8:
        return 3
    return max(2, config.dsa_weight_ring)


LANES = dsa_dcp.LANES
RECORD_SHAPE = (2, LANES)  # key bytes | UE8M0 byte in lane 0 (int32 lanes)


def _bf16(x):
    return x.astype(jnp.bfloat16).astype(jnp.float32)


def key_block(group: int) -> int:
    """Rows of a DCP member's ``d_wks`` block per 128 hidden lanes: its
    ``128 / group`` key dims, padded to a power of two from 16 (whole BF16
    tiles, whole blocks a chunk)."""
    block = 16
    while block < DIM // group:
        block *= 2
    return block


def _blocked(w):
    """``W [rows, H]`` -> ``[c * rows + k, l] = W[k, c * 128 + l]`` (hidden
    block ``c``) in whole ``CHUNK``-row chunks of BF16."""
    rows, hidden = w.shape
    blocks = w.reshape(rows, hidden // DIM, DIM).transpose(1, 0, 2).reshape(-1, DIM)
    out = np.zeros((-(-blocks.shape[0] // CHUNK) * CHUNK, DIM), ml_dtypes.bfloat16)
    out[: blocks.shape[0]] = blocks.astype(ml_dtypes.bfloat16)
    return out


def key_weight(wk, member: int, group: int) -> np.ndarray:
    """DCP member ``member``'s ``d_wks`` (one layer): its ``128 / group``
    columns of ``wk`` ``[H, 128]`` as the rows of a ``key_block`` block."""
    dims = DIM // group
    w = np.zeros((key_block(group), wk.shape[0]), np.float32)
    w[:dims] = np.asarray(wk, np.float32)[:, member * dims : (member + 1) * dims].T
    return _blocked(w)


def gate_weight(wproj) -> np.ndarray:
    """``d_wpt`` (one layer, every rank): ``weights_proj`` ``[H, >= 32]``
    (columns: heads) as 32 rows a hidden block."""
    return _blocked(np.asarray(wproj, np.float32)[:, :HEADS].T)


def _halving_sum(v):
    """Sum over the last axis by halving (XLA's lane-reduction order)."""
    n = v.shape[-1]
    while n > 1:
        n //= 2
        v = v[:, :n] + v[:, n : 2 * n]
    return v


def layer_norm(x, weight, bias, eps):
    """torch_tpu's F.layer_norm in f32 (``var = E[x^2] - mean^2``, halving sums)."""
    inv_n = 1.0 / x.shape[-1]
    mean = _halving_sum(x) * inv_n
    var = _halving_sum(x * x) * inv_n - mean * mean
    return (x - mean) * jax.lax.rsqrt(var + eps) * weight + bias


def ue8m0_exponent(abs_max):
    """The UE8M0 scale exponent of an f32 abs max (``quantize_fp8_ue8m0``)."""
    bits = jax.lax.bitcast_convert_type(abs_max, jnp.int32)
    biased = bits >> 23
    exp = biased - (127 + 8) + ((bits & 0x7FFFFF) > 0x600000).astype(jnp.int32)
    exp = jnp.where(biased == 0, jnp.where(bits == 0, 0, -126), exp)
    return jnp.clip(exp, -126, 127)


def _pow2(exp):
    return jax.lax.bitcast_convert_type((exp + 127) << 23, jnp.float32)


def quantize(x):
    """f32 ``[R, 128]`` -> (fp8 values as f32, exponent i32 ``[R, 1]``)."""
    exp = ue8m0_exponent(jnp.max(jnp.abs(x), axis=1, keepdims=True))
    values = jnp.clip(x * _pow2(-exp), -FP8_MAX, FP8_MAX).astype(jnp.float8_e4m3fn)
    return values, exp


# ------------------------------------------------------------------ scratch
PERSISTENT_NAMES = (
    "dsa query gather",
    "dsa query gather semaphores",
    "dsa count exchange",
    "dsa count exchange semaphores",
)


def persistent_scratch(batch, group=32):
    """Buffers peers' remote copies land in (live for the whole kernel). One
    query-gather buffer suffices: a rank reads its gathered queries before
    its first count exchange, and no peer sends the next layer's queries
    before that exchange completes."""
    return (
        # Per member: its query heads | key slab.
        pltpu.VMEM((group, batch, DIM * (HEADS // group) + LANES), jnp.bfloat16),
        pltpu.SemaphoreType.DMA((2,)),
        pltpu.VMEM((2, group, dsa_dcp.COUNT_ROWS, LANES), jnp.int32),
        pltpu.SemaphoreType.DMA((2, 2)),
    )


def scoped_scratch(
    batch,
    *,
    hidden,
    index_block_shape,
    key_rows,
    page_tokens,
    sequence_rows=1,
    page_plan=None,
):
    """The MLA region's indexer scratch: ``{name: spec}`` (``bind`` order).
    ``page_plan``: the DCP attention's ``mla_dcp.page_plan`` (span, buffers)."""
    select = dsa_dcp.select_scratch(
        batch, index_block_shape, key_rows, sequence_rows=sequence_rows
    )
    for name in ("exchange", "exchange_sems"):
        select.pop(name)
    key_buf, key_sems = mla_dcp.selection_scratch(
        batch,
        page_tokens=page_tokens,
        sequence_rows=sequence_rows,
        cache_dtype=jnp.float8_e4m3fn,
        **(page_plan or {}),
    )
    if hidden % CHUNK:
        raise ValueError(f"hidden size {hidden} is not a multiple of {CHUNK}")
    return {
        "weight_ring": pltpu.VMEM(
            (ring(batch), CHUNK, DIM), jnp.bfloat16
        ),  # wq_b, then wk / weights_proj chunks
        "ring_sems": pltpu.SemaphoreType.DMA((ring(batch),)),
        "knorm": pltpu.VMEM((2, DIM), jnp.bfloat16),
        "knorm_sem": pltpu.SemaphoreType.DMA((1,)),
        "q8": pltpu.VMEM((batch, HEADS, DIM), jnp.float8_e4m3fn),
        "w_t": pltpu.VMEM((HEADS, LANES), jnp.float32),
        "new_k8": pltpu.VMEM((batch, DIM), jnp.float32),
        "new_exp": pltpu.SMEM((batch,), jnp.int32),
        "records": pltpu.VMEM((batch, *RECORD_SHAPE), jnp.int32),
        "record_sem": pltpu.SemaphoreType.DMA((1,)),
        "tau": pltpu.SMEM((batch,), jnp.int32),
        "p_tie": pltpu.SMEM((batch,), jnp.int32),
        "own": pltpu.SMEM((batch,), jnp.int32),
        "attend_keys": key_buf,
        "attend_key_sems": key_sems,
        # Attention steps holding a selected token (row-major, ``key_rows / step rows`` a row).
        "active": pltpu.SMEM((batch * (key_rows // key_buf.shape[2]),), jnp.int32),
        **select,
    }


@dataclasses.dataclass
class DecodeIndexer:
    """One MLA layer's indexer (see the module docstring).

    ``weights`` maps each of ``FAMILIES`` to this layer's HBM weight ref;
    ``pools`` are the 24 index-key pools (picked by the traced ``layer``);
    ``keys`` the HBM keys scratch ``[B, key_rows, 128]`` int32 and
    ``records_out`` the HBM record handoff ``[B, 24, 2, 128]`` int32 (kernel
    outputs); ``persistent`` / ``scoped`` the scratch above. ``centres``
    (``KernelConfig.dsa_seeded_window``): SMEM ``(in, out)`` refs of the
    rows' window centres, MLA layer ``m``'s row ``b`` at ``m * B + b`` (at
    ``b * 24 + m`` under ``KernelConfig.dsa_centres_slot_slice``)."""

    weights: dict
    pools: tuple
    layer: Any
    keys: Any
    records_out: Any
    persistent: tuple
    scoped: dict
    topk: int = 2048
    eps: float = 1e-5
    sequence_rows: int = 1
    centres: tuple | None = None

    def _plan(self):
        """The weight stream: ``(family, row chunk, head)`` in consumption
        order (wq_b's ``[CHUNK, 128]`` blocks head by head, then d_wks's and
        d_wpt's chunks)."""
        q_lora, width = self.weights["d_wqb"].shape
        return [
            ("d_wqb", c, h) for h in range(width // DIM) for c in range(q_lora // CHUNK)
        ] + [
            (name, c, 0)
            for name in ("d_wks", "d_wpt")
            for c in range(self.weights[name].shape[0] // CHUNK)
        ]

    def _stream(self, index):
        name, chunk, head = self._plan()[index]
        slot = index % self.scoped["weight_ring"].shape[0]
        return pltpu.make_async_copy(
            self.weights[name].at[pl.ds(chunk * CHUNK, CHUNK), pl.ds(head * DIM, DIM)],
            self.scoped["weight_ring"].at[slot],
            self.scoped["ring_sems"].at[slot],
        )

    def _knorm(self):
        return pltpu.make_async_copy(
            self.weights["d_knorm"],
            self.scoped["knorm"],
            self.scoped["knorm_sem"].at[0],
        )

    def start(self):
        """Start the layer's indexer weight copies (as early as possible):
        the key norm and the stream's first ``ring - 1`` chunks."""
        self._knorm().start()
        for index in range(
            min(self.scoped["weight_ring"].shape[0] - 1, len(self._plan()))
        ):
            self._stream(index).start()

    def _take(self, index):
        """Chunk ``index`` of the stream (its slot's value), the next refill started."""
        slots = self.scoped["weight_ring"].shape[0]
        if index + slots - 1 < len(self._plan()):
            self._stream(index + slots - 1).start()
        self._stream(index).wait()
        return self.scoped["weight_ring"][index % slots]

    def _query(self, query_latent):
        """``query_latent @ wq_b`` (this rank's index heads, f32 ``[B, 128 per]``)."""
        q_lora, width = self.weights["d_wqb"].shape
        chunks, heads = q_lora // CHUNK, []
        for h in range(width // DIM):
            q = None
            for c in range(chunks):
                part = jnp.dot(
                    query_latent[:, c * CHUNK : (c + 1) * CHUNK],
                    self._take(h * chunks + c),
                    preferred_element_type=jnp.float32,
                )
                q = part if q is None else q + part
            heads.append(q)
        return heads[0] if len(heads) == 1 else jnp.concatenate(heads, axis=1)

    def _blocked_product(self, x, first, block, transposed=False):
        """``x @ W^T`` (f32 ``[B, block]``; ``transposed``: ``W x^T``, ``[block,
        B]``) for a blocked weight (``_blocked``) whose chunks start at stream
        index ``first``: one ``128``-deep product per hidden block."""
        per_chunk = CHUNK // block
        rows = x.shape[0]
        if transposed and rows == 1:
            # Mosaic lowers ``W x^T`` with one row of x as a broadcast that fails
            # verification (bf16 operand, f32 result): use eight rows, keep the first.
            x = jnp.concatenate([x, jnp.zeros((7, x.shape[1]), x.dtype)], axis=0)
        out = chunk = None
        for c in range(x.shape[1] // DIM):
            if c % per_chunk == 0:
                chunk = self._take(first + c // per_chunk)  # [CHUNK, 128]
            w = chunk[
                (c % per_chunk) * block : (c % per_chunk + 1) * block
            ]  # [block, 128]
            xc = x[:, c * DIM : (c + 1) * DIM]
            lhs, rhs = (w, xc) if transposed else (xc, w)
            p = jax.lax.dot_general(
                lhs, rhs, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            )
            out = p if out is None else out + p
        return out[:, :rows] if transposed else out

    def _key_part(self, x, block):
        """This member's key dims ``x @ wk[:, dims]`` (f32 ``[B, block]``),
        streamed after wq_b."""
        q_lora, width = self.weights["d_wqb"].shape
        return self._blocked_product(x, q_lora // CHUNK * (width // DIM), block)

    def _gate(self, x):
        """Every head gate transposed, ``(x @ weights_proj)^T`` (f32 ``[32,
        B]``), streamed after d_wks (while the gather is in flight)."""
        q_lora, width = self.weights["d_wqb"].shape
        first = (
            q_lora // CHUNK * (width // DIM) + self.weights["d_wks"].shape[0] // CHUNK
        )
        return self._blocked_product(x, first, HEADS, transposed=True)

    def _index_select(self, cache, position_ref, batch, owner, member, base):
        """The layer's ``dsa_dcp.IndexSelect`` over the scoped scratch."""
        s = self.scoped
        _, _, exchange, exchange_sems = self.persistent
        refs = {
            name: s[name]
            for name in dsa_dcp.select_scratch(1, (33, 4, 128), 8)
            if name in s
        }
        refs.update(
            exchange=exchange,
            exchange_sems=exchange_sems,
            keys=self.keys,
            tau=s["tau"],
            p_tie=s["p_tie"],
            own=s["own"],
        )
        return dsa_dcp.IndexSelect(
            pools=self.pools,
            layer=self.layer,
            table_ref=cache.table_ref,
            pages=cache.pages,
            page_tokens=cache.page_tokens,
            group=cache.group,
            owner=owner,
            member=member,
            base=base,
            position_ref=position_ref,
            new_exp_ref=s["new_exp"],
            batch=batch,
            topk=self.topk,
            refs=refs,
            sequence_rows=self.sequence_rows,
            global_pages=cache.global_pages,
            table_row=cache.table_row,
            centres=(
                None
                if self.centres is None
                # KernelConfig.dsa_centres_slot_slice: row-major (b L + m).
                else (*self.centres, self.layer, self.centres[0].shape[0] // batch)
                if dsa_dcp.centres_slot_slice(batch, self.sequence_rows)
                else (*self.centres, self.layer * batch)
            ),
        )

    def dense_attention(self, cache, position_ref, batch):
        """Whether the selection will mark every attention step of every row
        (``dsa_dcp`` step activity: no row has more than
        ``ACTIVITY_MIN_STEPS`` local steps), from the positions alone -- the
        same counts as ``IndexSelect.plan``."""
        group, T = cache.group, cache.page_tokens
        member = jax.lax.axis_index("tp") % group
        owner = member if cache.owner is None else cache.owner
        subpages = T // dsa_dcp.INDEX_SUBPAGE_TOKENS
        span_rows = self.scoped["attend_keys"].shape[2]
        longest = jnp.int32(0)
        for b in range(batch):
            needed = (position_ref[b] + 1 + T - 1) // T
            count = jnp.maximum(needed - owner + group - 1, 0) // group
            longest = jnp.maximum(longest, count)
        return (
            longest * subpages + span_rows - 1
        ) // span_rows <= dsa_dcp.ACTIVITY_MIN_STEPS

    def selection(
        self,
        cache,
        position_ref,
        hidden,
        query_latent,
        parity,
        after_gather=None,
        in_exchange=None,
        keys_ready=None,
        during_gather=None,
        during_score=None,
    ) -> mla_dcp.DcpSelection:
        """``hidden`` [B, hidden] and ``query_latent`` [B, 1536] (normalized,
        BF16) values; ``cache`` the layer's ``mla_dcp.DcpCache``.
        PROTOTYPE ``after_gather``: runs once the index query gather has
        landed (e.g. the attention's own query gather, under the scoring).
        ``in_exchange``: runs in the selection's second exchange round
        (``dsa_dcp.IndexSelect.select``), e.g. the attention's prologue;
        ``keys_ready(selection)``: once the keys scratch is complete, before
        the thresholds and the step activity, e.g. the first key copies.
        ``during_gather`` (KernelConfig.dsa_gather_overlap): runs while the
        index query gather is in flight, after the early plan's page copies
        and before the head gates (e.g. the MLA projections the indexer does
        not read). ``during_score`` ``(k, fn)``: ``fn()`` once, at scoring
        step ``k`` (``IndexSelect.score``'s ``during``)."""
        with dsa_dcp._scope("d_indexer"):
            return self._selection(
                cache,
                position_ref,
                hidden,
                query_latent,
                parity,
                after_gather,
                in_exchange,
                keys_ready,
                during_gather,
                during_score,
            )

    def _selection(
        self,
        cache,
        position_ref,
        hidden,
        query_latent,
        parity,
        after_gather=None,
        in_exchange=None,
        keys_ready=None,
        during_gather=None,
        during_score=None,
    ) -> mla_dcp.DcpSelection:
        s, batch = self.scoped, hidden.shape[0]
        group = cache.group
        per = HEADS // group
        if HEADS % group or self.weights["d_wqb"].shape[1] != DIM * per:
            raise ValueError(f"a DCP{group} rank computes {HEADS // group} index heads")
        rank = jax.lax.axis_index("tp")
        member = rank % group
        base = rank - member
        owner = member if cache.owner is None else cache.owner
        gather, gather_sems = self.persistent[:2]

        # 1. This rank's index heads, key dims and gate heads of every row, out to
        # every peer's slot (the key / gate parts each in their own slab lanes).
        q_own = self._query(query_latent.astype(jnp.bfloat16)).astype(
            jnp.bfloat16
        )  # [B, 128 per]
        self._knorm().wait()
        x = hidden.astype(jnp.bfloat16)
        dims, block = DIM // group, key_block(group)
        part = self._key_part(x, block).astype(
            jnp.bfloat16
        )  # [B, block] BF16 linear outputs
        k = jax.lax.broadcasted_iota(jnp.int32, (block, LANES), 0)
        lane_of = jax.lax.broadcasted_iota(jnp.int32, (block, LANES), 1)
        place = ((k < dims) & (lane_of == member * dims + k)).astype(jnp.bfloat16)
        slab = jnp.dot(part, place, preferred_element_type=jnp.float32).astype(
            jnp.bfloat16
        )  # exact: one term
        gather[member] = jnp.concatenate([q_own, slab], axis=1)
        for peer in range(group):

            @pl.when(peer != member)
            def send(peer=peer):
                pltpu.make_async_remote_copy(
                    gather.at[member],
                    gather.at[member],
                    gather_sems.at[0],
                    gather_sems.at[1],
                    device_id=(base + peer,),
                    device_id_type=pl.DeviceIdType.MESH,
                ).start()

        # 2. The head gates while the gather is in flight (KernelConfig.
        # dsa_early_plan: also the selection's plan and its first index-page
        # copies; then ``during_gather``); the rows' new keys (records): the
        # slabs' sum.
        early, select = dsa_dcp.early_plan(), None
        if early:
            select = self._index_select(cache, position_ref, batch, owner, member, base)
            select.plan()
            select.start_pages()
        if during_gather is not None:
            during_gather()
        gate_t = self._gate(x)
        others = gather.at[pl.ds(0, group - 1)]
        pltpu.make_async_copy(others, others, gather_sems.at[0]).wait()
        pltpu.make_async_copy(others, others, gather_sems.at[1]).wait()
        if after_gather is not None:
            after_gather()
        heads_width = DIM * per
        key_raw = jnp.sum(
            gather[:, :, heads_width : heads_width + LANES].astype(jnp.float32), axis=0
        )  # [B, 128]
        norm = s["knorm"][...].astype(jnp.float32)
        key = _bf16(layer_norm(key_raw, norm[0:1], norm[1:2], self.eps))
        values, exp = quantize(key)
        s["new_k8"][...] = values.astype(jnp.float32)
        lane = jax.lax.broadcasted_iota(jnp.int32, (batch, LANES), 1)
        key_bytes = jax.lax.bitcast_convert_type(values, jnp.uint8).astype(jnp.int32)
        s["records"][:, 0, :] = key_bytes
        s["records"][:, 1, :] = jnp.where(lane == 0, exp + 127, 0)
        row = jax.lax.broadcasted_iota(jnp.int32, exp.shape, 0)
        for b in range(batch):
            s["new_exp"][b] = jnp.sum(jnp.where(row == b, exp + 127, 0))
        gate_t = _bf16(_bf16(gate_t) * HEAD_GATE_SCALE)  # [32 heads, B]
        if batch < LANES:
            gate_t = jnp.concatenate(
                [gate_t, jnp.zeros((HEADS, LANES - batch), jnp.float32)], axis=1
            )
        record_copy = pltpu.make_async_copy(
            s["records"], self.records_out.at[:, self.layer], s["record_sem"].at[0]
        )
        record_copy.start()

        # 3. Every row's 32 query heads: FP8 at their scales; the head weights.
        head_lane = jax.lax.broadcasted_iota(jnp.int32, (HEADS, LANES), 1)
        w_t = jnp.zeros((HEADS, LANES), jnp.float32)
        for b in range(batch):
            heads = (
                gather[:, pl.ds(b, 1), 0:heads_width]
                .reshape(HEADS, DIM)
                .astype(jnp.float32)
            )  # head d per + h
            q8, q_exp = quantize(heads)
            s["q8"][b] = q8
            column = jnp.sum(
                jnp.where(head_lane == b, gate_t, 0.0), axis=1, keepdims=True
            )  # [32, 1]
            w_t = jnp.where(head_lane == b, column * _pow2(q_exp) * WEIGHT_SCALE, w_t)
        s["w_t"][...] = w_t

        # 4. The selection.
        if select is None:
            select = self._index_select(cache, position_ref, batch, owner, member, base)

        def query(row):  # [32, 128] FP8 query heads of a row (traced or not)
            return s["q8"][row]

        S = self.sequence_rows
        if not early:
            select.plan()
        select.in_flight(query, s["w_t"], s["new_k8"])
        select.score(
            query,
            s["w_t"],
            lambda first: s["q8"][pl.ds(first, S)].reshape(S * HEADS, DIM),
            pages_started=early,
            during=during_score,
        )
        span_rows = s["attend_keys"].shape[2]
        steps = self.keys.shape[1] // span_rows
        selection = mla_dcp.DcpSelection(
            self.keys,
            s["tau"],
            s["p_tie"],
            s["own"],
            s["attend_keys"],
            s["attend_key_sems"],
            active=s["active"],
            steps=steps,
        )
        # KernelConfig.dsa_exchange_fill: the dense regime's step activity
        # (no threshold needed) in the first count exchange's wait.
        filled = dsa_dcp.exchange_fill()
        select.select(
            in_exchange,
            None if keys_ready is None else lambda: keys_ready(selection),
            fill=(lambda: select.dense_activity(span_rows, s["active"], steps))
            if filled
            else None,
        )
        select.step_activity(
            span_rows, s["active"], steps, part="scan" if filled else "all"
        )
        record_copy.wait()
        return selection


for _name, _method in (
    ("d5_query", "_query"),
    ("d5_key", "_key_part"),
    ("d5_gate", "_gate"),
):
    setattr(
        DecodeIndexer, _method, dsa_dcp._scoped(_name, getattr(DecodeIndexer, _method))
    )
