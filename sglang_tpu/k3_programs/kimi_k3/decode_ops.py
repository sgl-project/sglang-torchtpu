# Adapted from vllm-project/vllm-torchtpu (Apache-2.0), commit c78529c; modified.
# Source: src/vllm_torchtpu/megakernel/kimi_k3/decode_ops.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3 decode's device side: the weights, the KDA state slots and the
step ops over vLLM's unified pools.

:class:`DecodeOps` holds this rank's decoder weights and KDA slots and builds
the ops a decode step runs: the plain step per compiled batch size (powers of
two up to ``max_num_seqs``; a step pads to the next), the single-request
DSpark verify and the batched verify. :class:`Control` is the layout of the
replicated control vector those ops read and return updated. Which op a step
runs, and the requests' state between steps, are :class:`KimiDecoder`'s
(``decode``).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import torch
from jax.sharding import PartitionSpec as P

from sglang_tpu.k3_programs._support.logger import init_logger
from sglang_tpu.k3_programs.bridge import (
    hbm,
    kernel_mesh,
    materialize,
    register_op,
    report_load_stats,
    stream_to_device,
)
from sglang_tpu.k3_programs.kimi_k3 import config as kernel_config
from sglang_tpu.k3_programs.kimi_k3.layout import CONV_HEAD_ROWS, NUM_LAYERS
from sglang_tpu.k3_programs.kimi_k3.pools import (
    KDA_LAYERS,
    group_slots,
)
from sglang_tpu.k3_programs.kimi_k3.program import TP_SIZE, VOCAB, kernel_modules

logger = init_logger(__name__)

AXIS = "tp"


# Plain decode batches: the powers of two (B24/B48 compile but take the
# kernels' generic paths, slower than B32/B64 on hardware: 31.0 vs 23.5 ms,
# 85.4 vs 38.1 ms at 131k).
PLAIN_BATCHES = (1, 2, 4, 8, 16, 32, 64, 128)


def decode_batch_sizes(max_num_seqs: int) -> tuple[int, ...]:
    """The plain batches below ``--max-num-seqs``, and the first holding it
    (past eight rows the attention runs 8-row chunks: a batch of 12 or 20
    does not compile, so such a limit pads to 16 or 24)."""
    plain = sorted(
        set(PLAIN_BATCHES)
        | {int(b) for b in kernel_config.active().extra_plain_batches}
    )
    top = next((b for b in plain if b >= max_num_seqs), max_num_seqs)
    return tuple(sorted({b for b in plain if b < max_num_seqs} | {top}))


# Attention DP's compiled plain-decode batches (DP row ownership).
DP_BATCH_SIZES = (2, 4, 8, 16, 32, 64, 96, 128)


def dp_batch_sizes(requested: tuple[int, ...], attention_dp: int) -> tuple[int, ...]:
    """Attention DP's compiled sizes for ``requested`` batches: the
    ``DP_BATCH_SIZES`` (B128 with DP2 only) from the one holding the smallest
    requested batch to the one holding the largest; a step pads to the next."""
    sizes = tuple(b for b in DP_BATCH_SIZES if b <= 96 or attention_dp == 2)
    first = sum(b < min(requested) for b in sizes)
    last = sum(b < max(requested) for b in sizes)
    return sizes[first : last + 1]


def dp_row_owners(batch_size: int) -> int:
    """Attention DP's local row owners: the four rank pairs, or at B2 and B4
    (one or two rows per DP group) one: every rank holds every row."""
    return 1 if batch_size <= 4 else 4


def dp_group_rows(batch_size: int, attention_dp: int) -> np.ndarray:
    """The batch row of each DP group row, group-major: group ``g``'s row
    ``q`` (``g G + q``) is batch row ``p B / O + g r + j`` for ``q = p r + j``
    (``O`` local row owners, ``dp_row_owners``; ``r = B / (O dp)``)."""
    owners = dp_row_owners(batch_size)
    per = batch_size // attention_dp // owners
    q = np.arange(batch_size // attention_dp)
    return np.concatenate(
        [
            q // per * (batch_size // owners) + group * per + q % per
            for group in range(attention_dp)
        ]
    ).astype(np.int32)


def decode_options(batch_size: int) -> dict:
    """The kernel's tuned decode recipe for ``batch_size`` rows: from B8,
    rows are token-scattered over sequence-parallel owners with the routed
    reduce-scatter (attention DP's B2 and B4 too, to one owner, without the
    routed reduce-scatter); the MLA cache tile is the whole batch up to B8, 4
    below B32, 2 from B32."""
    dp = kernel_config.active().attention_dp
    scatter = dp > 1 or batch_size in (8, 12, 16, 20, 24, 28, 32, 48, 64, 80, 96, 128)
    tile = (
        batch_size
        if batch_size <= 8
        else 2
        if batch_size >= 32
        else math.gcd(4, batch_size)
    )
    owners = dp_row_owners(batch_size)
    attention_dp = (
        {
            "attention_dp": dp,
            "attention_dp_ownership": True,
            "attention_state_pipeline": True,
            "dp_moe_gather": "split",
            **({"sequence_parallel_size": owners} if owners != 4 else {}),
        }
        if dp > 1
        else {}
    )
    return {
        **attention_dp,
        "gate_first_kda_projection": True,
        "residual_reduction_order": "relaxed",
        "mla_cache_batch_tile_size": min(tile, batch_size),
        "alias_expert_scales": batch_size >= 6,
        "attention_token_scatter": scatter,
        "moe_token_scatter_output": scatter,
        "moe_routed_reduce_scatter": batch_size
        in (6, 8, 12, 16, 20, 24, 28, 32, 48, 64, 80, 96, 128),
        "sequence_parallel_pre_attention": scatter,
    }


class DecodeOps:
    """Decoder weights, KDA slots and the step ops over vLLM's unified pools.

    ``slots`` are the KDA state slots ``[conv, recurrent]``; MLA layer ``m``'s
    latent pages are in ``unified_pools[pool_map[m]]`` (blocks per
    ``layout.cache_layout()``), block-table entry ``j`` holding each rank's
    page of logical block ``j``. Plain decode donates pools and slots. A
    verifier donates the pools but keeps the input state banks alive until the
    post-acceptance commit donates and re-adopts them.
    """

    VERIFY_ROWS = 8  # speculative verify: the anchor and 7 drafts of one sequence

    def __init__(
        self,
        presharded: Path,
        num_slots: int,
        batch_sizes: tuple[int, ...] = (1,),
        mamba_ssm_cache_dtype: str = "auto",
    ) -> None:
        from sglang_tpu.k3_programs.kimi_k3.program import recurrent_state_dtype

        self.recurrent_dtype = getattr(
            torch, recurrent_state_dtype(mamba_ssm_cache_dtype)
        )
        self.presharded = Path(presharded)
        (self.paged, self.rank_loader) = kernel_modules("paged", "rank_loader")
        self.mesh, self.rank = kernel_mesh(AXIS, TP_SIZE)
        self.attention_dp = kernel_config.active().attention_dp
        if self.attention_dp > 1:
            batch_sizes = dp_batch_sizes(batch_sizes, self.attention_dp)
        self.batch_sizes = tuple(sorted(batch_sizes))
        self.num_slots = num_slots
        self.weights: dict[str, torch.Tensor] = {}
        self.names: tuple[str, ...] = ()
        self.slots: list[torch.Tensor] = []
        self.unified_pools: list[torch.Tensor] = []  # bound by use_unified_pools
        self.dsa_pools = 0  # Kimi-K3.1: the index-key pools ending unified_pools
        # Kimi-K3.1, KernelConfig.dsa_seeded_window: the selection's window
        # centres [1, slots, 24, VERIFY_ROWS] int32 (paged.decode_paged), an
        # operand and output of every step op after the pools.
        self.dsa_centres: torch.Tensor | None = None
        self.pool_map: tuple[int, ...] | None = None  # MLA layer -> unified pool index
        # Mesh position -> page owner (vLLM TP rank).
        self.owner_table: tuple[int, ...] | None = None
        self._ops: dict[Any, Any] = {}  # the step ops (over the bound pools)
        self._shared: dict[Any, Any] = {}  # cached_op's

    def cached_op(self, key: Any, build: Callable[[], Any]) -> Any:
        """The op (or op-registering object) kept under ``key``, built with
        ``build()`` the first time. Torch op names are process-global -- a
        second registration replaces the first -- so decoders sharing these
        ops share their small ops too."""
        if key not in self._shared:
            self._shared[key] = build()
        return self._shared[key]

    def batch_for(self, rows: int) -> int:
        """The smallest compiled batch size holding ``rows`` rows."""
        for batch in self.batch_sizes:
            if batch >= rows:
                return batch
        raise ValueError(
            f"K3 decode: {rows} rows exceed the compiled batch sizes {self.batch_sizes}"
        )

    def load_weights(self) -> float:
        """Stream this rank's decoder weights to the device and allocate the
        KDA slots (once: decoders sharing these ops load them once)."""
        if self.weights:
            return 0.0
        presharded = self.presharded
        stats = stream_to_device(
            self.rank_loader.iter_decode_rank(
                presharded,
                self.rank,
                split_experts=True,
                attention_dp=self.attention_dp,
            ),
            lambda _group, name, tensor: self.weights.__setitem__(name, tensor),
        )
        if kernel_config.active().decode_embedding_replicated:
            self.weights["embedding_full"] = self._full_embedding()
        self.names = tuple(sorted(self.weights))
        materialize(self.weights[self.names[-1]])
        # Attention DP: bank entry s + k * n holds held shard k's heads of its
        # group's slot s (pools.group_slots).
        state_slots = group_slots(self.num_slots, self.attention_dp) * self.attention_dp
        conv = torch.zeros(
            (1, state_slots, KDA_LAYERS, 3, 3, CONV_HEAD_ROWS, 128),
            dtype=torch.bfloat16,
        ).to("tpu")
        recurrent = torch.zeros(
            (1, state_slots, KDA_LAYERS, 3, 128, 128), dtype=self.recurrent_dtype
        ).to("tpu")
        self.slots = [conv, recurrent]
        if self.rank == 0:
            logger.info(
                "K3 decode: rank 0 weights resident (%.1f GiB, %d families) "
                "in %.1f s from %s; "
                "HBM %s",
                stats["gib"],
                len(self.names),
                stats["wall"],
                presharded,
                hbm(self.rank),
            )
        report_load_stats("decode", self.rank, stats)
        return stats["wall"]

    def _full_embedding(self) -> torch.Tensor:
        """KernelConfig.decode_embedding_replicated: the whole embedding table
        ``[1, V, hidden]`` on every rank (family ``embedding_full``), gathered
        from the ranks' vocabulary shards in mesh order and resident before
        sglang sizes the pools from the HBM left. The gather moves the rows'
        bits as unsigned integers: a float collective may canonicalize NaNs
        (XLA:CPU's BF16 all-gather does)."""
        started = time.perf_counter()
        shard = self.weights.get("embedding")
        if shard is None or shard.ndim != 3 or shard.shape[1] * TP_SIZE != VOCAB:
            raise RuntimeError(
                "K3 decode: decode_embedding_replicated needs the vocabulary-sharded "
                f"embedding [1, {VOCAB // TP_SIZE}, hidden], not "
                f"{None if shard is None else tuple(shard.shape)}"
            )
        hidden, dtype = int(shard.shape[2]), str(shard.dtype)

        def body(rows):
            bits = jax.lax.bitcast_convert_type(
                rows[0], jnp.dtype(f"uint{8 * rows.dtype.itemsize}")
            )
            full = jax.lax.all_gather(bits, AXIS, tiled=True)
            return (jax.lax.bitcast_convert_type(full, rows.dtype)[None],)

        op = register_op(
            "pallas::k3_decode_embedding_full",
            self.mesh,
            body,
            (P(AXIS),),
            (P(AXIS),),
            export_key=repr(("decode_embedding_full", VOCAB, hidden, dtype, TP_SIZE)),
        )
        (full,) = op(shard)
        expected = (shard.shape[0], VOCAB, hidden)  # [1, ...]: this worker's copy
        if tuple(full.shape) != expected or full.dtype != shard.dtype:
            raise RuntimeError(
                f"K3 decode: the full embedding came out {tuple(full.shape)} {full.dtype}"
            )
        materialize(full)
        if self.rank == 0:
            logger.info(
                "K3 decode: rank 0 full embedding resident (%.2f GiB, %s) in %.1f s; "
                "HBM %s",
                full.nbytes / 2**30,
                dtype,
                time.perf_counter() - started,
                hbm(self.rank),
            )
        return full

    def use_unified_pools(
        self,
        pools: list[torch.Tensor],
        pool_map: list[int],
        owner_table: Sequence[int] | None = None,
        index_pools: Sequence[torch.Tensor] = (),
    ) -> None:
        """Decode from vLLM's unified-pool tensors: MLA layer ``m`` is in
        ``pools[pool_map[m]]``. ``owner_table[p]`` is the page-owner index
        of mesh position ``p`` (default: the mesh position): global page
        ``g`` is read and committed by the rank whose owner index is
        ``g % 32``. Kimi-K3.1: ``index_pools`` are the MLA layers' DSA
        index-key pools (rows aligned with the latent rows), read for the
        selection and committed with the latents."""
        if self._ops:
            raise RuntimeError(
                "K3 decode: bind the unified pools before building the step ops"
            )
        self.unified_pools, self.pool_map = (
            list(pools) + list(index_pools),
            tuple(int(i) for i in pool_map),
        )
        self.dsa_pools = len(index_pools)
        self.dsa_centres = None
        if self.dsa_pools and kernel_config.active().dsa_seeded_window:
            # Any centres give the same selections (only its exchange count
            # changes), so a slot's new request starts from its last one's.
            slots = group_slots(self.num_slots, self.attention_dp) * self.attention_dp
            self.dsa_centres = torch.zeros(
                (1, slots, self.dsa_pools, self.VERIFY_ROWS), dtype=torch.int32
            ).to("tpu")
        self.owner_table = (
            None if owner_table is None else tuple(int(i) for i in owner_table)
        )
        if self.attention_dp > 1 and self.owner_table is not None:
            group = TP_SIZE // self.attention_dp
            for start in range(0, TP_SIZE, group):
                held = {o % group for o in self.owner_table[start : start + group]}
                if len(held) != group:
                    raise RuntimeError(
                        "K3 decode: each DP group needs every DCP page owner "
                        f"once: {self.owner_table}"
                    )

    def _operands(self) -> tuple[torch.Tensor, ...]:
        return (
            *(self.weights[n] for n in self.names),
            *self.slots,
            *self.unified_pools,
            *self.centre_operands(),
        )

    def centre_operands(self) -> tuple[torch.Tensor, ...]:
        """The window centres operand (``dsa_centres``; none when off)."""
        return () if self.dsa_centres is None else (self.dsa_centres,)

    def _adopt(self, conv, recurrent, pools) -> None:
        self.slots = [conv, recurrent]
        if self.dsa_centres is not None:
            *pools, self.dsa_centres = pools
        for old, fresh in zip(self.unified_pools, pools, strict=True):
            if fresh is not old:
                old.set_(fresh)  # keep vLLM's and the connector's tensor identity

    def _step_outputs(self, outputs):
        """A step body's ``decode_paged`` result -> its pools tuple with the
        updated centres after them (as ``_adopt`` takes them)."""
        if self.dsa_centres is None:
            return outputs[:-1], tuple(outputs[-1])
        return outputs[:-2], (*outputs[-2], outputs[-1][None])

    def _build_plain(
        self, batch: int, control: Any, sub_base: int, sampled: bool, masked: bool
    ) -> Any:
        """The plain step for ``batch`` rows: the rows' tokens, positions and
        KDA state slots from the control (:class:`Control`), the decoder, the
        next tokens chosen in the op (greedy; with ``sampled`` rows with a
        temperature draw theirs), and the control advanced. With ``masked``
        the operand is the control and the rows' grammar bitmasks packed by
        :meth:`_build_mask_pack` (one operand: Torch ops take at most 64),
        and the op chooses among the allowed tokens (xgrammar's bitmask: bit
        ``j`` of word ``w`` is token ``32 * w + j``'s allowed-ness). Returns
        ``(tokens [batch, VERIFY_ROWS] (column 0; the rest -1), control,
        slots, pools)``."""
        key = ("owned", batch, control.key(), sub_base, sampled, masked)
        if key in self._ops:
            return self._ops[key]
        if batch not in self.batch_sizes:
            raise ValueError(
                f"K3 decode: batch {batch} is not among "
                f"the compiled sizes {self.batch_sizes}"
            )
        from sglang_tpu.k3_programs.kimi_k3 import sampling

        paged, names = self.paged, self.names
        count = len(names)
        options = decode_options(batch)
        pool_map, owner_table = self.pool_map, self.owner_table
        pools = len(self.unified_pools)
        centres = len(self.centre_operands())
        width = self.VERIFY_ROWS

        def body(*args):
            weights = {name: args[i][0] for i, name in enumerate(names)}
            conv, recurrent = args[count][0], args[count + 1][0]
            pool = args[count + 2 : count + 2 + pools]
            extra = {"dsa_centres": args[count + 2 + pools][0]} if centres else {}
            state = args[count + 2 + pools + centres]
            mask = None
            if masked:
                state, mask = (
                    state[: control.size],
                    state[control.size :].reshape(batch, -1),
                )
            slot, token, position, row, plan, tables = control.inputs(state, batch)
            state_slot = control.state_slot(slot, row)
            outputs = paged.decode_paged(
                weights,
                conv,
                recurrent,
                pool,
                token,
                position,
                tables,
                state_slot,
                batch_size=batch,
                layers=NUM_LAYERS,
                dcp_pool_map=pool_map,
                dcp_owner_table=owner_table,
                dsa_pools=self.dsa_pools,
                **extra,
                **options,
            )
            (logits, conv, recurrent), pool = self._step_outputs(outputs)
            if masked:
                logits = sampling.apply_grammar_mask(logits, mask)
            chosen = sampling.greedy(logits)
            if sampled:
                temperature, top_p, top_k, seed = control.sampling(plan)
                draws = sampling.sample_rows(
                    logits,
                    jnp.where(temperature > 0, temperature, 1.0),
                    top_p,
                    top_k,
                    seed,
                    position,
                )
                chosen = jnp.where(temperature > 0, draws, chosen)
            emitted = jnp.full((batch, width), -1, jnp.int32).at[:, 0].set(chosen)
            state = control.advance(state, batch, slot, chosen, position + 1, row)
            return (emitted, state, conv[None], recurrent[None], *pool)

        in_specs = (P(AXIS),) * (count + 2 + pools + centres) + (P(),)
        out_specs = (P(), P(), P(AXIS), P(AXIS)) + (P(AXIS),) * (pools + centres)
        name = (
            f"pallas::k3_decode_owned_b{batch}"
            f"{'_sampled' if sampled else ''}{'_masked' if masked else ''}"
        )
        export_key = repr(
            (
                "owned",
                batch,
                NUM_LAYERS,
                names,
                sorted(options.items()),
                pool_map,
                owner_table,
                control.key(),
                sub_base,
                sampled,
            )
            + (("masked",) if masked else ())
            + (("centres",) if centres else ())
        )
        self._ops[key] = register_op(
            name,
            self.mesh,
            body,
            in_specs,
            out_specs,
            donate_argnums=tuple(range(count, count + 2 + pools + centres)),
            export_key=export_key,
        )
        return self._ops[key]

    def compilation_calls(
        self,
        control: Any,
        sub_base: int,
        aux_layers: tuple[int, ...],
        spec_alone: bool,
        spec_shapes: tuple[tuple[int, int], ...],
        synthetic_rates=None,
        masked_ops: bool = False,
        draft: Any = None,
    ) -> list:
        """The configured primary decoder graphs, using shape-only operands.
        ``synthetic_rates``: the rates, or ``drafts -> rates`` (per draft
        width), the verify ops are built with. ``masked_ops``: also compile
        the grammar-masked plain steps (structured outputs; with DSpark, the
        steps where a structured request decodes). ``draft``
        (KernelConfig.draft_with_verify): the single verify compiles as
        :meth:`_build_verify_draft`'s op with this draft's single op."""
        from sglang_tpu.k3_programs.compilation import CompileCall

        operands = self._operands()
        calls = []

        def add(op, rows, size, sampled=False):
            calls.append(
                CompileCall(
                    op,
                    (*operands, torch.empty(size, dtype=torch.int32)),
                    self._compiler_options(rows),
                    priority=2 * rows + sampled,
                )
            )

        masked_variants = (False, True) if masked_ops else (False,)
        for masked in masked_variants:
            for sampled in (False, True):
                for batch in self.batch_sizes:
                    if masked:
                        words = VOCAB // 32
                        calls.append(
                            CompileCall(
                                self._build_mask_pack(control, batch),
                                (
                                    torch.empty(control.size, dtype=torch.int32),
                                    torch.empty((batch, words), dtype=torch.int32),
                                ),
                                {},
                                priority=0,
                            )
                        )
                    add(
                        self._build_plain(batch, control, sub_base, sampled, masked),
                        batch,
                        control.size + batch * (VOCAB // 32)
                        if masked
                        else control.size,
                        sampled,
                    )

        def add_verify(requests, rows_per, single=False):
            rows = requests * rows_per
            ids_size = (
                3 * rows + 1 + rows * control.pages
                if single
                else 4 * rows + requests * control.pages
            )
            calls.append(
                CompileCall(
                    self._build_verify_metadata(control, requests),
                    (
                        torch.empty(ids_size, dtype=torch.int32),
                        torch.empty(control.size, dtype=torch.int32),
                        torch.empty(requests, dtype=torch.int32),
                    ),
                    {},
                    priority=0,
                )
            )
            rates = (
                synthetic_rates(rows_per - 1)
                if callable(synthetic_rates)
                else synthetic_rates
            )
            op = (
                self._build_verify(aux_layers, control, rates)
                if single
                else self._build_verify_batched(
                    aux_layers, requests, rows_per, control, rates
                )
            )
            add(op, rows, ids_size + requests * (control.FIELDS + 1))

        if spec_alone and draft is not None:
            rows = self.VERIFY_ROWS
            rates = (
                synthetic_rates(rows - 1)
                if callable(synthetic_rates)
                else synthetic_rates
            )
            ids_size = 3 * rows + 1 + rows * control.pages
            calls.append(
                CompileCall(
                    self._build_verify_draft(draft, aux_layers, control, rates),
                    (
                        *self._verify_draft_operands(draft),
                        torch.empty((1, 128), dtype=torch.int32),  # previous
                        torch.empty(ids_size, dtype=torch.int32),
                        torch.empty(control.size, dtype=torch.int32),
                        torch.empty(1, dtype=torch.int32),  # the verify mode
                    ),
                    self._compiler_options(rows),
                    priority=2 * rows,
                )
            )
        elif spec_alone:
            add_verify(1, self.VERIFY_ROWS, single=True)
        for requests, spec_rows in spec_shapes:
            add_verify(requests, spec_rows)
        return calls

    @staticmethod
    def _compiler_options(rows: int) -> dict[str, str]:
        config = kernel_config.active()
        dp_rows = rows in (2, 4) and config.attention_dp > 1
        options = {}
        if (
            rows in (8, 16, 24, 32, 48, 64, 80, 96, 128) or dp_rows
        ) and config.decode_no_hlo_calls:
            options["xla_tpu_enable_deduplicated_calls"] = "DISABLED"
        if rows in (8, 16) and config.decode_tc_all_reduce:
            options["xla_tpu_enable_sparse_core_collective_offload_all_reduce"] = (
                "false"
            )
        if rows == 16 and config.decode_b16_overlay_table:
            options["xla_tpu_overlay_allocation_table_size"] = str(
                config.decode_b16_overlay_table
            )
        return options

    def _build_mask_pack(self, control: Any, batch: int) -> Any:
        """Keep the masked plain step within Torch's 64-operand limit: pack
        the control and the rows' grammar bitmasks into one operand (the
        verifier's metadata op does the same)."""
        key = ("mask_pack", control.key(), batch)
        if key in self._ops:
            return self._ops[key]

        def body(state, mask):
            return (jnp.concatenate((state, mask.reshape(-1))),)

        self._ops[key] = register_op(
            f"pallas::k3_mask_pack_{batch}",
            self.mesh,
            body,
            (P(), P()),
            (P(),),
            export_key=repr(key),
        )
        return self._ops[key]

    def plain_step(
        self,
        state: torch.Tensor,
        batch: int,
        control: Any,
        sub_base: int,
        sampled: bool,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run :meth:`_build_plain`; returns
        ``(tokens [batch, VERIFY_ROWS], state)``. ``mask``: the rows' grammar
        bitmasks ``[batch, VOCAB // 32]`` int32 (all-ones rows unconstrained)."""
        op = self._build_plain(batch, control, sub_base, sampled, mask is not None)
        if mask is not None:
            (state,) = self._build_mask_pack(control, batch)(state, mask)
        outputs = self._run(op, batch, *self._operands(), state)
        emitted, state, conv, recurrent, *pools = outputs
        self._adopt(conv, recurrent, pools)
        return emitted, state

    @staticmethod
    def _run(op: Any, rows: int, *args: Any) -> Any:
        """``op(*args)`` for a ``rows``-row step: at 8, 16, 32, 64, 96 and 128 rows
        (and attention DP's 2 and 4) with XLA's deduplicated calls off
        (``KernelConfig.decode_no_hlo_calls``)."""
        options = DecodeOps._compiler_options(rows)
        if options:
            from torch_tpu._internal.compiler_options import custom_compiler_options
            from torch_tpu._internal.sync import synchronize

            # Deduplicated calls prevent jumbo instruction overlays and split
            # the B8/B16/B32 expert loop. Capture this option when the lazy
            # graph is materialized, then restore the caller's compiler
            # configuration.
            with custom_compiler_options(options):
                outputs = op(*args)
                synchronize(list(outputs), wait=False)
            return outputs
        return op(*args)

    def _build_verify(
        self, aux_layers: tuple[int, ...], control, synthetic_rates=None
    ) -> Any:
        """The speculative verify: one sequence's ``VERIFY_ROWS`` tokens at
        consecutive positions (kernel ``sequence_rows``), each row with its
        own temporary post-state, with input state from the request slot. Its
        packed operand is ``[tokens | positions | slots | state_row |
        table]``. Returns the vocab-sharded logits (each worker holds its
        ``[1, rows, V/32]``), the aux hidden states ``[L, rows, hidden]``
        (replicated), acceptance decisions, persistent KDA banks and pools.
        Temporary post-states stay inside the op. The input banks are donated
        only to the non-communicating commit after all native readers finish."""
        key = ("verify", aux_layers, control.key(), synthetic_rates)
        if key not in self._ops:
            body, in_specs, out_specs, donated, export_key = self._verify_parts(
                aux_layers, control, synthetic_rates
            )
            self._ops[key] = register_op(
                f"pallas::k3_decode_verify{self.VERIFY_ROWS}",
                self.mesh,
                body,
                in_specs,
                out_specs,
                donate_argnums=donated,
                export_key=repr(export_key),
            )
        return self._ops[key]

    def _verify_parts(
        self,
        aux_layers: tuple[int, ...],
        control,
        synthetic_rates=None,
        decides=False,
    ) -> tuple:
        """:meth:`_build_verify`'s op before registration: ``(body,
        in_specs, out_specs, donated operands, export key)``. ``decides``
        (KernelConfig.ring_draft_decides, the verify-and-draft op): the body
        returns ``(logits, aux, pending decisions, finish)``, ``finish(
        decisions)`` the commits' outputs once the draft has decided."""
        rows, paged, names = self.VERIFY_ROWS, self.paged, self.names
        count = len(names)
        options = decode_options(rows)
        options["defer_kda_commit"] = self.attention_dp == 1
        options.update(
            moe_routed_reduce_scatter=True,
            moe_token_scatter_output=True,
            attention_token_scatter=True,
            sequence_parallel_pre_attention=True,
            sequence_rows=rows,
            aux_hidden_layers=tuple(aux_layers),
            **self._fused_tail_options(),
        )
        pool_map, owner_table = self.pool_map, self.owner_table
        pools = len(self.unified_pools)
        centres = len(self.centre_operands())

        def body(*args):
            weights = {name: args[i][0] for i, name in enumerate(names)}
            conv, recurrent = args[count][0], args[count + 1][0]
            pool = args[count + 2 : count + 2 + pools]
            extra = {"dsa_centres": args[count + 2 + pools][0]} if centres else {}
            (packet,) = args[count + 2 + pools + centres :]
            ids, plan, modes = self._unpack_verify_metadata(packet, control, 1)
            old_conv, old_recurrent = conv, recurrent
            tokens, positions, slots = (
                ids[:rows],
                ids[rows : 2 * rows],
                ids[2 * rows : 3 * rows],
            )
            state_row, table = ids[3 * rows], ids[3 * rows + 1 :]
            outputs = paged.decode_paged(
                weights,
                conv,
                recurrent,
                pool,
                tokens,
                positions,
                table.reshape(rows, -1),
                slots,
                batch_size=rows,
                layers=NUM_LAYERS,
                dcp_pool_map=pool_map,
                dcp_owner_table=owner_table,
                dsa_pools=self.dsa_pools,
                state_row=state_row,
                **extra,
                **options,
            )
            outputs, pending = self._pending_commit(outputs, options)
            (logits, aux, conv, recurrent), pool = self._step_outputs(outputs)
            if decides:
                return self._verify_pending(
                    control,
                    old_conv,
                    old_recurrent,
                    conv,
                    recurrent,
                    logits,
                    aux,
                    tokens,
                    positions,
                    slots,
                    plan,
                    modes,
                    synthetic_rates,
                    pool,
                    pending,
                )
            decisions, conv, recurrent, pool = self._finish_verify(
                control,
                old_conv,
                old_recurrent,
                conv,
                recurrent,
                logits,
                tokens,
                positions,
                slots,
                plan,
                modes,
                synthetic_rates,
                True,
                pool=pool,
                pending=pending,
            )
            return (logits[None], aux, decisions, conv[None], recurrent[None], *pool)

        in_specs = (P(AXIS),) * (count + 2 + pools + centres) + (P(),)
        out_specs = (P(AXIS), P(), P(), P(AXIS), P(AXIS)) + (P(AXIS),) * (
            pools + centres
        )
        export_key = (
            "verify",
            rows,
            NUM_LAYERS,
            names,
            sorted(options.items()),
            control.key(),
            synthetic_rates,
            pool_map,
            owner_table,
        ) + (("centres",) if centres else ())
        donated = tuple(range(count, count + 2 + pools + centres))
        return body, in_specs, out_specs, donated, export_key

    def verify_packed(
        self, ids, aux_layers, control, state, modes, synthetic_rates=None, packet=None
    ):
        """Verify, decide acceptance and commit states before returning to Torch.
        ``packet``: the packed operand ``_build_verify_metadata`` would build
        from ``ids``, ``state`` and ``modes``, already built (by the op
        before; KernelConfig.draft_verify_packet)."""
        if packet is None:
            (packet,) = self._build_verify_metadata(control, 1)(ids, state, modes)
        op = self._build_verify(tuple(aux_layers), control, synthetic_rates)
        sharded, aux, decisions, conv, recurrent, *pools = self._run(
            op, self.VERIFY_ROWS, *self._operands(), packet
        )
        self._adopt(conv, recurrent, pools)
        return sharded, aux, decisions

    def _build_verify_draft(
        self, draft: Any, aux_layers: tuple[int, ...], control, synthetic_rates=None
    ) -> Any:
        """KernelConfig.draft_with_verify: :meth:`_build_verify`'s op and
        ``draft``'s single-request op on its logits, aux hidden states and
        decisions (``MlaDsparkDraft.single_parts``) as one op. Its operands:
        :meth:`_operands` (with any window centres), the draft's weights
        other than the target's (``draft.target_weights``: the decoder's LM
        head and embedding, passed once) and the draft pools, then the
        previous draft vector, the ids, the control state and the verify
        mode, from which the op packs the verify's operand
        (:meth:`pack_verify_metadata`). Returns the KDA banks, the pools and
        any window centres, then the draft op's outputs (without the next
        verify's packet). Those and the draft pools are donated, as by the
        two ops."""
        # The op captures the draft's static settings: one per draft.
        key = ("verify_draft", id(draft), aux_layers, control.key(), synthetic_rates)
        if key in self._ops:
            return self._ops[key]
        # KernelConfig.ring_draft_decides: the draft kernel decides greedy
        # requests; the commits follow it.
        decides = bool(getattr(draft.config, "decides", False))
        verify, v_in, v_out, v_donated, v_key = self._verify_parts(
            aux_layers, control, synthetic_rates, decides=decides
        )
        step, d_in, d_out, d_donated, d_key = draft.single_parts(control, packet=False)
        # The draft's pool operands (the ring draft: its ring and positions).
        names = tuple(getattr(draft, "single_names", draft.names))
        layers = int(getattr(draft, "single_pool_count", draft.config.layers))
        operands = len(v_in) - 1  # the verify's operands before its packet
        shared = {
            i: self.names.index(draft.target_weights[name])
            for i, name in enumerate(names)
            if name in draft.target_weights
        }
        own = tuple(i for i in range(len(names)) if i not in shared)
        start = operands + len(own)  # the first draft pool
        if d_donated != tuple(range(len(names), len(names) + layers)):
            raise ValueError("the draft op donates other operands than its pools")

        def body(*args):
            verify_args = args[:operands]
            previous, ids, state, modes = args[start + layers :]
            packet = self.pack_verify_metadata(control, 1, ids, state, modes)
            if decides:
                logits, aux, decisions, finish = verify(*verify_args, packet)
                persistent = None
            else:
                logits, aux, decisions, *persistent = verify(*verify_args, packet)
            weights = dict(zip(own, args[operands:start], strict=True))
            weights.update((i, verify_args[j]) for i, j in shared.items())
            outputs = step(
                *(weights[i] for i in range(len(names))),
                *args[start : start + layers],
                aux,
                logits,
                previous,
                ids,
                state,
                decisions,
            )
            if decides:  # the draft's count and bonus (its vector) commit
                vector = outputs[0]
                dspark = draft.dspark
                persistent = finish(
                    jnp.concatenate(
                        (
                            vector[:, dspark.OUT_COUNT : dspark.OUT_COUNT + 1],
                            vector[:, dspark.OUT_BONUS : dspark.OUT_BONUS + 1],
                        ),
                        axis=1,
                    )
                )
            return (*persistent, *outputs)

        in_specs = (
            v_in[:operands]
            + tuple(d_in[i] for i in own)
            + d_in[len(names) : len(names) + layers]
            + d_in[-4:-1]  # previous, ids, state
            + (P(),)  # the verify mode
        )
        self._ops[key] = register_op(
            f"pallas::k3_decode_verify{self.VERIFY_ROWS}_draft",
            self.mesh,
            body,
            in_specs,
            v_out[3:] + d_out,
            donate_argnums=v_donated + tuple(range(start, start + layers)),
            export_key=repr(("verify_draft", v_key, d_key, sorted(shared.items()))),
        )
        return self._ops[key]

    def _verify_draft_operands(self, draft: Any) -> tuple[torch.Tensor, ...]:
        return (*self._operands(), *draft.single_operands())

    def verify_and_draft(
        self,
        draft: Any,
        ids,
        aux_layers,
        control,
        state,
        modes,
        previous,
        synthetic_rates=None,
    ):
        """KernelConfig.draft_with_verify: :meth:`verify_packed`, then
        ``draft.step_single`` on its outputs, in one op
        (:meth:`_build_verify_draft`; ``previous``: the draft state's
        vector). Adopts the KDA banks, the pools and any window centres;
        returns the draft op's outputs (``draft.finish_single`` adopts its
        pools)."""
        op = self._build_verify_draft(
            draft, tuple(aux_layers), control, synthetic_rates
        )
        outputs = self._run(
            op,
            self.VERIFY_ROWS,
            *self._verify_draft_operands(draft),
            previous,
            ids,
            state,
            modes,
        )
        # The KDA banks, the pools and any window centres (as _adopt takes them).
        persistent = 2 + len(self.unified_pools) + len(self.centre_operands())
        conv, recurrent, *pools = outputs[:persistent]
        self._adopt(conv, recurrent, pools)
        return outputs[persistent:]

    def _build_verify_batched(
        self,
        aux_layers: tuple[int, ...],
        requests: int,
        rows_per: int,
        control,
        synthetic_rates=None,
    ) -> Any:
        """A speculative verify of ``requests`` sequences of ``rows_per``
        tokens each (kernel ``sequence_rows``): each group starts from its
        request's persistent state and emits temporary post-states. The packed
        operand is ``[tokens | positions | slots | indices | tables]`` (per
        row, except one block-table row per request; ``indices`` are for the
        draft op). Returns what :meth:`_build_verify` does.

        Under attention DP the first ``requests / dp`` requests are group 0's,
        and so on: the op moves each group's rows onto the batch rows the
        group attends (``dp_group_rows``) and the logits and aux rows back."""
        key = ("verify", aux_layers, requests, rows_per, control.key(), synthetic_rates)
        if key in self._ops:
            return self._ops[key]
        rows, paged, names = requests * rows_per, self.paged, self.names
        count = len(names)
        options = decode_options(rows)
        options["defer_kda_commit"] = True
        # The batch recipe: one request with four verify rows (1x4) uses the
        # plain B4 layout; token-scattered attention/MoE requires at least B8.
        options.update(
            sequence_rows=rows_per,
            aux_hidden_layers=tuple(aux_layers),
            **self._fused_tail_options(),
        )
        pool_map, owner_table = self.pool_map, self.owner_table
        pools = len(self.unified_pools)
        centres = len(self.centre_operands())
        placed = order = None
        if self.attention_dp > 1:
            placed = dp_group_rows(rows, self.attention_dp)
            order = np.argsort(placed)

        def body(*args):
            weights = {name: args[i][0] for i, name in enumerate(names)}
            conv, recurrent = args[count][0], args[count + 1][0]
            pool = args[count + 2 : count + 2 + pools]
            extra = {"dsa_centres": args[count + 2 + pools][0]} if centres else {}
            (packet,) = args[count + 2 + pools + centres :]
            ids, plan, modes = self._unpack_verify_metadata(packet, control, requests)
            old_conv, old_recurrent = conv, recurrent
            tokens, positions, slots = (
                ids[:rows],
                ids[rows : 2 * rows],
                ids[2 * rows : 3 * rows],
            )
            tables = jnp.repeat(ids[4 * rows :].reshape(requests, -1), rows_per, axis=0)
            operands = (tokens, positions, tables, slots)
            if order is not None:
                operands = tuple(operand[order] for operand in operands)
            outputs = paged.decode_paged(
                weights,
                conv,
                recurrent,
                pool,
                *operands,
                batch_size=rows,
                layers=NUM_LAYERS,
                dcp_pool_map=pool_map,
                dcp_owner_table=owner_table,
                dsa_pools=self.dsa_pools,
                **extra,
                **options,
            )
            outputs, pending = self._pending_commit(outputs, options)
            (logits, aux, conv, recurrent), pool = self._step_outputs(outputs)
            if placed is not None:
                logits, aux = logits[placed], aux[:, placed]
            decisions, conv, recurrent, pool = self._finish_verify(
                control,
                old_conv,
                old_recurrent,
                conv,
                recurrent,
                logits,
                tokens,
                positions,
                slots,
                plan,
                modes,
                synthetic_rates,
                False,
                pool=pool,
                pending=pending,
            )
            return (logits[None], aux, decisions, conv[None], recurrent[None], *pool)

        in_specs = (P(AXIS),) * (count + 2 + pools + centres) + (P(),)
        out_specs = (P(AXIS), P(), P(), P(AXIS), P(AXIS)) + (P(AXIS),) * (
            pools + centres
        )
        export_key = repr(
            (
                "verify_batched",
                requests,
                rows_per,
                NUM_LAYERS,
                names,
                sorted(options.items()),
                control.key(),
                synthetic_rates,
                pool_map,
                owner_table,
            )
            + (("centres",) if centres else ())
        )
        self._ops[key] = register_op(
            f"pallas::k3_decode_verify{requests}x{rows_per}",
            self.mesh,
            body,
            in_specs,
            out_specs,
            donate_argnums=tuple(range(count, count + 2 + pools + centres)),
            export_key=export_key,
        )
        return self._ops[key]

    def verify_batched(
        self,
        ids,
        aux_layers,
        requests,
        rows_per,
        control,
        state,
        modes,
        synthetic_rates=None,
        packet=None,
    ):
        """Batched verify/accept/commit with only persistent state live out
        (``packet``: as ``verify_packed``'s)."""
        if packet is None:
            (packet,) = self._build_verify_metadata(control, requests)(
                ids, state, modes
            )
        op = self._build_verify_batched(
            tuple(aux_layers), requests, rows_per, control, synthetic_rates
        )
        sharded, aux, decisions, conv, recurrent, *pools = self._run(
            op, requests * rows_per, *self._operands(), packet
        )
        self._adopt(conv, recurrent, pools)
        return sharded, aux, decisions

    def _fused_tail_options(self) -> dict:
        """The verifiers' ``decode_paged`` option for
        KernelConfig.verify_fused_tail (attention DP1, Kimi-K3.1 pools)."""
        if (
            kernel_config.active().verify_fused_tail
            and self.attention_dp == 1
            and self.dsa_pools
        ):
            return {"defer_latent_commit": True}
        return {}

    @staticmethod
    def _pending_commit(outputs, options):
        """A verifier's ``decode_paged`` outputs and its pending latent commit
        (``defer_latent_commit``: the last output; None when committed)."""
        if not options.get("defer_latent_commit"):
            return outputs, None
        return outputs[:-1], outputs[-1]

    def _build_verify_metadata(self, control, requests):
        """Keep the verifier within Torch's 64-operand limit."""
        key = ("verify_metadata", control.key(), requests)
        if key not in self._ops:

            def body(ids, state, modes):
                return (
                    self.pack_verify_metadata(control, requests, ids, state, modes),
                )

            self._ops[key] = register_op(
                f"pallas::k3_verify_metadata_{requests}",
                self.mesh,
                body,
                (P(), P(), P()),
                (P(),),
                export_key=repr(key),
            )
        return self._ops[key]

    @staticmethod
    def pack_verify_metadata(control, requests, ids, state, modes):
        """The verify's packed operand ``[ids | plan rows | modes]`` (jax)."""
        plan, _ = control.fields(state, requests)
        return jnp.concatenate((ids, plan.reshape(-1), modes))

    @staticmethod
    def _unpack_verify_metadata(packet, control, requests):
        size = requests * (control.FIELDS + 1)
        return (
            packet[:-size],
            packet[-size:-requests].reshape(requests, control.FIELDS),
            packet[-requests:],
        )

    def _verify_pending(
        self,
        control,
        conv,
        recurrent,
        new_conv,
        new_recurrent,
        logits,
        aux,
        tokens,
        positions,
        slots,
        plan,
        modes,
        synthetic_rates,
        pool,
        pending,
    ):
        """KernelConfig.ring_draft_decides: the verify-and-draft op's verify
        up to its decisions: ``(logits, aux, pending decisions, finish)``.
        The pending decisions are those fixed before the targets
        (``verify_acceptance(..., draft_decides=True)``); ``finish(decisions)``
        returns the commits' outputs (conv, recurrent, pools) for the
        decisions the draft kernel found."""
        from sglang_tpu.k3_programs.kimi_k3 import sampling

        requests = modes.shape[0]
        rows_per = tokens.shape[0] // requests
        decisions = sampling.verify_acceptance(
            logits,
            tokens.reshape(requests, rows_per),
            positions.reshape(requests, rows_per)[:, 0],
            modes,
            control.sampling(plan),
            synthetic_rates=synthetic_rates,
            single=True,
            draft_decides=True,
        )

        def finish(final):
            _, conv_out, recurrent_out, pool_out = self._finish_verify(
                control,
                conv,
                recurrent,
                new_conv,
                new_recurrent,
                logits,
                tokens,
                positions,
                slots,
                plan,
                modes,
                synthetic_rates,
                True,
                pool=pool,
                pending=pending,
                decisions=final,
            )
            return (conv_out[None], recurrent_out[None], *pool_out)

        return logits[None], aux, decisions, finish

    def _finish_verify(
        self,
        control,
        conv,
        recurrent,
        new_conv,
        new_recurrent,
        logits,
        tokens,
        positions,
        slots,
        plan,
        modes,
        synthetic_rates,
        single,
        *,
        pool=(),
        pending=None,
        decisions=None,
    ):
        """Acceptance and the commits: returns ``(decisions, conv, recurrent,
        pool)``. ``pending`` (``decode_paged``'s deferred latent commit):
        the latents and index keys commit into ``pool`` (the op's pools, then
        any window centres) with the accepted KDA states
        (``paged.commit_verify_tail``). ``decisions`` (KernelConfig.
        ring_draft_decides): the draft's, instead of the acceptance's."""
        from sglang_tpu.k3_programs.kimi_k3 import sampling

        requests = modes.shape[0]
        rows_per = tokens.shape[0] // requests
        if decisions is None:
            decisions = sampling.verify_acceptance(
                logits,
                tokens.reshape(requests, rows_per),
                positions.reshape(requests, rows_per)[:, 0],
                modes,
                control.sampling(plan),
                synthetic_rates=synthetic_rates,
                single=single,
            )
        targets = slots.reshape(requests, rows_per)[:, 0]
        # The native custom call finishes before this consumer can write the
        # donated banks. It never aliases its temporary outputs to the banks.
        # Padding (null-slot) requests commit the last verifier row.
        dp = self.attention_dp
        if dp == 1:
            sources = jnp.arange(requests) * rows_per + jnp.where(
                targets == 0, rows_per - 1, decisions[:, 0]
            )
        else:
            # This rank's group's requests; post-state row ``k G + q`` holds
            # held shard k of group row q, committed to bank entry ``s + k n``
            # of its group-local slot s (pools.group_slots).
            share, bank = requests // dp, conv.shape[0] // dp
            group = jax.lax.axis_index(AXIS) // (TP_SIZE // dp)
            own = jax.lax.dynamic_slice_in_dim(targets, group * share, share)
            accepted = jax.lax.dynamic_slice_in_dim(
                decisions[:, 0], group * share, share
            )
            rows = jnp.arange(share) * rows_per + jnp.where(
                own == 0, rows_per - 1, accepted
            )
            local = jnp.where(own == 0, 0, own - group * (bank - 1))
            group_rows = share * rows_per
            sources = jnp.concatenate([rows + k * group_rows for k in range(dp)])
            targets = jnp.concatenate([local + k * bank for k in range(dp)])
        if pending is not None:
            pools = len(self.unified_pools)
            latent = pools - self.dsa_pools
            conv, recurrent, *committed = self.paged.commit_verify_tail(
                conv,
                recurrent,
                new_conv,
                new_recurrent,
                targets,
                sources,
                pool[:latent],
                pool[latent:pools],
                *pending,
                self.pool_map,
                owner_table=self.owner_table,
            )
            return decisions, conv, recurrent, (*committed, *pool[pools:])
        conv, recurrent = self.paged._commit_kda_states(
            conv, recurrent, new_conv, new_recurrent, targets, source_rows=sources
        )
        return decisions, conv, recurrent, pool


# Sampling parameters of a greedy plan entry: temperature, top_p, top_k, seed.
GREEDY = (0.0, 1.0, 0, 0)


class Control:
    """The layout of the decoder's device control state: one replicated int32
    vector every op reads and returns updated, so nothing is uploaded per step
    while the host's tokens and positions lag (async scheduling).

    ``[tokens | positions | rows]`` (one per regular KDA slot), then the plan:
    ``rows x FIELDS`` per-row fields and the rows' block tables (``rows x
    pages``). The ops clear the reset flags of the live rows they consumed
    (not on the null slot 0, which padding rows use). A slot's ``row`` records
    the verifier entry acceptance selected; only its post-state is committed."""

    FIELDS = 8
    SLOT, RESET, TOKEN, POSITION, TEMPERATURE, TOP_P, TOP_K, SEED = range(FIELDS)
    BANK = 7  # logical verifier entries after the anchor

    @classmethod
    def total_slots(cls, slots: int) -> int:
        """One persistent KDA state per regular slot, including null slot 0;
        verifier post-states are temporary, so speculation adds no slots."""
        return slots

    def state_slot(self, slot, row):
        """All verifier rows read the accepted state; ``row`` only records the
        selected entry (broadcast over it keeps the operand shape)."""
        return slot + jnp.zeros_like(row)

    def __init__(self, slots: int, rows: int, pages: int):
        self.slots, self.rows, self.pages = int(slots), int(rows), int(pages)
        self.plan_start = 3 * self.slots
        self.tables_start = self.plan_start + self.rows * self.FIELDS
        self.size = self.tables_start + self.rows * self.pages

    def accepted_state_rows(self, ids, state, requests, rows_per, *, single=False):
        """Native source rows and bank destinations after DP1 acceptance.

        The batched entry permutes bank entries so its first row reads the
        previous accepted state. Control records the selected bank entry, not
        its row in this verifier. Padding commits the final verifier row,
        independent of its accepted count.
        """
        total = requests * rows_per
        plan, _ = self.fields(state, requests)
        slots = plan[:, self.SLOT]
        accepted_entry = state[2 * self.slots + slots]
        entries = (
            jnp.arange(rows_per, dtype=jnp.int32)[None, :]
            if single
            else ids[3 * total : 4 * total].reshape(requests, rows_per)
        )
        selected = jnp.argmax(entries == accepted_entry[:, None], axis=1)
        source = jnp.arange(requests, dtype=jnp.int32) * rows_per + jnp.where(
            slots == 0, rows_per - 1, selected
        )
        return source, ids[2 * total + source]

    def key(self) -> tuple[int, int, int]:
        return self.slots, self.rows, self.pages

    # ----- host
    def plan(self, entries, tables) -> np.ndarray:
        """The plan part for ``entries`` of ``(slot, reset, token, position,
        (temperature, top_p, top_k, seed))``; the rest are padding rows."""
        fields = np.zeros((self.rows, self.FIELDS), np.int32)
        fields[:, self.RESET] = 1
        fields[:, self.TEMPERATURE] = np.float32(0).view(np.int32)
        fields[:, self.TOP_P] = np.float32(1).view(np.int32)
        table = np.zeros((self.rows, self.pages), np.int32)
        for r, (
            (slot, reset, token, position, (temperature, top_p, top_k, seed)),
            row,
        ) in enumerate(zip(entries, tables, strict=True)):
            fields[r] = (
                slot,
                int(reset),
                token if reset else 0,
                position if reset else 0,
                np.float32(temperature).view(np.int32),
                np.float32(top_p).view(np.int32),
                top_k,
                seed & 0x7FFFFFFF,
            )
            width = min(self.pages, len(row))
            table[r, :width] = row[:width]
        return np.concatenate((fields.reshape(-1), table.reshape(-1)))

    def consumed(self, plan: np.ndarray, rows: int) -> np.ndarray:
        """``plan`` as the device holds it after an op consumed its first
        ``rows`` rows' resets (live rows only)."""
        plan = plan.copy()
        fields = plan[: self.rows * self.FIELDS].reshape(self.rows, self.FIELDS)
        live = np.zeros(self.rows, bool)
        live[:rows] = fields[:rows, self.SLOT] != 0
        fields[live, self.RESET] = 0
        fields[live, self.TOKEN] = 0
        fields[live, self.POSITION] = 0
        return plan

    # ----- in the ops (jax)
    def fields(self, control, batch: int):
        plan = control[self.plan_start : self.plan_start + batch * self.FIELDS].reshape(
            batch, self.FIELDS
        )
        tables = control[
            self.tables_start : self.tables_start + batch * self.pages
        ].reshape(batch, self.pages)
        return plan, tables

    def inputs(self, control, batch: int):
        """``(slot, token, position, row, plan, tables)`` of the first ``batch``
        plan rows."""
        import jax.numpy as jnp

        plan, tables = self.fields(control, batch)
        slot, reset = plan[:, self.SLOT], plan[:, self.RESET] != 0
        token = jnp.where(reset, plan[:, self.TOKEN], control[slot])
        position = jnp.where(reset, plan[:, self.POSITION], control[self.slots + slot])
        row = jnp.where(reset, 0, control[2 * self.slots + slot])
        return slot, token, position, row, plan, tables

    def sampling(self, plan):
        """``(temperature, top_p, top_k, seed)`` per plan row."""
        import jax
        import jax.numpy as jnp

        def as_float(bits):
            return jax.lax.bitcast_convert_type(bits, jnp.float32)

        return (
            as_float(plan[:, self.TEMPERATURE]),
            as_float(plan[:, self.TOP_P]),
            plan[:, self.TOP_K],
            plan[:, self.SEED],
        )

    def advance(self, control, batch: int, slot, token, position, row):
        """Record each row's next token, position and state row; clear the
        live rows' reset flags."""
        import jax.numpy as jnp

        control = control.at[slot].set(token)
        control = control.at[self.slots + slot].set(position)
        control = control.at[2 * self.slots + slot].set(row)
        resets = self.plan_start + jnp.arange(batch) * self.FIELDS + self.RESET
        return control.at[resets].set(jnp.where(slot != 0, 0, control[resets]))
