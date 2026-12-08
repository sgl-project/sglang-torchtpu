# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash decode megakernel in serving (experimental, opt-in).

Runs target steps (the MTP verify, or plain decode without MTP) of up to
`max_rows` rows as one Pallas call per device; every other step runs the model.
The kernel reads serving's KV pools and KDA state rows in place through the
step's page table and writes the step's rows and checkpoints back into them, so
serving's own verify commit and radix snapshots apply unchanged. An MTP verify
runs whole from the draft's tensors (`run_verify`), without the forward's batch,
padding and attention planning; `prepare_commit` leaves the state the commit reads.
"""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace

import torch

from sglang.srt.compilation.compiled_op import compiled_op, warmup_compiled_op
from sglang_tpu.envs import envs as tpu_envs

logger = logging.getLogger(__name__)

_AXIS = "tp"


def _pad(t: torch.Tensor, n: int) -> torch.Tensor:
    return torch.nn.functional.pad(t, (0, n - t.shape[0]))


@compiled_op()
def _step_inputs_op(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    page_indices: torch.Tensor,
    req_rows: torch.Tensor,
    slot_map: torch.Tensor,
    v2p: torch.Tensor | None,
    read_offsets: torch.Tensor | None,
    *,
    q: int,
    bucket: int,
    pages_per_seq: int,
    window_start: int,
    checkpoint_width: int,
    raw_ring_pages_cnt: int,
    meta_head: int,
):
    """The kernel's int32 SMEM inputs for one call's n requests (inputs already
    sliced to those rows), padded to `bucket` requests: one program instead of
    ~15 eager launches per call. Shapes depend on n only."""
    n = req_rows.shape[0]
    rows = bucket * q
    # meta: n, reserved words up to meta_head, then each request's first raw-ring page.
    head = torch.zeros(meta_head, dtype=torch.int32, device=req_rows.device)
    head[0] = n
    raw_base = _pad((req_rows * raw_ring_pages_cnt).to(torch.int32), bucket)
    meta = torch.cat([head, raw_base])
    tok = _pad(input_ids.to(torch.int32), rows)
    pos = _pad(positions.to(torch.int32).reshape(n, q)[:, 0], bucket)
    tab = _pad(page_indices.to(torch.int32), bucket * pages_per_seq)
    slots = slot_map[req_rows]
    if v2p is not None:
        slots = v2p[slots]
    slots = slots.to(torch.int64)
    if read_offsets is None:
        # No checkpoint windows (no spec): the slot's own row is read and written.
        srow, ckrow = slots, slots
    else:
        bases = window_start + req_rows.clamp(min=0) * checkpoint_width
        offsets = read_offsets.index_select(0, slots)
        srow = torch.where(offsets < 0, slots, bases + offsets)
        steps = torch.arange(
            checkpoint_width, dtype=req_rows.dtype, device=req_rows.device
        )
        ckrow = (bases.unsqueeze(1) + steps).reshape(-1)
    return (
        tok,
        pos,
        meta,
        tab,
        _pad(srow.to(torch.int32), bucket),
        _pad(ckrow.to(torch.int32), rows),
    )


def _split_rest(rest, run, n_weights, n_moe):
    """The step's trailing arguments -> (weights by name, pools by name)."""
    from sglang_tpu.megakernels.glm_flash_megakernel.kernel import runner as R

    ws = dict(zip(R.PACKED_ORDER, rest[:n_weights]))
    pools, i = {}, n_weights
    for n in R.POOL_ORDER:
        cnt = len(run.pspec[n])
        pools[n] = list(rest[i : i + cnt])
        i += cnt
    experts = rest[i:]
    for j, n in enumerate(R.EXPERT_LISTS):
        ws[n] = list(experts[j * n_moe : (j + 1) * n_moe])
    return ws, pools


def _fused_step(inner_step, mesh, in_specs, out_specs, *, has_v2p, has_offsets, static):
    """The step program taking serving's own int tensors (int64, so exported with x64):
    it builds the SMEM inputs, then calls the kernel step, exported apart without x64
    (Mosaic lowers no 64-bit types) and inlined as a StableHLO call."""
    import jax
    from jax.sharding import NamedSharding

    from sglang_tpu.megakernels.glm_flash_megakernel.kernel import runner as R

    def step(input_ids, positions, page_indices, req_rows, slot_map, *rest):
        i = 0
        v2p = rest[i] if has_v2p else None
        i += has_v2p
        offsets = rest[i] if has_offsets else None
        i += has_offsets
        rest = rest[i:]
        kin = R.step_inputs(
            input_ids,
            positions,
            page_indices,
            req_rows,
            slot_map,
            v2p,
            offsets,
            **static,
        ) + tuple(rest)
        with jax.enable_x64(False):
            avals = [
                jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=NamedSharding(mesh, sp))
                for x, sp in zip(kin, in_specs)
            ]
            out_sh = tuple(NamedSharding(mesh, sp) for sp in out_specs)
            inner = jax.export.export(
                jax.jit(inner_step, keep_unused=True, out_shardings=out_sh),
                platforms=("tpu",),
            )(*avals)
        return inner.call(*kin)

    return step


def _verify_step(step):
    """`step` (a fused step program) from a verify's parts: bonus tokens [n], drafts
    [n, q - 1] and each request's first position [n]; no token or view program."""
    import jax.numpy as jnp

    def verify_step(bonus, drafts, first_pos, *rest):
        tokens = jnp.concatenate([bonus[:, None], drafts.astype(bonus.dtype)], axis=1)
        q = drafts.shape[1] + 1
        positions = first_pos[:, None] + jnp.arange(q, dtype=first_pos.dtype)
        return step(tokens.reshape(-1), positions.reshape(-1), *rest)

    return verify_step


class _ReadPageTable:
    """The kernel's page table for a step's request rows. The host gather of every
    row's whole table (strided over req_to_token, ~0.1 ms per request) runs only when
    an entry the kernel can read changed: pages below the last DSA scan tile."""

    def __init__(self, full, pages_per_seq: int, tile: int):
        self._full, self._pps, self._tile = full, pages_per_seq, tile
        self._stride = full.page_size
        self._cols = torch.arange(0, pages_per_seq * self._stride, self._stride)
        self._rows, self._host, self._dev = None, None, None
        self.builds = 0

    def get(self, req_pool_indices_cpu, seq_lens_cpu, device):
        bs = req_pool_indices_cpu.shape[0]
        # seq_lens_cpu bounds the step's KV; scan tiles stop at the tile past it.
        tiles = int(seq_lens_cpu[:bs].max()) // self._tile + 2
        n = min(self._pps, tiles * self._tile // self._stride)
        rows = req_pool_indices_cpu.to(torch.int64)
        if self._rows is not None and torch.equal(rows, self._rows):
            r2t = self._full.req_to_token_pool.req_to_token
            read = (r2t[rows[:, None], self._cols[None, :n]] // self._stride).to(
                torch.int32
            )
            if torch.equal(read, self._host.view(bs, self._pps)[:, :n]):
                return self._dev
        self._dev, self._host = self._full.upload_page_table(rows, device)
        self._rows = rows.clone()
        self.builds += 1
        return self._dev


def _rebind(tensor: torch.Tensor, update: torch.Tensor) -> None:
    """`tensor` holds `update`, a same-shape result computed from it: a base tensor swaps
    storage through `.data` (metadata only, no TPU op); a view copies."""
    if tensor._base is None and tensor.is_inference() == update.is_inference():
        tensor.data = update
    else:
        tensor.copy_(update)


def _owned(t: torch.Tensor) -> torch.Tensor:
    # A device-side clone or copy keeps the view; a host round trip uploads a plain buffer.
    return t.cpu().to(t.device)


def enabled() -> bool:
    return tpu_envs.SGLANG_TPU_GLM_FLASH_MEGAKERNEL.get()


def require_expert_tp(ep_size: int) -> None:
    # The kernel streams each rank's TP slice of every expert; whole local experts
    # under EP>1 do not match its DMA shapes (#2034).
    if ep_size != 1:
        raise ValueError(
            f"GLM-Flash megakernel requires ep_size == 1 (experts sliced over TP); "
            f"got ep_size={ep_size}. Set SGLANG_TPU_GLM_FLASH_MEGAKERNEL=0 or ep_size=1."
        )


# Largest bucket that fits VMEM at 1M (tpu7x, 64 MiB).
_MAX_ROWS = 32
# Head-parallel DSA scan: tokens per indexer tile and record tiles in flight.
_HP_TILE, _HP_REC_SLOTS = 2048, 8


def _buckets(max_req: int, batch_sizes=None) -> list[int]:
    """Request-count buckets: the server's decode batch sizes up to max_req (a step
    pads to the next one, as the model path does), else 1, 2, 4, ... max_req."""
    if batch_sizes:
        return sorted({min(b, max_req) for b in batch_sizes if b >= 1} | {max_req})
    out, b = [], 1
    while b < max_req:
        out.append(b)
        b *= 2
    return out + [max_req]


class GlmFlashMegakernel:
    def __init__(
        self,
        model,
        model_path: str,
        max_len: int,
        n_query: int,
        max_rows: int,
        backend,
        call_rows: int | None = None,
        max_requests: int | None = None,
        batch_sizes: list[int] | None = None,
    ):
        import jax
        from jax.sharding import NamedSharding
        from jax.sharding import PartitionSpec as P
        from torch_tpu._internal.pallas import get_pallas_mesh
        from torch_tpu._internal.pallas import pallas as pallas_impl

        from sglang.srt.runtime_context import get_parallel
        from sglang_tpu.attention_pallas_rpa_base import _get_pages_per_seq
        from sglang_tpu.megakernels.glm_flash_megakernel.build import (
            build_weights,
            slab_maps,
        )
        from sglang_tpu.megakernels.glm_flash_megakernel.config import Glm53FlashSpec
        from sglang_tpu.megakernels.glm_flash_megakernel.kernel import decode as D
        from sglang_tpu.megakernels.glm_flash_megakernel.kernel import runner as R
        from sglang_tpu.megakernels.glm_flash_megakernel.layout import KernelLayout
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export
        from sglang_tpu.pallas_jax_op import _CpuExportJaxCallable

        spec = Glm53FlashSpec.from_checkpoint(model_path)
        par = get_parallel()
        tp, rank = par.tp_size, par.tp_rank
        device = model.model.norm.weight.device
        self.spec, self.tp, self.Q = spec, tp, n_query
        self.vocab = spec.vocab_size
        self.device = device
        layout = KernelLayout(spec, tp)
        small_map, small_f32_map = slab_maps(spec)
        mesh = get_pallas_mesh((_AXIS,), (tp,))

        full = backend.full_attn_backend
        # The kernel reads each request's whole page table: no decode context parallel.
        if getattr(full, "_dcp", 1) != 1:
            raise ValueError(
                "the GLM-Flash megakernel needs decode context parallel size 1, "
                f"got {full._dcp}"
            )
        self._full, self._lin = full, backend.linear_attn_backend
        self._pool = full.token_to_kv_pool
        self.raw_ring_pages_cnt = full.raw_ring_pages_cnt
        # A split latent cache: the kernel reads share `me` on chip `me` (mesh = tp rank).
        self.mla_shards = getattr(full, "mla_shards", 1)
        if self.mla_shards not in (1, tp):
            raise ValueError(
                f"the megakernel needs the latent cache whole or split across all {tp} "
                f"ranks, not {self.mla_shards}"
            )
        if self.mla_shards > 1 and full.mla_role != rank:
            raise ValueError(
                f"tp rank {rank} holds latent share {full.mla_role}; the kernel "
                "reads share = mesh position = tp rank"
            )
        # A split index-key cache holds each rank's pools at its latent offsets.
        self.index_shards = getattr(
            full, "_index_shards", getattr(self._pool, "index_shards", 1)
        )
        if self.index_shards not in (1, self.mla_shards):
            raise ValueError(
                f"index keys split {self.index_shards} ways, latent cache "
                f"{self.mla_shards}: the megakernel needs them split alike"
            )
        # Head-parallel DSA (no cross-chip merges) unless the latent cache is split.
        self.cp = self.mla_shards > 1
        tile = D.KernelConfig.attn_tile if self.cp else _HP_TILE
        self._meta_head = D.META_RAW_BASE
        self._req_pool = self._lin.req_to_token_pool
        self._mamba = self._req_pool.mamba_pool
        page_size = self._pool.page_size
        table_pages = _get_pages_per_seq(full.max_context_len, page_size)
        max_len = min(max_len, table_pages * page_size)
        # Head-parallel rounds down: no scan tile reads past the page table.
        max_len = -(-max_len // tile) * tile if self.cp else max_len // tile * tile
        self.max_len = max_len
        self.pages_per_seq = table_pages
        # A recipe's larger cap does not build an unusable bucket (128-column dense tiles,
        # which would fit more, are wrong below 32 rows); steps past it run on the model.
        if max_rows > _MAX_ROWS:
            logger.info(
                "GLM-Flash megakernel: max rows %d capped at %d (VMEM)",
                max_rows,
                _MAX_ROWS,
            )
            max_rows = _MAX_ROWS
        self.max_req = max(1, max_rows // n_query)
        # Requests per kernel call; a larger batch is split into calls of this size.
        call_rows = max_rows if call_rows is None else min(call_rows, max_rows)
        self.call_req = max(1, call_rows // n_query)
        # The scheduler never batches past its concurrency cap, so larger buckets
        # would only be compiled (one Pallas kernel each), never run.
        if max_requests is not None:
            self.call_req = max(1, min(self.call_req, max_requests))
        # Dense-weight tile: 512 for a one-row kernel, else 256. 128-column tiles give wrong
        # results below 32 rows (GSM8K 0.44 at one request; 1.4-1.8 rel at 4-16 rows in the
        # harness, 2026-11-12), so the 32-row bucket that needs them is not built by default.
        km_tile = 512 if self.max_req * n_query == 1 else 256

        def cfg_for(b):
            # Ring depths, slabs and unrolling per row count: the deepest that fit VMEM at 1M.
            big = b * n_query > 16
            mid = 8 < b * n_query <= 16
            unroll = big or (mid and n_query > 4)
            return D.KernelConfig(
                max_len=max_len,
                n_query=n_query,
                n_req=b,
                page_size=page_size,
                table_pages=table_pages,
                embed_2d=True,
                km_tile=km_tile,
                km_slots=3 if big or mid else 4,
                unroll_periods=unroll,
                single_slab=big or mid,
                context_parallel=self.cp,
                attn_tile=tile,
                rec_slots=2 if self.cp else _HP_REC_SLOTS,
                raw_ring_pages_cnt=self.raw_ring_pages_cnt,
                mla_shards=self.mla_shards,
                index_shards=self.index_shards,
                # cp_batch holds every local row of max_len.
                cp_batch_rows=(1 << 20) if self.index_shards > 1 and b > 1 else 0,
                # One request: the per-request path (the batched one is slower there).
                dsa_batch=not self.cp and b > 1,
            )

        self.cfgs = {b: cfg_for(b) for b in _buckets(self.call_req, batch_sizes)}
        cfg0 = next(iter(self.cfgs.values()))
        weights = build_weights(model, spec, layout, cfg0, tp, rank)
        # Packing leaves dtype and shape views, which every call would re-materialise.
        self.weights = [_owned(weights[n]) for n in R.PACKED_ORDER]
        self.experts = [w for n in R.EXPERT_LISTS for w in weights[n]]
        nbytes = sum(t.numel() * t.element_size() for t in self.weights)
        logger.info(
            "GLM-Flash megakernel: %.1f GiB of packed weights on rank %d (experts are "
            "sglang's); request buckets %s x %d rows",
            nbytes / 2**30,
            rank,
            sorted(self.cfgs),
            n_query,
        )
        del weights

        self.pools = {
            "nope": [self._pool.get_nope_cache(L) for L in spec.dsa_layers],
            "raw": [self._pool.get_kpool_raw_cache(L) for L in spec.dsa_layers],
            "records": [self._pool.get_index_key_cache(L) for L in spec.dsa_layers],
            # The tensors the TPU KDA backend itself reads for each layer.
            "temporal": [self._lin._layer_state(L).temporal for L in spec.kda_layers],
            "conv": [self._lin._layer_state(L).conv[0] for L in spec.kda_layers],
        }
        self.pool_list = [p for n in R.POOL_ORDER for p in self.pools[n]]
        if self.pools["nope"][0].shape[1] != page_size // self.mla_shards:
            raise ValueError(
                f"nope pool {tuple(self.pools['nope'][0].shape)}: expected "
                f"{page_size // self.mla_shards} tokens of every page per rank"
            )
        exp_rec_rows = (page_size // spec.index_kpool // 4) // self.index_shards
        if self.pools["records"][0].shape[1] != exp_rec_rows:
            raise ValueError(
                f"records pool {tuple(self.pools['records'][0].shape)}: expected "
                f"{exp_rec_rows} rows/page for index_shards={self.index_shards}"
            )
        k_scales = []
        for L in spec.dsa_layers:
            attn = getattr(model.model.layers[L].self_attn, "attn_mqa", None)
            ks = getattr(attn, "k_scale_float", None)
            k_scales.append(1.0 if ks is None else float(ks))
        self.k_scales = torch.tensor(k_scales, dtype=torch.float32, device=device)
        self.role_tensor = torch.tensor([rank], dtype=torch.int32, device=device)

        nw, n_moe = len(R.PACKED_ORDER), len(self.experts) // len(R.EXPERT_LISTS)
        # tok, pos, meta, tab, srow, ckrow, k_scales, init_streams, role_tensor
        n_lead = 9
        pool0 = n_lead + nw

        def export(name, fn, in_specs, out_specs, donate=(), aliases=None):
            out_sh = tuple(NamedSharding(mesh, s) for s in out_specs)
            jit_fn = jax.jit(
                fn, donate_argnums=donate, keep_unused=True, out_shardings=out_sh
            )
            key = pallas_impl._get_kernel_invocation_key(name, [], {"donate": donate})
            call = _CpuExportJaxCallable(
                name=name,
                jit_fn=jit_fn,
                trace_key=key,
                mesh=mesh,
                input_partition_specs=tuple(in_specs),
                static_argnums=(),
                donate_argnums=donate,
                input_output_aliases=aliases or {},
            )
            call.sglang_output_shardings = out_sh
            return call

        self.calls, self.init_streams, self._runs, self._steps = {}, {}, {}, {}
        for b, cfg in self.cfgs.items():
            with tpu_info_for_cpu_export():
                run = R.make_decode(spec, layout, small_map, small_f32_map, mesh, cfg)
            pspec = [s for n in R.POOL_ORDER for s in run.pspec[n]]

            self._runs[b] = run

            def step(tok, pos, meta, tab, srow, ckrow, ks, init, role, *rest, run=run):
                ws, pools = _split_rest(rest, run, nw, n_moe)
                logits, hidden, new = run.shard(
                    tok, pos, meta, tab, srow, ckrow, ks, init, ws, pools, role
                )
                return (logits, hidden) + tuple(p for n in R.OUT_POOLS for p in new[n])

            in_specs = (
                [P()] * 7
                + [P(None, None), P(D.AXIS)]
                + [run.wspec[n] for n in R.PACKED_ORDER]
                + pspec
                + [s for n in R.EXPERT_LISTS for s in run.wspec[n]]
            )
            # Only the raw / records pools are donated and returned (XLA scatters into
            # them); the kernels write the nope and KDA pools in place.
            outs = [
                pool0 + i
                for i, n in enumerate(n for n in R.POOL_ORDER for _ in run.pspec[n])
                if n in R.OUT_POOLS
            ]
            out_specs = [P(None, None)] * 2 + [
                s for n in R.OUT_POOLS for s in run.pspec[n]
            ]
            self._steps[b] = (step, in_specs, out_specs)
            self.calls[b] = export(
                f"jax_glm_flash_mk_L{max_len}_q{n_query}_b{b}",
                step,
                in_specs,
                out_specs,
                donate=tuple(outs),
                aliases={a: 2 + i for i, a in enumerate(outs)},
            )
            self.init_streams[b] = torch.zeros(
                (cfg.rows * spec.hc_mult, spec.hidden_size),
                dtype=torch.bfloat16,
                device=device,
            )
        # One program per bucket that also builds the SMEM inputs from serving's tensors
        # (no separate step-inputs op and launch); the op path is its fallback.
        self.fused = True
        self.fcalls, self.vcalls = self._export_fused(
            export, mesh, n_query, max_len, nw
        )
        # Set when the radix cache is on: only then does serving snapshot KDA state.
        self.radix_snapshots = False
        # Also the fallback of the fused path (split batches, unexpected input shapes).
        self._warmup_step_inputs(device)
        # Per bucket, the resolved kernel launch (see `_invoke`).
        self._launch = {}
        # MTP verifies run whole on the kernel (run_verify), not through the forward.
        self.kernel_verify = self.Q > 1
        self._tables = _ReadPageTable(full, self.pages_per_seq, tile)
        self.kernel_verifies = 0
        # Set when run_verify declined, so the forward does not decide again.
        self._declined = False
        # The compiled forward's HiCache reload gate (set by the hook).
        self.wait_hicache_reload = None

    def _export_fused(self, export, mesh, n_query, max_len, n_weights):
        """Per bucket, the fused step program from a forward's tokens and positions, and
        (with MTP) the verify program from the draft's tensors; serving pads a decode
        batch to a compiled batch size, so a step's request count is a bucket."""
        from jax.sharding import PartitionSpec as P

        from sglang_tpu.megakernels.glm_flash_megakernel.kernel import runner as R

        tabs = self._step_input_tables()
        has_v2p = tabs["v2p"] is not None
        has_offsets = tabs["read_offsets"] is not None
        n_lead = 5 + has_v2p + has_offsets
        keys = ("window_start", "checkpoint_width", "raw_ring_pages_cnt", "meta_head")
        fcalls, vcalls = {}, {}
        for b in self.cfgs:
            run = self._runs[b]
            inner_step, k_specs, k_out = self._steps[b]
            static = dict(
                q=n_query,
                bucket=b,
                pages_per_seq=self.pages_per_seq,
                **{k: tabs[k] for k in keys},
            )
            step = _fused_step(
                inner_step,
                mesh,
                k_specs,
                k_out,
                has_v2p=has_v2p,
                has_offsets=has_offsets,
                static=static,
            )

            def program(name, fn, lead):
                # Leading tensors, k_scales, init_streams, role, then weights and pools.
                pool0 = lead + 3 + n_weights
                outs = [
                    pool0 + i
                    for i, pool in enumerate(
                        n for n in R.POOL_ORDER for _ in run.pspec[n]
                    )
                    if pool in R.OUT_POOLS
                ]
                return export(
                    name,
                    fn,
                    [P()] * lead + list(k_specs[6:]),
                    k_out,
                    donate=tuple(outs),
                    aliases={a: 2 + i for i, a in enumerate(outs)},
                )

            fcalls[b] = program(
                f"jax_glm_flash_mk_f_L{max_len}_q{n_query}_n{b}", step, n_lead
            )
            if n_query > 1:
                vcalls[b] = program(
                    f"jax_glm_flash_mk_v_L{max_len}_q{n_query}_n{b}",
                    _verify_step(step),
                    n_lead + 1,
                )
        return fcalls, vcalls

    def handles(self, forward_batch, input_ids) -> bool:
        mode = forward_batch.forward_mode
        if self.Q > 1:
            if not mode.is_target_verify():
                return False
        elif not (mode.is_decode() and forward_batch.spec_info is None):
            return False
        return self._eligible(
            forward_batch.batch_size,
            input_ids.shape[0],
            forward_batch.seq_lens_cpu,
            self._top_k_output(forward_batch),
        )

    def _eligible(self, bs: int, num_ids: int, seq_lens_cpu, top_k_output) -> bool:
        if bs < 1 or bs > self.max_req or num_ids != bs * self.Q:
            return False
        # A request longer than the kernel's page table continues on the model.
        if (
            seq_lens_cpu is not None
            and int(seq_lens_cpu[:bs].max()) + self.Q > self.max_len
        ):
            return False
        # A distributed top-k verify stays on the model: the kernel returns full logits.
        if top_k_output:
            return False
        return True

    def run_verify(
        self,
        *,
        bonus_tokens,
        draft_tokens,
        seq_lens,
        req_pool_indices,
        req_pool_indices_cpu,
        seq_lens_cpu,
        top_k_output: bool,
    ):
        """A whole MTP verify on the kernel, launched from the draft's tensors: the
        verify's LogitsProcessorOutput, or None when the model's forward takes it."""
        bs = req_pool_indices.shape[0]
        if not self.kernel_verify or bs not in self.vcalls:
            return None  # the forward decides
        if not self._eligible(bs, bs * self.Q, seq_lens_cpu, top_k_output):
            self._declined = True
            return None
        self._wait_kv_loads()
        tab = self._tables.get(req_pool_indices_cpu, seq_lens_cpu, seq_lens.device)
        lead = (bonus_tokens, draft_tokens, seq_lens, tab, req_pool_indices)
        out = self._invoke(("v", bs), self.vcalls[bs], self._fused_args(lead, bs))
        if out is None:
            logger.warning(
                "GLM-Flash megakernel: verify inputs of %d requests differ from the "
                "verify program's; verifies run through the forward from now on",
                bs,
            )
            self.kernel_verify = False
            return None
        self.kernel_verifies += 1
        # The program's rows are exactly the bucket's: no views (each costs a program).
        return self._logits_output(*out[:2])

    def prepare_commit(self, *, req_pool_indices, seq_lens, track_indices_cpu) -> None:
        """The linear backend's verify metadata the MTP commit reads (state slots,
        checkpoint windows), as a verify forward's preparation leaves it."""
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        self._lin.init_forward_metadata(
            SimpleNamespace(
                seq_lens=seq_lens,
                req_pool_indices=req_pool_indices,
                forward_mode=ForwardMode.TARGET_VERIFY,
                spec_info=SimpleNamespace(num_tokens_per_req=self.Q),
                mamba_track_mask=None,
                mamba_track_indices=track_indices_cpu,
            )
        )

    def take_declined(self) -> bool:
        """Whether `run_verify` left the coming verify forward to the model."""
        declined, self._declined = self._declined, False
        return declined

    def _wait_kv_loads(self) -> None:
        """What the model's forward does first: land deferred HiCache reload commits
        and wait for the reload's scatters."""
        self._pool.tpu_commit_pending_loads()
        if self.wait_hicache_reload is not None:
            self.wait_hicache_reload()

    def _fused_mismatch(self, bs: int) -> None:
        logger.warning(
            "GLM-Flash megakernel: step inputs of %d requests differ from the "
            "fused program's; building them by op from now on",
            bs,
        )
        self.fused = False

    @staticmethod
    def _top_k_output(forward_batch) -> bool:
        from sglang.srt.model_executor.forward_batch_info import LogitsOutputMode

        return forward_batch.logits_output_mode is LogitsOutputMode.DISTRIBUTED_TOP_K

    def _bucket(self, bs: int) -> int:
        return min(b for b in self.cfgs if b >= bs)

    def _calls(self, bs: int) -> list[tuple[int, int]]:
        """(first request, count) of each kernel call covering `bs` requests."""
        out, b0 = [], 0
        while b0 < bs:
            n = min(self.call_req, bs - b0)
            out.append((b0, n))
            b0 += n
        return out

    def _step_input_tables(self):
        """(slot map, virtual->physical slot table, checkpoint read offsets) and the
        window constants the input program reads."""
        mamba = self._mamba
        return dict(
            slot_map=self._req_pool.req_index_to_mamba_index_mapping,
            v2p=self._lin._state_ids.read_v2p,
            read_offsets=mamba.checkpoint_read_offsets,
            window_start=mamba.window_start or 0,
            checkpoint_width=mamba.checkpoint_width,
            raw_ring_pages_cnt=self.raw_ring_pages_cnt,
            meta_head=self._meta_head,
        )

    def _warmup_step_inputs(self, device) -> None:
        """Compile the input program for every call size; the Dynamo tracer refuses
        to recompile at serving time, and the inputs are sliced so only n matters."""
        Q = self.Q
        zeros = lambda *shape, dtype=torch.int64: torch.zeros(
            shape, dtype=dtype, device=device
        )
        # Dynamo guards grad mode: trace as the verify path calls it (no_grad).
        for n in range(1, self.call_req + 1):
            with torch.no_grad():
                warmup_compiled_op(
                    _step_inputs_op,
                    zeros(n * Q),
                    zeros(n * Q),
                    zeros(n * self.pages_per_seq, dtype=torch.int32),
                    zeros(n),
                    q=Q,
                    bucket=self._bucket(n),
                    pages_per_seq=self.pages_per_seq,
                    **self._step_input_tables(),
                )

    def precompile(self, batch_sizes) -> None:
        """Run the bucket of each warm-up batch size once on zero inputs, so its program
        compiles with the rest of the server's warm-up and not at its first step (the
        32-row bucket takes ~15 min). Nothing is live at startup, so the rows the calls
        write (page 0, state slot 0) are harmless."""
        device = self.k_scales.device
        Q, pps = self.Q, self.pages_per_seq
        if self.fused:
            try:
                self._precompile_fused(device)
                return
            except Exception:  # noqa: BLE001
                logger.exception(
                    "GLM-Flash megakernel: fused step program failed; inputs by op"
                )
                self.fused = self.kernel_verify = False
                self._launch.clear()
        buckets = sorted(
            {self._bucket(min(n, self.call_req)) for n in batch_sizes if n >= 1}
        )
        for b in buckets:
            t0 = time.perf_counter()
            with torch.no_grad():
                zeros = lambda *shape, dtype=torch.int64: torch.zeros(
                    shape, dtype=dtype, device=device
                )
                tok, pos, meta, tab, srow, ckrow = _step_inputs_op(
                    zeros(b * Q),
                    zeros(b * Q),
                    zeros(b * pps, dtype=torch.int32),
                    zeros(b),
                    q=Q,
                    bucket=b,
                    pages_per_seq=pps,
                    **self._step_input_tables(),
                )
                inputs = (
                    tok,
                    pos,
                    meta,
                    tab,
                    srow,
                    ckrow,
                    self.k_scales,
                    self.init_streams[b],
                    self.role_tensor,
                )
                out = self._invoke(
                    b,
                    self.calls[b],
                    (*inputs, *self.weights, *self.pool_list, *self.experts),
                )
                out[0][:1].cpu()  # materialize: the compile and the run happen here
            logger.info(
                "GLM-Flash megakernel: bucket %d x %d rows compiled in %.0f s",
                b,
                Q,
                time.perf_counter() - t0,
            )

    def _precompile_fused(self, device) -> None:
        """Every request count's fused program (with MTP, its verify program), on zero
        inputs shaped as serving's."""
        Q, pps = self.Q, self.pages_per_seq
        zeros = lambda *shape, dtype=torch.int64: torch.zeros(
            shape, dtype=dtype, device=device
        )
        for n in self.vcalls or self.fcalls:
            t0 = time.perf_counter()
            table, req = zeros(n * pps, dtype=torch.int32), zeros(n)
            if self.vcalls:
                key, call = ("v", n), self.vcalls[n]
                lead = (zeros(n), zeros(n, Q - 1), zeros(n), table, req)
            else:
                key, call = ("f", n), self.fcalls[n]
                lead = (zeros(n * Q), zeros(n * Q), table, req)
            with torch.no_grad():
                out = self._invoke(key, call, self._fused_args(lead, n))
                out[0][:1].cpu()  # materialize: the compile and the run happen here
            logger.info(
                "GLM-Flash megakernel: %s %d x %d rows (bucket %d) compiled in %.0f s",
                "verify" if self.vcalls else "fused",
                n,
                Q,
                self._bucket(n),
                time.perf_counter() - t0,
            )

    def _fused_args(self, lead, n):
        """A fused program's arguments after its own leading tensors."""
        tabs = self._step_input_tables()
        lead = [*lead, tabs["slot_map"]]
        lead += [t for t in (tabs["v2p"], tabs["read_offsets"]) if t is not None]
        return (
            *lead,
            self.k_scales,
            self.init_streams[self._bucket(n)],
            self.role_tensor,
            *self.weights,
            *self.pool_list,
            *self.experts,
        )

    def _step_inputs(
        self, input_ids, positions, forward_batch, b0: int, n: int, bucket: int
    ):
        """The kernel's SMEM inputs for requests [b0, b0 + n), padded to `bucket` requests."""
        Q, pps = self.Q, self.pages_per_seq
        rows = bucket * Q
        r0, r1 = b0 * Q, (b0 + n) * Q
        # Views at offset 0 for the first call; later calls of a split batch clone.
        tab = self._full.forward_metadata.page_indices[b0 * pps : (b0 + n) * pps]
        with torch.no_grad():
            tok, pos, meta, tab, srow, ckrow = _step_inputs_op(
                input_ids[r0:r1],
                positions[r0:r1],
                tab,
                forward_batch.req_pool_indices[b0 : b0 + n],
                q=Q,
                bucket=bucket,
                pages_per_seq=pps,
                **self._step_input_tables(),
            )
        assert ckrow.shape[0] == rows, (ckrow.shape, rows)
        return (
            tok,
            pos,
            meta,
            tab,
            srow,
            ckrow,
            self.k_scales,
            self.init_streams[bucket],
            self.role_tensor,
        )

    def _decode_snapshot(self, forward_batch):
        """Radix snapshot after a decode step: the slot's committed row into its track
        slot, as the GDN backend's decode op does. The mask is a host tensor on TPU."""
        mask = forward_batch.mamba_track_mask
        if mask is None or not bool(mask.any()):
            return
        from sglang_tpu.mamba_state_copy import compiled_state_copy, copy_bucket_size

        slots, _ = self._lin._slot_indices(forward_batch.req_pool_indices)
        dst = self._lin._translate_mamba_indices(forward_batch.mamba_track_indices)
        dst = torch.where(mask.to(dst.device), dst, torch.zeros_like(dst)).to(
            torch.int32
        )
        src = slots.to(torch.int32)
        bucket = copy_bucket_size(src.shape[0])
        count = torch.tensor([src.shape[0]], dtype=torch.int32, device=src.device)
        compiled_state_copy()(
            self._mamba._copy_states(),
            _pad(src, bucket),
            _pad(dst, bucket),
            count,
        )

    def _invoke(self, key, call, args: tuple):
        """One kernel call. After the first, skip the export wrapper's per-call argument
        validation and kernel lookup over ~220 arguments, and rebind the 22 donated pools
        (metadata only) instead of copy_ dispatches: host time the step waits on."""
        import jax
        from torch_tpu._internal.pallas import pallas as pallas_impl

        launch = self._launch.get(key)
        # The fused program's leading tensors (serving's own) must keep their compiled form.
        lead = args[
            : len(args) - len(self.weights) - len(self.pool_list) - len(self.experts)
        ]
        sig = tuple((tuple(t.shape), t.dtype) for t in lead) if self.fused else None
        if launch is None:
            # The fused program takes serving's int64 tensors: export it with x64.
            with jax.enable_x64(self.fused):
                out = call(*args)
            ikey = pallas_impl._get_kernel_invocation_key(
                call.trace_key, args, {}, call.static_argnums
            )
            shapes, tree = call.output_shapes[ikey]
            native = f"{ikey};mlir={call.kernel_key_to_mlir_fingerprint[ikey]}"
            devices = [int(d.id) for d in call.mesh.devices.flat]
            self._launch[key] = (call, native, shapes, tree, devices, sig)
            return out
        call, native, shapes, tree, devices, sig0 = launch
        if sig != sig0:
            return None
        results = pallas_impl.tpu_torch_pallas.call_custom_kernel(
            call.name,
            native,
            inputs=list(args),
            output_shapes=shapes,
            donate_argnums=call.donate_argnums,
            device_assignment=devices,
        )
        for i, o in call.input_output_aliases.items():
            _rebind(args[i], results[o])
        return tree.unflatten(results)

    def forward(self, input_ids, positions, forward_batch):
        bs = forward_batch.batch_size
        outs = [[], []]  # logits, hidden
        if self.fused and bs in self.fcalls:
            # The program is compiled for exactly bs requests' rows (views cost a launch).
            tab = self._full.forward_metadata.page_indices
            if tab.shape[0] != bs * self.pages_per_seq:
                tab = tab[: bs * self.pages_per_seq]
            req = forward_batch.req_pool_indices
            if req.shape[0] != bs:
                req = req[:bs]
            lead = (input_ids, positions, tab, req)
            out = self._invoke(("f", bs), self.fcalls[bs], self._fused_args(lead, bs))
            if out is None:
                self._fused_mismatch(bs)
            else:
                for j in range(2):
                    outs[j].append(out[j][: bs * self.Q])
        # A batch beyond one call's rows runs as several calls (each streams the weights).
        for b0, n in self._calls(bs) if not outs[0] else ():
            bucket = self._bucket(n)
            inputs = self._step_inputs(
                input_ids, positions, forward_batch, b0, n, bucket
            )
            out = self._invoke(
                bucket,
                self.calls[bucket],
                (*inputs, *self.weights, *self.pool_list, *self.experts),
            )
            for j in range(2):
                outs[j].append(out[j][: n * self.Q])
        logits, hidden = (torch.cat(o) if len(o) > 1 else o[0] for o in outs)
        if self.radix_snapshots and self.Q == 1:
            self._decode_snapshot(forward_batch)
        return self._logits_output(logits, hidden)

    def _logits_output(self, logits, hidden):
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput

        if logits.shape[1] != self.vocab:
            logits = logits[:, : self.vocab]
        return LogitsProcessorOutput(next_token_logits=logits, hidden_states=hidden)
