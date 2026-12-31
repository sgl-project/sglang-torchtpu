# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 Layout-2 whole-draft megakernel: the serving program (JAX side).

One program per (static config, batch-size bucket bs in DRAFT_BATCH_SIZES), run as one
custom op (``l2_draft_mk``) inside the direct-compiled Draft PJRT program: per
device, inside one ``shard_map`` over the TP8 ("model",) mesh,

  1. ``draft_call`` of ``kernels/l2_mk_draft.py``: entry embedding expand, all 3
     DSpark MoE stages (ratio-0 non-causal SWA-128 attention with read-only SWA
     pools, BF16 wo_a in 2 halves, FP8 wo_b + 1a RS+AG, K-10, 128-expert top-3
     router + EP4xTP2 local expert loop + 1b mk_combine1 with empty-rank flush),
     final mHC exit + norm, FP8 LM head GEMM, and 5-step greedy Markov walk ->
     ``(drafts [bs, 5] i32, kv [3, T, 512] bf16)``;
  2. the local writer (``kernels/l2_mk_writer.write_segment_rows``): writes the
     3 stages' new SWA rows into the 3 donated pools after an optimization barrier.
     The remote-DMA megakernel itself aliases nothing (F-0134).

Every operand is each device's local tensor (``P("model")`` on dim 0, as
``l2_mk_program``); the rank is an input, never ``lax.axis_index``. No torch
import here, so the program builds and AOT-exports on a CPU host.
"""

# PEP 563 stays off: the export path reads real jax.Array annotations elsewhere.

from typing import NamedTuple, Optional

from sglang_tpu.models.deepseek_v41.kernels import l2_mk_draft as mk

WORLD = mk.WORLD
HIDDEN = mk.HIDDEN
MULT = mk.MULT
HEAD_DIM = mk.HEAD_DIM
Q_RANK = mk.Q_RANK
N_STAGES = mk.N_STAGES
GAMMA = mk.GAMMA
ROWS_PER_REQUEST = mk.ROWS_PER_REQUEST
DRAFT_BATCH_SIZES = (1, 2, 3, 4, 6, 8)
DRAFT_ROWS = tuple(bs * ROWS_PER_REQUEST for bs in DRAFT_BATCH_SIZES)
WRITERS = ("pallas_rmw", "xla", "sparsecore")

BIG_WEIGHTS = mk.STAGE_BIG_NO_SWA
SMALL_WEIGHTS = mk.SMALL_WEIGHTS
SMALL_LAYOUT = mk.SMALL_LAYOUT
SMALL_LANES = mk.SMALL_LANES
EXPERT_TABLES = mk.EXPERT_TABLES
HEAD_DTYPES = mk.HEAD_DTYPES
HEAD_WEIGHTS = ("lm_w", "lm_scale", "mk_w2", "mk_w1_full")
HEAD_WEIGHTS_BF16 = ("lm_w", "mk_w2", "mk_w1_full")

STAGE_WEIGHTS = (
    "attn_mix",
    "attn_scale",
    "attn_base",
    "attn_norm",
    "wq_a",
    "wq_a_s",
    "wkv",
    "wkv_s",
    "q_norm",
    "kv_norm",
    "wq_b",
    "wq_b_s",
    "sink",
    "wo_a",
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

STEP_OPERANDS = (
    "rank",
    "embeds",
    "prev",
    "positions",
    "rope_table",
    "inv_rope",
    "starts",
    "swa_meta",
    "swa_bounds",
    "swa_records",
    "n_live",
)


class DraftStatic(NamedTuple):
    """Static configuration selecting one compiled draft megakernel program."""

    n_stages: int
    sm_scale: float
    routed_scale: float
    rms_eps: float
    hc_eps: float
    sinkhorn: int
    norm_eps: float
    qa_eps: float
    final_norm_eps: float
    writer: str = "pallas_rmw"
    stacked: bool = True
    strided: bool = True
    head_dtype: str = "fp8"
    vmem_mib: Optional[int] = None

    @property
    def tag(self) -> str:
        vm = "" if self.vmem_mib is None else f"_v{self.vmem_mib}"
        st = "" if self.strided else "_nostride"
        hd = "" if self.head_dtype == "fp8" else f"_{self.head_dtype}"
        return f"L{self.n_stages}_{self.writer}{hd}{st}{vm}"


def parse_writer(value: Optional[str]) -> str:
    writer = (value or "pallas_rmw").strip().lower()
    if writer not in WRITERS:
        raise ValueError(
            f"SGLANG_TPU_DSV41_L2_DRAFT_MK_WRITER={value!r}: expected one of {WRITERS}"
        )
    return writer


def boot_reason(
    *,
    enabled: bool,
    attn_tp: int,
    attn_dp: int,
    tp: int,
    pp: int,
    ep: int,
    local_expert_moe: bool,
    fused_ep: bool,
    tp8_layout: bool,
    device_kind: str,
) -> Optional[str]:
    """Process-wide conditions for engaging the Layout-2 draft megakernel."""
    checks = (
        (enabled, "flag_off"),
        (attn_tp == WORLD, f"attn_tp={attn_tp}"),
        (attn_dp == 1, f"attn_dp={attn_dp}"),
        (tp == WORLD and pp == 1, f"tp={tp},pp={pp}"),
        (tp8_layout, "tp8_layout_off"),
        (local_expert_moe and not fused_ep, "local_expert_moe_off"),
        (ep == 4, f"ep={ep}"),
        (device_kind == "TPU7x", f"device={device_kind}"),
    )
    for ok, why in checks:
        if not ok:
            return why
    return None


def bs_reason(bs: int, width: int) -> Optional[str]:
    if width != ROWS_PER_REQUEST:
        return f"width={width}"
    if bs not in DRAFT_BATCH_SIZES:
        return f"bs={bs}"
    return None


def head_weights(head_dtype: str = "fp8") -> tuple:
    if head_dtype == "bf16":
        return HEAD_WEIGHTS_BF16
    if head_dtype == "fp8":
        return HEAD_WEIGHTS
    raise ValueError(f"unsupported draft MK head_dtype={head_dtype!r}: expected one of {HEAD_DTYPES}")


def weight_names(n_stages: int = N_STAGES, head_dtype: str = "fp8") -> tuple:
    names = [f"s{i}.{n}" for i in range(n_stages) for n in BIG_WEIGHTS]
    return tuple(names) + ("slab",) + EXPERT_TABLES + head_weights(head_dtype)


def operand_names(n_stages: int = N_STAGES, head_dtype: str = "fp8") -> tuple:
    pools = tuple(f"s{i}.swa" for i in range(n_stages))
    return STEP_OPERANDS + weight_names(n_stages, head_dtype=head_dtype) + pools


def pool_argnums(n_stages: int = N_STAGES, head_dtype: str = "fp8") -> tuple:
    n = len(operand_names(n_stages, head_dtype=head_dtype))
    return tuple(range(n - n_stages, n))


def build_body(static: DraftStatic, *, interpret: bool = False):
    """Per-device body: ``body(*operands) -> (drafts, *new_pools)``."""
    from sglang_tpu.models.deepseek_v41.kernels.l2_mk_writer import write_segment_rows

    n_stages = static.n_stages
    names = operand_names(n_stages, head_dtype=static.head_dtype)

    def body(*xs):
        ops = dict(zip(names, xs, strict=True))
        pools = [ops[f"s{i}.swa"] for i in range(n_stages)]
        stages = []
        for i in range(n_stages):
            w = {n: ops[f"s{i}.{n}"] for n in BIG_WEIGHTS}
            w["swa"] = pools[i]
            stages.append(w)
        out = mk.draft_call(
            ops["embeds"],
            ops["prev"],
            ops["positions"],
            ops["rope_table"],
            ops["inv_rope"],
            ops["starts"],
            ops["swa_meta"],
            ops["swa_bounds"],
            stages,
            tuple(ops[n] for n in EXPERT_TABLES),
            ops["lm_w"],
            ops.get("lm_scale"),
            ops["mk_w2"],
            ops["mk_w1_full"],
            ops["rank"],
            slab=ops["slab"],
            n_live=ops["n_live"],
            swa_overlay=True,
            experts_stacked=static.stacked,
            sm_scale=static.sm_scale,
            routed_scale=static.routed_scale,
            rms_eps=static.rms_eps,
            hc_eps=static.hc_eps,
            sinkhorn=static.sinkhorn,
            norm_eps=static.norm_eps,
            qa_eps=static.qa_eps,
            final_norm_eps=static.final_norm_eps,
            strided=static.strided,
            head_dtype=static.head_dtype,
            vmem_mib=static.vmem_mib,
            interpret=interpret,
        )
        new_pools = write_segment_rows(
            pools, ops["swa_records"], out.kv, impl=static.writer, interpret=interpret
        )
        return (out.drafts, *new_pools)

    return body


def build_program(static: DraftStatic, mesh, *, interpret: bool = False):
    """``(jit_fn, n_args, donate_argnums, out_shardings)`` over ``mesh`` (axis 'model')."""
    import jax
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    n_stages = static.n_stages
    n_args = len(operand_names(n_stages, head_dtype=static.head_dtype))
    n_out = 1 + n_stages
    donate = pool_argnums(n_stages, head_dtype=static.head_dtype)
    sharded = jax.shard_map(
        build_body(static, interpret=interpret),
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
