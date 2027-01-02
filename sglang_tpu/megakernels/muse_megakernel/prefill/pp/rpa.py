# SPDX-License-Identifier: Apache-2.0
"""Batched RPA of the PP-stage prefill: every head on one device, the wrapper's q / output
layouts, the SP + TP prefill's tile options.

prefill/sptp/rpa.py minus transposed_out_tok: the token-major output slot holds one rank's
heads (2 KV heads), not the 16 a PP stage runs. Options and blocks are read from the
environment so a microbenchmark job can A/B them:

    MUSE_PP_RPA_OPTS    comma list out of no_max,skip_pad_q,transposed_tri,guard_new_kv,
                        transposed,skip_full_tile_mask,exp2_softmax,ones_v
                        (default: the PP8 serving prefill's set, DEFAULT_OPTS)
    MUSE_PP_RPA_BLOCKS  bq:bkv of global layers, optionally :bq:bkv of window layers
                        (default 256:768:256:256; 0:0 = calculate_block_sizes)
    MUSE_PP_RPA_NBUF    q / output block buffers (default 2; 0 = computed)
"""

import dataclasses
import functools
import math
import os

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu

from sglang_tpu.attention.pallas.batched_rpa import configs, kernel, schedule
from sglang_tpu.attention.pallas.batched_rpa.wrapper import (
    calculate_block_sizes,
    prepare_inputs,
    prepare_outputs,
)
from sglang_tpu.megakernels.muse_megakernel.prefill.sptp.rpa import new_kv

# The PP8 serving prefill's set. Measured at tp 1 (2 layers, 1 global, 4096 rows after 172K,
# JAX 0.10.2): 86.9 ms; sptp's set (transposed_tri and guard_new_kv in place of exp2_softmax
# and ones_v) 219.5 ms; this set plus transposed_tri alone 220.3 ms.
DEFAULT_OPTS = "transposed,skip_full_tile_mask,no_max,skip_pad_q,exp2_softmax,ones_v"
# The kernel's q / output block buffers hold every KV head (16 at tp 1, 2 per sptp rank):
# sptp's 1024:1024 / 512:512 need 118 MiB of the 64 MiB VMEM here. 256:768 is the PP8 serving
# prefill's global block. transposed_tri covers at most 4 masked tile offsets (multiples of
# gcd(bq, bkv)): the computed window block (128:512) has 8, 256:256 has 2. 0:0 = computed.
DEFAULT_BLOCKS = "256:768:256:256"
# q / output block buffers: each holds bq rows of every KV head (8 MiB at bq 256). The
# default 3 puts the 256:768 kernel at 67.7 MiB; 2 is the PP8 serving prefill's setting
# (SGLANG_TPU_FORCE_RPA_PREFILL_BLOCKS=256:32:768:2). 0 = the computed count.
DEFAULT_NBUF = "2"
# The PP8 serving prefill's window block. Stage step at 172K (v1, 6 window layers): 256:256
# 203.7 ms, 128:512 199.2, computed 198.9, 256:512 203.1 (128:512 was also ahead of
# 128:256, 128:1024 and 256:512 for the kernel alone). v0 took 256:256 for transposed_tri,
# which is off.
WINDOW_BLOCKS_TUNED = (128, 512)
_KNOWN = (
    "transposed",
    "skip_full_tile_mask",
    "no_max",
    "skip_pad_q",
    "transposed_tri",
    "guard_new_kv",
    "exp2_softmax",
    "ones_v",
)


def rpa_env() -> tuple:
    """(options, blocks) from the environment: the jit cache key of pp_attention."""
    opts = tuple(
        sorted(o for o in os.environ.get("MUSE_PP_RPA_OPTS", DEFAULT_OPTS).split(",") if o)
    )
    bad = [o for o in opts if o not in _KNOWN]
    if bad:
        raise ValueError(f"MUSE_PP_RPA_OPTS: unknown {bad}; known {_KNOWN}")
    b = [int(x) for x in os.environ.get("MUSE_PP_RPA_BLOCKS", DEFAULT_BLOCKS).split(":")]
    if len(b) == 2:
        b += [0, 0]
    if len(b) != 4:
        raise ValueError("MUSE_PP_RPA_BLOCKS: bq:bkv or bq:bkv:swa_bq:swa_bkv")
    kernel_env = tuple(
        sorted((k, v) for k, v in os.environ.items() if k.startswith("SGLANG_TPU_RPA_"))
    )
    kernel_env += (("MUSE_PP_RPA_NBUF", os.environ.get("MUSE_PP_RPA_NBUF", DEFAULT_NBUF)),)
    kernel_env += (("MUSE_PP_RPA_BQC", os.environ.get("MUSE_PP_RPA_BQC", "")),)
    return opts, tuple(b), kernel_env


def pp_attention(q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, distribution, **kw):
    """q [T, Hq, D] bf16, fp8 k / v [T, Hkv, D] -> (o [T, Hq, D] bf16, kv_cache).
    num_q_heads=<Hq>: q is already the kernel's query operand [Hkv, T, G / 2, 2, 128] bf16
    (pad lanes zero, as pp/qkvg.py writes it) and wrapper.prepare_inputs' q relayout is
    skipped.
    raw_out=True: o as the kernel leaves it, [Hkv, T, G / 2, 2, 128] bf16 (prefill/pp/postattn.py
    reads that layout, so no relayout follows the kernel).
    win_blocks=(bq, bkv): the window layers' blocks, unless MUSE_PP_RPA_BLOCKS is set.
    extra_opts=(...): kernel options on top of the environment's set (e.g. guard_new_kv)."""
    return _pp_attention(
        q, k, v, kv_cache, kv_lens, page_indices, cu_q_lens, distribution, env=rpa_env(), **kw
    )


# jitted like the wrapper: one lowered computation per (window, env), not one per layer
@functools.partial(
    jax.jit,
    static_argnames=(
        "sm_scale",
        "sliding_window",
        "env",
        "num_q_heads",
        "raw_out",
        "win_blocks",
        "extra_opts",
    ),
)
def _pp_attention(
    q,
    k,
    v,
    kv_cache,
    kv_lens,
    page_indices,
    cu_q_lens,
    distribution,
    *,
    sm_scale: float,
    sliding_window: int | None,
    env: tuple,
    num_q_heads: int | None = None,
    raw_out: bool = False,
    win_blocks: tuple | None = None,
    extra_opts: tuple = (),
):
    opts, blocks, _ = env
    opts = tuple(sorted(set(opts) | set(extra_opts)))
    prepared = num_q_heads is not None
    hkv = k.shape[1]
    if prepared:
        t, d, hq = k.shape[0], k.shape[2], num_q_heads
        q_prepared, q = q, jax.ShapeDtypeStruct((t, hq, d), q.dtype)
    else:
        t, hq, d = q.shape
    page_size = kv_cache.shape[4]
    vmem = pltpu.get_tpu_info().vmem_capacity_bytes
    model_cfgs = configs.ModelConfigs(
        num_q_heads=hq,
        num_kv_heads=hkv,
        head_dim=d,
        sliding_window=sliding_window,
        sm_scale=sm_scale,
        soft_cap=None,
        mask_value=jnp.finfo(q.dtype).min,
        has_attention_sink=False,
    )
    serve_cfgs = configs.ServingConfigs(
        num_seqs=kv_lens.shape[0],
        num_page_indices=page_indices.shape[0],
        total_q_tokens=t,
        dtype_q=q.dtype,
        dtype_kv=kv_cache.dtype,
        dtype_out=q.dtype,
        page_size=page_size,
        scale_q=None,
        scale_k=1.0,
        scale_v=1.0,
        kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
        cache_only=False,
        skip_kv_write=False,
        return_lse=False,
        cp_group_size=None,
        **{o: True for o in opts},
    )
    _, default_prefill = calculate_block_sizes(model_cfgs, serve_cfgs, vmem)
    bq, bkv = blocks[:2] if sliding_window is None else blocks[2:]
    if sliding_window is not None and win_blocks and "MUSE_PP_RPA_BLOCKS" not in os.environ:
        bq, bkv = win_blocks
    block = default_prefill
    if bq and bkv:
        block = dataclasses.replace(
            default_prefill,
            bq_sz=bq,
            bq_c_sz=math.gcd(bq, default_prefill.bq_c_sz),
            bkv_sz=bkv,
        )
    n_buffer = int(os.environ.get("MUSE_PP_RPA_NBUF", DEFAULT_NBUF))
    if n_buffer:
        block = dataclasses.replace(block, n_buffer=n_buffer)
    # MUSE_PP_RPA_BQC=<n>: the q compute chunk (the serving prefill forces 32:
    # SGLANG_TPU_FORCE_RPA_PREFILL_BLOCKS=256:32:768:2)
    if os.environ.get("MUSE_PP_RPA_BQC"):
        block = dataclasses.replace(block, bq_c_sz=int(os.environ["MUSE_PP_RPA_BQC"]))
    print(
        f"PPMK_RPA_BLOCK window={sliding_window} computed={default_prefill} used={block}",
        flush=True,
    )
    cfgs = configs.RpaConfigs(
        block=block,
        model=model_cfgs,
        serve=serve_cfgs,
        vmem_limit_bytes=vmem,
        mode=configs.RpaCase.MIXED,
    )
    # every sequence in batched RPA's MIXED range (prefill/sptp/rpa.py extend_distribution)
    distribution = jnp.full((3,), distribution[2], jnp.int32)
    cfgs.validate_inputs(
        q=q,
        k=k,
        v=v,
        kv_cache=kv_cache,
        kv_lens=kv_lens,
        page_indices=page_indices,
        cu_q_lens=cu_q_lens,
        distribution=distribution,
        cp_rank=None,
        kv_lens_global=None,
    )
    if prepared:
        q_hbm, new_kv_hbm = q_prepared, new_kv(k, v, page_size)
    else:
        q_hbm, new_kv_hbm = prepare_inputs(
            q,
            k,
            v,
            q.dtype,
            kv_cache.dtype,
            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
            page_size=page_size,
        )
    sched = schedule.generate_rpa_metadata(
        cu_q_lens,
        kv_lens,
        distribution,
        cfgs=cfgs,
        skip_kv_update=False,
        cp_rank=None,
        kv_lens_global=None,
    )
    o, kv_cache, _ = kernel.rpa_kernel(
        cu_q_lens,
        kv_lens,
        page_indices,
        sched,
        q_hbm,
        new_kv_hbm,
        kv_cache,
        None,
        cfgs=cfgs,
        lse_hbm=None,
        cp_rank=None,
        kv_lens_global=None,
    )
    if raw_out:
        return o, kv_cache
    o = prepare_outputs(o)[:, :, : hq // hkv, :d]
    return o.swapaxes(1, 0).reshape(t, hq, d), kv_cache
