# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_L2_VERIFY_MK_L01: layers 0 and 1 of a Layout-2 verify as one
l2_mk_segment call (kernel knob mk_l01; Perf Lab K-25 v24 OPT-101 V-534).

Layer 0 enters from the embedding rows, both layers run ratio-0 (SWA-only)
attention, and layer 1's Engram runs inside the call: its packed MXFP4 lookup
rows (the HBM word lookup, engram_host.staged_packed_rows) are decoded in the
kernel, multiplied by this rank's engram_tp8_split wkv slice (laid out once at
load in the kernel's K' row order, ``wkv_layout``) under layer 0's o-proj
reduce-scatter round, and gated as split_gate_local gates them. The call returns
layer 1's pending MoE output, which l2_verify_mk closes with layer 1's serving
boundary into layer 2, as the unfused layer 1 ends; its SWA rows go to the
call writer (the deferred flush with pallas_rmw_once).

This module holds the pieces without torch-model plumbing: the load-time layout
of the wkv slice, the boot gate and the per-forward Engram operands.
"""

import functools
import logging
from typing import NamedTuple, Optional

import torch

from sglang_tpu.models.deepseek_v41 import l2_mk_program as prog

logger = logging.getLogger(__name__)

SITE = "l2_mk_l01"
# On layer 0: this rank's wkv split slice in the kernel's layout and its column scales.
WKV_ATTR = "_tpu_dsv41_l2_mk_l01_wkv"
SCALE_ATTR = "_tpu_dsv41_l2_mk_l01_wkv_scale"
# kernels/l2_mk_segment's EG_* (no jax import here).
COLS = 24
DIM = 256
RAW_WORDS = DIM // 8  # MXFP4: 32 words/col (8 nibbles/word)
RAW_WORDS_FP8 = DIM // 4  # FP8: 64 words/col (4 bytes/word)
PAYLOAD = COLS * RAW_WORDS  # 768 MXFP4 payload words per row
PAYLOAD_FP8 = COLS * RAW_WORDS_FP8  # 1536 FP8 payload words per row
ROW_WORDS = COLS * (RAW_WORDS + DIM // 32 // 4)  # 816
ROW_WORDS_FP8 = COLS * (RAW_WORDS_FP8 + DIM // 32 // 4)  # 1584
K = COLS * DIM  # 6144
BLOCKS = prog.MULT + 1  # kv = [key 0..3 | value]
PART = prog.HIDDEN // prog.WORLD  # 640


class Operands(NamedTuple):
    """One forward's prog.L01_ENGRAM operands and the call's SegmentStatic.l01."""

    static: tuple  # (eps, clamp_value) for MXFP4, or (eps, clamp_value, "fp8") for FP8
    engram: tuple  # (rows [T * row_words] i32, weight [4, 5120] f32, scales, wkv slice)


@functools.cache
def k_order(mxfp4: bool = True) -> torch.Tensor:
    """The kernel's K' order of a decoded Engram row:
    - MXFP4 (mxfp4=True): K' = 768 j + 32 c + w holds value 8 w + j of column c.
    - FP8 (mxfp4=False): K' = 1536 j + 64 c + w holds value 4 w + j of column c."""
    slabs = 8 if mxfp4 else 4
    raw_words = DIM // slabs
    payload = COLS * raw_words
    kp = torch.arange(K)
    j, lane = kp // payload, kp % payload
    return (lane // raw_words) * DIM + slabs * (lane % raw_words) + j


def wkv_layout(split_weight: torch.Tensor, *, mxfp4: bool = True) -> torch.Tensor:
    """This rank's split slice [6144, 5 * 640] fp8 (slice r of each kv block, in
    block order) -> [5 * 6144, 640]: chunk c = block c's 640 columns, rows in K'
    order. Exact copies (byte gathers)."""
    if tuple(split_weight.shape) != (K, BLOCKS * PART):
        raise ValueError(
            f"Engram wkv split slice {tuple(split_weight.shape)}, expected {(K, BLOCKS * PART)}"
        )
    raw = split_weight.detach().to("cpu").view(torch.uint8)
    out = raw[k_order(mxfp4)].reshape(K, BLOCKS, PART).permute(1, 0, 2).reshape(BLOCKS * K, PART)
    return out.contiguous().view(split_weight.dtype)


def engram_reason(engram, serves_images: bool, *, require_hbm: bool = True) -> Optional[str]:
    """Why an Engram layer cannot run in-kernel (load-time facts), or None."""
    wkv = engram.wkv
    weight = getattr(wkv, "split_weight", None)
    scale = getattr(wkv, "split_scale", None)
    if weight is None or scale is None:
        return "engram_no_tp8_split"
    if tuple(weight.shape) != (K, BLOCKS * PART) or weight.dtype != torch.float8_e4m3fn:
        return f"engram_wkv_slice={tuple(weight.shape)}:{weight.dtype}"
    if scale.numel() != BLOCKS * PART:
        return f"engram_wkv_scale={tuple(scale.shape)}"
    if tuple(engram.q_weight.shape) != (prog.MULT, prog.HIDDEN):
        return f"engram_shape={tuple(engram.q_weight.shape)}"
    embed = engram.embed
    if getattr(embed, "dim", None) != DIM:
        return f"engram_dim={getattr(embed, 'dim', None)}"
    if require_hbm and getattr(embed, "tpu_hbm_op", None) is None:
        return "engram_not_hbm"  # the call takes the HBM word lookup's rows
    if engram.image_token_id is not None and serves_images:
        return "engram_image_tokens"  # the kernel has no image-token mask
    return None


def install(layer0, engram, upload) -> int:
    """The wkv slice in the kernel's layout and its scales on ``layer0`` (bytes)."""
    mxfp4 = bool(getattr(engram.embed, "mxfp4", False))
    wkv = upload(wkv_layout(engram.wkv.split_weight, mxfp4=mxfp4))
    scale = upload(engram.wkv.split_scale.detach().to("cpu").reshape(-1).float())
    setattr(layer0, WKV_ATTR, wkv)
    setattr(layer0, SCALE_ATTR, scale)
    return wkv.numel() * wkv.element_size() + scale.numel() * 4


def refresh(layer0, engram) -> None:
    """After a weight update: rewrite the installed buffers in place."""
    wkv = getattr(layer0, WKV_ATTR, None)
    if wkv is None:
        return
    mxfp4 = bool(getattr(engram.embed, "mxfp4", False))
    wkv.copy_(wkv_layout(engram.wkv.split_weight, mxfp4=mxfp4).to(wkv.device))
    scale = getattr(layer0, SCALE_ATTR)
    scale.copy_(engram.wkv.split_scale.detach().reshape(-1).float().to(scale.device))


def forward_operands(
    host_layer,
    engram,
    forward_batch,
    rows: int,
    gate_weight,
    *,
    require_hbm: bool = True,
    as_exit: bool = False,
):
    """(Operands, None) for this forward, or (None, why): packed rows from the
    forward's staged hash ids (HBM lookup when active, else host-staged rows)."""
    from sglang_tpu.models.deepseek_v41 import engram_host

    if getattr(host_layer, WKV_ATTR, None) is None:
        return None, "no_engram_buffers" if as_exit else "no_l01_buffers"
    if require_hbm:
        if not engram_host.hbm_serves(rows):
            return None, f"engram_hbm_rows={rows}"
    elif (
        getattr(engram.embed, "tpu_hbm_op", None) is not None
        and not engram_host.hbm_serves(rows)
        and getattr(engram.embed, "tpu_host_released", False)
    ):
        return None, f"engram_hbm_rows={rows}"
    _, staged = engram_host.staged_inputs(forward_batch)
    if staged is None or getattr(engram.embed, "tpu_hash_index", None) is None:
        return None, "engram_not_staged"
    mxfp4 = bool(getattr(engram.embed, "mxfp4", False))
    packed = engram_host.staged_packed_rows(engram.embed, rows, COLS, staged)
    if as_exit:
        static = (float(engram.eps), float(engram.clamp_value), "mxfp4" if mxfp4 else "fp8")
    else:
        static = (
            (float(engram.eps), float(engram.clamp_value))
            if mxfp4
            else (float(engram.eps), float(engram.clamp_value), "fp8")
        )
    return (
        Operands(
            static,
            (
                packed.reshape(-1).to(torch.int32),
                gate_weight,
                getattr(host_layer, SCALE_ATTR),
                getattr(host_layer, WKV_ATTR),
            ),
        ),
        None,
    )


def log_boot(
    used: bool,
    why: Optional[str],
    nbytes: int = 0,
    seconds: float = 0.0,
    *,
    mxfp4: bool = True,
    parity: bool = False,
    trow: bool = False,
    exit_layer: Optional[int] = None,
) -> None:
    if used:
        desc = (0.0, 0.0) if mxfp4 else (0.0, 0.0, "fp8")
        knobs = prog.l01_knobs(desc, parity=parity, trow=trow)
        logger.info(
            "[dsv41] site=%s used=True layers=0-1 fmt=%s%s knobs=%s wkv_mib=%.2f build_s=%.1f",
            SITE,
            "mxfp4" if mxfp4 else "fp8",
            f" exit=pre{exit_layer}" if exit_layer is not None else "",
            ",".join(f"{k}={v}" for k, v in knobs),
            nbytes / 2**20,
            seconds,
        )
    else:
        logger.info("[dsv41] site=%s used=False why=%s", SITE, why)
