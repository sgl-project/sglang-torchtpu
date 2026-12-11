# SPDX-License-Identifier: Apache-2.0
"""TPU dLLM denoising step: reduce padded logits on device, update tokens on host (see hooks/dllm.py)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, List

import torch
import torch.nn.functional as F

from sglang_tpu.fused_eager import fused_eager_ops, submit


@torch.no_grad()
def _argmax_and_confidence_device(
    logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(argmax, max softmax prob)`` as ``1 / sum(exp(l - max))``, without a full ``[N, V]`` softmax."""
    with fused_eager_ops(logits.device.type == "tpu") as fused:
        logits_f32 = logits if logits.dtype == torch.float32 else logits.float()
        x = torch.argmax(logits_f32, dim=-1)
        max_val = torch.gather(logits_f32, dim=-1, index=x.unsqueeze(-1))
        denom = torch.exp(logits_f32 - max_val).sum(dim=-1)
        p = torch.reciprocal(denom)
    if fused:
        submit((x, p))
    return x, p


@torch.no_grad()
def warmup_dllm_step(
    bs_buckets: Iterable[int],
    block_size: int,
    vocab_size: int,
    device: str | torch.device,
    *,
    dtype: torch.dtype = torch.float32,
) -> None:
    """Precompile the fused ``(argmax, max_prob)`` tail for every batch bucket."""
    for bs in bs_buckets:
        logits = torch.zeros((bs * block_size, vocab_size), dtype=dtype, device=device)
        x, p = _argmax_and_confidence_device(logits)
        x.cpu()
        p.cpu()


def _extract_argmax_and_confidence_host(
    full_logits: torch.Tensor,
    real_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce padded device logits to ``(x, p)`` and slice ``[:real_rows]`` on host."""
    x_dev, p_dev = _argmax_and_confidence_device(full_logits)
    # Transfer the full padded 1D vectors before slicing so variable real_rows
    # never compiles a TPU slice program.
    x_host = x_dev.cpu()[:real_rows]
    p_host = p_dev.cpu()[:real_rows]
    return x_host, p_host


def _write_back_input_ids(forward_batch: Any, updated_cpu: torch.Tensor) -> None:
    target = forward_batch.input_ids
    flat = updated_cpu.reshape(-1)
    if target.device.type == "cpu":
        if target.data_ptr() != flat.data_ptr():
            target.copy_(flat)
    else:
        target.copy_(flat.to(target.device, non_blocking=True))


@torch.no_grad()
def step_low_confidence_tpu(
    algo: Any,
    forward_batch: Any,
    full_logits: torch.Tensor,
    states: List[Any],
) -> List[bool]:
    """TPU-friendly ``LowConfidence.step`` preserving exact upstream semantics."""
    del states
    batch_size = forward_batch.batch_size
    blk = algo.block_size
    real_rows = batch_size * blk

    x_host, p_host = _extract_argmax_and_confidence_host(full_logits, real_rows)
    x = x_host.view(batch_size, blk)
    confidence = p_host.view(batch_size, blk)

    input_ids_cpu = (
        forward_batch.input_ids
        if forward_batch.input_ids.device.type == "cpu"
        else forward_batch.input_ids.cpu()
    )
    input_ids = input_ids_cpu.view(batch_size, blk)

    block_mask_index = input_ids == algo.mask_id
    prompt_mask = forward_batch.dllm_prompt_mask
    if prompt_mask is not None:
        prompt_mask_cpu = (
            prompt_mask if prompt_mask.device.type == "cpu" else prompt_mask.cpu()
        )
        block_mask_index = torch.where(prompt_mask_cpu, False, block_mask_index)
    done = block_mask_index.sum(dim=1) == 0

    confidence = torch.where(block_mask_index, confidence, -float("inf"))
    transfer_index = confidence > algo.threshold
    has_transfer = transfer_index.sum(dim=1) > 0
    top1_indices = torch.argmax(confidence, dim=1)
    batch_indices = torch.arange(batch_size)
    top1_mask = torch.zeros_like(transfer_index, dtype=torch.bool)
    top1_mask[batch_indices, top1_indices] = True
    transfer_index = torch.where(has_transfer.unsqueeze(-1), transfer_index, top1_mask)

    x = torch.where(block_mask_index, x, input_ids)
    new_input_ids = torch.where(transfer_index, x, input_ids)
    _write_back_input_ids(forward_batch, new_input_ids)
    return done.tolist()


@torch.no_grad()
def step_joint_threshold_tpu(
    algo: Any,
    forward_batch: Any,
    full_logits: torch.Tensor,
    states: List[Any],
) -> List[bool]:
    """TPU-friendly ``JointThreshold.step`` preserving exact upstream semantics."""
    batch_size = forward_batch.batch_size
    blk = algo.block_size
    real_rows = batch_size * blk

    input_ids_cpu = (
        forward_batch.input_ids
        if forward_batch.input_ids.device.type == "cpu"
        else forward_batch.input_ids.cpu()
    )
    input_ids = input_ids_cpu.view(batch_size, blk)

    if algo.penalty_lambda > 0:
        # Non-default path: slice on host so real_b never compiles a TPU slice.
        logits_cpu = (
            full_logits.detach()
            .to("cpu", copy=True)[:real_rows]
            .view(batch_size, blk, -1)
            .float()
        )
        prev_ids = input_ids[:, :-1]
        logits_cpu[:, 1:, :].scatter_(
            dim=2,
            index=prev_ids.unsqueeze(-1),
            src=torch.full_like(
                prev_ids.unsqueeze(-1), -algo.penalty_lambda, dtype=logits_cpu.dtype
            ),
            reduce="add",
        )
        x = torch.argmax(logits_cpu, dim=-1)
        p = torch.gather(
            F.softmax(logits_cpu, dim=-1), dim=-1, index=x.unsqueeze(-1)
        ).squeeze(-1)
    else:
        x_host, p_host = _extract_argmax_and_confidence_host(full_logits, real_rows)
        x = x_host.view(batch_size, blk)
        p = p_host.view(batch_size, blk)

    # vectorized_decoding: one state dict shared by every row.
    if states and "prompt_masks" in states[0]:
        shared = states[0]
        prompt_masks = shared["prompt_masks"]
        if prompt_masks.device.type != "cpu":
            prompt_masks = prompt_masks.cpu()
            shared["prompt_masks"] = prompt_masks
        finished = shared["finished"]
        if finished.device.type != "cpu":
            finished = finished.cpu()
            shared["finished"] = finished
        post_edit_steps = shared["post_edit_steps"]
        if post_edit_steps.device.type != "cpu":
            post_edit_steps = post_edit_steps.cpu()
            shared["post_edit_steps"] = post_edit_steps

        active = ~finished
        mask_pos = input_ids.eq(algo.mask_id) & ~prompt_masks
        has_mask = mask_pos.any(dim=1)

        no_mask_active = active & (~has_mask)
        post_edit_steps.add_(no_mask_active.to(post_edit_steps.dtype))
        exceeded = post_edit_steps > algo.max_post_edit_steps
        finished |= no_mask_active & exceeded

        eligible = active & (~(no_mask_active & exceeded))
        conf_m2t = torch.where(mask_pos, p, float("-inf"))
        m2t = (conf_m2t > algo.threshold) & (eligible & has_mask).view(batch_size, 1)

        hit_any = m2t.any(dim=1)
        need_force = (eligible & has_mask) & (~hit_any)
        best_idx = torch.topk(conf_m2t, k=1, dim=1).indices.squeeze(1)
        rows = torch.arange(batch_size)
        m2t[rows, best_idx] |= need_force

        edit_mask = (~mask_pos) & (~prompt_masks)
        t2t = (p > algo.edit_threshold) & (input_ids != x) & edit_mask
        t2t = t2t & eligible.view(batch_size, 1)

        transfer = m2t | t2t
        any_transfer_row = transfer.any(dim=1)
        finished |= eligible & (~any_transfer_row)

        input_ids.copy_(torch.where(transfer, x, input_ids))
        _write_back_input_ids(forward_batch, input_ids)
        return finished.tolist()

    done: List[bool] = []
    for i in range(batch_size):
        state = states[i]
        if state["finished"]:
            done.append(True)
            continue

        curr_input_ids = input_ids[i]
        curr_prompt_mask = state["prompt_mask"]
        if curr_prompt_mask.device.type != "cpu":
            curr_prompt_mask = curr_prompt_mask.cpu()
            state["prompt_mask"] = curr_prompt_mask

        mask_index = (curr_input_ids == algo.mask_id) & ~curr_prompt_mask
        has_mask = bool(mask_index.any().item())

        mask_transfer_index = torch.zeros_like(mask_index)
        budget_exhausted = False
        if has_mask:
            confidence = torch.where(mask_index, p[i], float("-inf"))
            mask_transfer_index = confidence > algo.threshold
            if not bool(mask_transfer_index.any().item()):
                _, select_index = torch.topk(confidence, k=1)
                mask_transfer_index[select_index] = True
        else:
            state["post_edit_steps"] += 1
            if state["post_edit_steps"] > algo.max_post_edit_steps:
                state["finished"] = True
                budget_exhausted = True

        if not budget_exhausted:
            edit_mask = ~mask_index & ~curr_prompt_mask
            edit_transfer_index = (
                (p[i] > algo.edit_threshold) & (curr_input_ids != x[i]) & edit_mask
            )
            transfer_index = mask_transfer_index | edit_transfer_index
            if bool(transfer_index.any().item()):
                curr_input_ids[transfer_index] = x[i][transfer_index]
            else:
                state["finished"] = True

        done.append(state["finished"])

    _write_back_input_ids(forward_batch, input_ids)
    return done
