# SPDX-License-Identifier: Apache-2.0
"""Kimi Delta Attention (KDA) linear-attention backend for the TPU torch_tpu platform.

Runs Kimi-K3's KDA layers on the fused Conv1D + gated-delta-rule Pallas kernel in
``AttentionMode.KDA`` (per-channel gate, in-kernel gate activation and beta
sigmoid). Metadata, state donation and the export guard are shared with
:class:`TpuGDNAttnBackend`; only the per-layer call differs.
"""

from typing import TYPE_CHECKING, Optional

import torch

from sglang_tpu.attention_gdn_pallas import TpuGDNAttnBackend

if TYPE_CHECKING:
    from sglang.srt.layers.radix_linear_attention import RadixLinearAttention


class TpuKDAAttnBackend(TpuGDNAttnBackend):
    """TPU KDA linear-attention backend backed by the fused Pallas kernel."""

    def _run(
        self,
        layer: "RadixLinearAttention",
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
    ) -> torch.Tensor:
        state_pool = self.req_to_token_pool.mamba_pool
        if state_pool.unified:
            return self._run_unified(layer, mixed_qkv, a, b, state_pool=state_pool)
        layer_cache = self._layer_state(layer.layer_id)
        return self._run_on(
            layer,
            mixed_qkv,
            a,
            b,
            conv_state=layer_cache.conv[0],
            recurrent_state=layer_cache.temporal,
            state_rows_and_offsets=self._state_rows(),
            track_indices=self._track_indices,
        )

    def _run_unified(self, layer, mixed_qkv, a, b, *, state_pool) -> torch.Tensor:
        """Run on the batch's states held in shared DSA pages.

        The conv states run on a dense copy whose rows are 0 null, 1..B the
        requests' slots and B+1..2B their tracking slots. Rows without a slot
        (row 0, padding, idle tracks) list page -1: the copies skip them, and
        the kernel neither reads nor writes them. When the layer's heads sit
        in one DSA buffer the kernel reads and writes the recurrent states in
        their page rows; otherwise they take the dense copy too.
        """
        if self._read_offsets is not None:
            raise NotImplementedError("unified DSA/KDA pool: no verify checkpoints")
        state_slots = self._state_indices
        batch = state_slots.shape[0]
        rows = torch.arange(1, batch + 1, dtype=torch.int32, device=state_slots.device)
        slots = [state_slots.new_full((1,), -1), state_slots]
        track_rows = None
        if self._track_indices is not None:
            slots.append(torch.where(self._track_end >= 0, self._track_indices, -1))
            track_rows = rows + batch
        units = state_pool.page_units(torch.cat(slots))
        layer_idx = self.req_to_token_pool.mamba_map[layer.layer_id]
        state_rows = (torch.where(state_slots >= 0, rows, state_slots), None)
        paged = state_pool.paged_layer(layer_idx)
        if paged is None:
            conv, rec = state_pool.gather_layer_state(layer_idx, units)
            out = self._run_on(
                layer,
                mixed_qkv,
                a,
                b,
                conv_state=conv,
                recurrent_state=rec,
                state_rows_and_offsets=state_rows,
                track_indices=track_rows,
            )
            state_pool.scatter_layer_state(layer_idx, units, conv, rec)
            return out
        nope, col = paged
        head_pages = units[:, col : col + layer.num_v_heads]
        conv = state_pool.gather_layer_conv(layer_idx, units)
        out = self._run_on(
            layer,
            mixed_qkv,
            a,
            b,
            conv_state=conv,
            recurrent_state=nope,
            state_rows_and_offsets=state_rows,
            track_indices=track_rows,
            recurrent_pages=head_pages[1 : batch + 1],
            track_rec_pages=None if track_rows is None else head_pages[batch + 1 :],
        )
        state_pool.scatter_layer_conv(layer_idx, units, conv)
        return out

    def _run_on(
        self,
        layer,
        mixed_qkv,
        a,
        b,
        *,
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
        state_rows_and_offsets,
        track_indices: Optional[torch.Tensor],
        recurrent_pages: Optional[torch.Tensor] = None,
        track_rec_pages: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        num_tokens = mixed_qkv.shape[0]
        n_v, d_k, d_v = layer.num_v_heads, layer.head_k_dim, layer.head_v_dim
        # Kimi-Linear / Bailing bind [dim, K]; Kimi-K3 binds its depthwise
        # [dim, 1, K] parameter itself.
        conv_weight = layer.conv_weights
        if conv_weight.ndim == 2:
            conv_weight = conv_weight.unsqueeze(1)
        # The kernel takes the raw forget gate [T, n_v * d_k] and raw beta [T, n_v];
        # the model hands them over with leading batch / per-head axes. Fused
        # projections pass split views, and the op reads raw buffers, so make
        # every input dense.
        state_rows, read_offsets = state_rows_and_offsets
        out = self._op(
            mixed_qkv.contiguous(),
            b.reshape(num_tokens, n_v).contiguous(),
            a.reshape(num_tokens, n_v * d_k).contiguous(),
            conv_state,
            recurrent_state,
            conv_weight,
            layer.bias,
            layer.A_log,
            # Per-channel under KDA; Mosaic rejects the flat [n_v * d_k] form.
            layer.dt_bias.reshape(n_v, d_k),
            self._query_start_loc,
            state_rows,
            self._distribution,
            self._kernel_seq_lens(),
            layer.num_k_heads,
            n_v,
            d_k,
            d_v,
            conv_weight.shape[-1],
            True,
            layer.lower_bound,
            batched_only=self._is_decode,
            prefill_only=not self._is_decode,
            # Kimi-K3 passes its fused [q, k, v, g] projection as mixed_qkv.
            fused_qkvg=getattr(layer, "fused_qkvg", False),
            # Kimi-K3 packs conv / dt_bias / A_log into one f32 operand post-load.
            packed_weights=getattr(layer, "packed_kernel_weights", None),
            # Radix snapshot plan; None with the radix cache off.
            track_indices=track_indices,
            track_end=self._track_end,
            read_offsets=read_offsets,
            num_spec_tokens=self._num_spec_tokens,
            recurrent_pages=recurrent_pages,
            track_rec_pages=track_rec_pages,
        )
        # Keep the batch axis: the model squeezes dim 0 after o_norm, which would
        # eat the token axis of a one-token decode.
        return out.view(1, num_tokens, n_v, d_v)
