# SPDX-License-Identifier: Apache-2.0
"""flywheel-tpu's fused Conv1D + GDN kernel as a torch custom op.

With ``--attention-backend flywheel``, :class:`TpuGDNAttnBackend` runs the GDN
layers of hybrid models (Qwen3.5, Qwen3-Next) on
``flywheel_tpu.fused_conv1d_gdn`` instead of the in-tree Pallas kernel. The
two kernels take the same operands: one call runs conv1d + silu, the q/k
l2norm, the gates and the gated delta rule over a ragged batch, and updates the
per-layer conv and recurrent state pools in place (slot 0 is the null block).
flywheel reads the slot-major conv pool ``[size + 1, K - 1, 1, dim]`` as is.

flywheel's kernel writes no radix-cache snapshots (``track_indices``), so the
backend requires ``--disable-radix-cache`` for hybrid models.
"""

# NOTE: do *not* add ``from __future__ import annotations`` here (see
# attention_gdn_pallas for why custom_jax_kernel needs real annotations).

import logging
from typing import TYPE_CHECKING, Optional

import torch

if TYPE_CHECKING:
    from sglang_tpu.attention_gdn_pallas import TpuGDNAttnBackend

logger = logging.getLogger(__name__)

_OP_NAME = "sglang_tpu_flywheel::gdn_attention"
_flywheel_gdn_op = None


def build_flywheel_gdn_op(backend: "TpuGDNAttnBackend"):
    """The GDN op for ``backend`` on flywheel's kernel, with the in-tree op's
    call signature.

    flywheel's kernel writes no radix-cache snapshots and reads no verify
    windows: the backend is rejected at startup when radix snapshots are on,
    and a call that carries snapshot slots or verify offsets is rejected.
    """
    if backend._extra_buffer_enabled:
        raise ValueError(
            "--attention-backend flywheel runs GDN layers without radix "
            "cache snapshots; add --disable-radix-cache."
        )
    logger.info("Running the linear-attention layers on flywheel-tpu's kernel.")
    custom_op = _register_flywheel_gdn_op()

    def op(
        qkv,
        b,
        a,
        conv_state,
        recurrent_state,
        conv_weight,
        conv_bias,
        a_log,
        dt_bias,
        query_start_loc,
        state_indices,
        distribution,
        seq_lens,
        n_kq,
        n_v,
        d_k,
        d_v,
        kernel_size,
        *,
        batched_only=False,
        prefill_only=False,
        track_indices=None,
        track_end=None,
        read_offsets=None,
        num_spec_tokens=0,
    ):
        # The kernel dispatches on ``distribution``, so it needs no mode flags.
        del batched_only, prefill_only, track_end
        if track_indices is not None or read_offsets is not None or num_spec_tokens:
            raise ValueError(
                "flywheel's GDN kernel takes no radix snapshots or "
                "speculative verify windows."
            )
        return custom_op(
            qkv,
            b,
            a,
            conv_state,
            recurrent_state,
            conv_weight,
            conv_bias,
            a_log,
            dt_bias,
            query_start_loc,
            state_indices,
            distribution,
            seq_lens,
            n_kq,
            n_v,
            d_k,
            d_v,
            kernel_size,
        )

    return op


def _register_flywheel_gdn_op():
    """Register flywheel's fused_conv1d_gdn as a torch custom op, once per process.

    Signature::

        gdn(qkv, b, a, conv_state, recurrent_state, conv_weight, conv_bias,
            a_log, dt_bias, query_start_loc, state_indices, distribution,
            seq_lens, n_kq, n_v, d_k, d_v, kernel_size) -> output

    ``conv_state`` and ``recurrent_state`` are updated in place; the output is
    ``[num_tokens, n_v, d_v]``. ``qkv`` must be bf16.
    """
    global _flywheel_gdn_op
    if _flywheel_gdn_op is not None:
        return _flywheel_gdn_op

    import jax
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention_flywheel import _import_flywheel_attention
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    _import_flywheel_attention()  # The install hint when flywheel-tpu is missing.
    from flywheel_tpu.linear_attention import fused_conv1d_gdn

    def _wrapped(
        qkv: jax.Array,
        b: jax.Array,
        a: jax.Array,
        conv_state: jax.Array,
        recurrent_state: jax.Array,
        conv_weight: jax.Array,
        conv_bias: Optional[jax.Array],
        a_log: jax.Array,
        dt_bias: jax.Array,
        query_start_loc: jax.Array,
        state_indices: jax.Array,
        distribution: jax.Array,
        seq_lens: jax.Array,
        n_kq: int,
        n_v: int,
        d_k: int,
        d_v: int,
        kernel_size: int,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        # The DP-attention pad -1 is not a skip for this kernel; slot 0 is the
        # null block.
        state_indices = jax.numpy.maximum(state_indices, 0)
        with tpu_info_for_cpu_export():
            (new_conv_state, new_recurrent_state), output = fused_conv1d_gdn(
                qkv,
                b,
                a,
                conv_state,
                recurrent_state,
                conv_weight,
                conv_bias,
                a_log,
                dt_bias,
                query_start_loc,
                state_indices,
                distribution,
                seq_lens,
                state_indices,  # read_state_indices: each request reads its slot.
                n_kq=n_kq,
                n_v=n_v,
                d_k=d_k,
                d_v=d_v,
                kernel_size=kernel_size,
            )
        return new_conv_state, new_recurrent_state, output.reshape(-1, n_v, d_v)

    jax_kernel = _torch_pallas.custom_jax_kernel(
        _wrapped,
        name=f"jax_{_OP_NAME}",
        static_argnums=(13, 14, 15, 16, 17),  # n_kq, n_v, d_k, d_v, kernel_size
        donate_argnums=(3, 4),
        input_output_aliases={3: 0, 4: 1},
        warn_deprecated=False,
    )

    # Shapes already compiled, which skip the export guard on the hot path
    # (as in build_gdn_pallas_op).
    exported_shapes: set = set()

    @torch.library.custom_op(
        _OP_NAME,
        mutates_args=("conv_state", "recurrent_state"),
        device_types=["tpu"],
    )
    def custom_op(
        qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_bias: Optional[torch.Tensor],
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        query_start_loc: torch.Tensor,
        state_indices: torch.Tensor,
        distribution: torch.Tensor,
        seq_lens: torch.Tensor,
        n_kq: int,
        n_v: int,
        d_k: int,
        d_v: int,
        kernel_size: int,
    ) -> torch.Tensor:
        args = (
            qkv,
            b,
            a,
            conv_state,
            recurrent_state,
            conv_weight,
            conv_bias,
            a_log,
            dt_bias,
            query_start_loc,
            state_indices,
            distribution,
            seq_lens,
            n_kq,
            n_v,
            d_k,
            d_v,
            kernel_size,
        )
        key = tuple(
            (tuple(t.shape), t.dtype) if isinstance(t, torch.Tensor) else t
            for t in args
        )
        if key in exported_shapes:
            _conv, _rec, output = jax_kernel(*args)
        else:
            # Mosaic lowering queries the TPU again outside _wrapped; see
            # build_gdn_pallas_op for why only the compiling call enters this.
            with (
                tpu_info_for_cpu_export(),
                jax._src.config.export_ignore_forward_compatibility(True),
            ):
                _conv, _rec, output = jax_kernel(*args)
            exported_shapes.add(key)
        return output

    @custom_op.register_fake
    def _(qkv, b, a, conv_state, recurrent_state, *args):
        n_v, d_v = args[9], args[11]
        return qkv.new_empty((qkv.shape[0], n_v, d_v))

    _flywheel_gdn_op = custom_op
    return custom_op
