# SPDX-License-Identifier: Apache-2.0
"""The fused mHC site kernel: hc_pre, hc_post and hc_post fused with the next
hc_pre, reached through hooks/mhc.py.

``register_ops()`` runs before torch.compile traces the model: building a custom
op inside the dynamo trace fails in inspect.signature. Each entry point declines
(returns None) a call the kernel was not validated for, which then takes the
torch path.
"""

import logging
from threading import Lock
from typing import Callable, Optional

import torch

from sglang_tpu.kernels.twoshot_all_reduce import TWOSHOT_ALL_REDUCE_MAX_BYTES

logger = logging.getLogger(__name__)

# Kernel limits: hc_mult = 4, d % 128 == 0 and d <= 4096, post_mult = 2.0, and
# an unfolded hc_fn.
_HC_MULT = 4
_MAX_HIDDEN = 4096
_LANES = 128
_TP8_AR_COLS_ALIGN = 512
# Fused TP8 AR + mHC only for 16 <= T <= 32 tokens (butterfly-only at d=4096,
# e.g. bs=4..8 verify at nextn=3); T < 16 (neutral oneshot) and T > 32 decline
# to the unfused twoshot_all_reduce + mhc_site path (must match
# sglang_tpu/kernels/mhc_all_reduce.py::MHC_AR_TP8_{MIN,MAX}_ROWS).
_TP8_AR_MIN_TOKENS = 16
_TP8_AR_MAX_TOKENS = 32
_POST_MULT = 2.0

_OPS: Optional[tuple[Callable, Callable, Callable]] = None
_AR_OPS: Optional[tuple[Callable, Callable]] = None
_OPS_LOCK = Lock()


def _fallback_tp8_ici_peer_offsets(
    mesh, default: tuple[int, int]
) -> tuple[int, int]:
    """Resolve 1-hop ICI XOR peer offsets from mesh devices when
    ``sglang_tpu.twoshot_all_reduce._resolve_tp8_ici_peer_offsets`` is absent."""
    devs = getattr(mesh, "devices", None)
    if devs is None:
        return default
    try:
        flat = list(devs.flat)
        if len(flat) != 8:
            return default
        dev_ids = [int(d.id) for d in flat]
    except (AttributeError, TypeError, ValueError):
        return default
    coords_by_id: dict[int, tuple[int, ...]] = {}
    for d, did in zip(flat, dev_ids):
        raw_coords = getattr(d, "coords", None)
        if raw_coords:
            coords_by_id[did] = tuple(int(c) for c in raw_coords)
    if all(did in coords_by_id for did in dev_ids):
        coords = [coords_by_id[did] for did in dev_ids]
        if all(coords[r] == coords[r ^ 1] for r in range(8)):
            one_hop = [
                off
                for off in (2, 4, 6)
                if all(
                    sum(abs(a - b) for a, b in zip(coords[r], coords[r ^ off])) == 1
                    for r in range(8)
                )
            ]
            if len(one_hop) == 2:
                return (one_hop[0], one_hop[1])
    if dev_ids == [0, 1, 2, 3, 4, 5, 6, 7]:
        return (2, 4)
    return default


def _can_register_tp8_ar_ops() -> bool:
    """Whether TP8 spans the single-host world with no PP, attention DP, or
    attention CP, matching the TP8 hierarchical all-reduce mesh."""
    try:
        import torch.distributed as dist

        from sglang.srt.runtime_context import get_parallel, get_server_args

        if not dist.is_initialized():
            return False
        parallel = get_parallel()
        if (
            parallel.tp_size != 8
            or parallel.pp_size != 1
            or parallel.attn_dp_size != 1
            or parallel.attn_cp_size != 1
        ):
            return False
        if dist.get_world_size() != 8:
            return False
        server_args = get_server_args()
        if server_args is not None and getattr(server_args, "nnodes", 1) != 1:
            return False
        return True
    except Exception:
        return False


def supports_mhc_site(
    residual: torch.Tensor,
    hc_mult: int,
    *,
    x: Optional[torch.Tensor] = None,
    hc_fn: Optional[torch.Tensor] = None,
    post_mult_value: float = _POST_MULT,
    hc_norm_weight: Optional[torch.Tensor] = None,
    out_norm_weight: Optional[torch.Tensor] = None,
) -> bool:
    """Whether the kernel takes a site over residual [T, hc_mult * d]."""
    if residual.dim() != 2 or hc_mult != _HC_MULT:
        return False
    tokens, width = residual.shape
    d = width // hc_mult
    if (
        tokens == 0
        or residual.device.type != "tpu"
        or residual.dtype != torch.bfloat16
        or d * hc_mult != width
        or d % _LANES
        or d > _MAX_HIDDEN
        or post_mult_value != _POST_MULT
        or hc_norm_weight is not None
    ):
        return False
    if x is not None and (x.shape != (tokens, d) or x.dtype != residual.dtype):
        return False
    mix = (2 + hc_mult) * hc_mult
    if hc_fn is not None and hc_fn.shape != (mix, width):
        return False
    return out_norm_weight is None or out_norm_weight.shape == (d,)


def supports_mhc_ar_tp8(
    residual: torch.Tensor,
    hc_mult: int,
    *,
    x: torch.Tensor,
    hc_fn: Optional[torch.Tensor] = None,
    post_mult_value: float = _POST_MULT,
    hc_norm_weight: Optional[torch.Tensor] = None,
    out_norm_weight: Optional[torch.Tensor] = None,
) -> bool:
    """Whether the fused TP8 AR + mHC kernel accepts this site and payload."""
    if _AR_OPS is None or x is None:
        return False
    if not supports_mhc_site(
        residual,
        hc_mult,
        x=x,
        hc_fn=hc_fn,
        post_mult_value=post_mult_value,
        hc_norm_weight=hc_norm_weight,
        out_norm_weight=out_norm_weight,
    ):
        return False
    d = residual.shape[1] // hc_mult
    payload_bytes = x.numel() * x.element_size()
    return (
        d % _TP8_AR_COLS_ALIGN == 0
        and _TP8_AR_MIN_TOKENS <= x.shape[0] <= _TP8_AR_MAX_TOKENS
        and 0 < payload_bytes <= TWOSHOT_ALL_REDUCE_MAX_BYTES
    )


def register_ops() -> None:
    global _OPS, _AR_OPS
    with _OPS_LOCK:
        need_local = _OPS is None
        need_ar = _AR_OPS is None and _can_register_tp8_ar_ops()
        if not need_local and not need_ar:
            return

        import jax

        from sglang_tpu.kernels.mhc import mhc_site, param_row
        from sglang_tpu.pallas_jax_op import cpu_export_jax_op

        def _gates_like(res, hc):
            tokens = res.shape[0]
            return (
                res.new_empty((tokens, res.shape[1] // hc)),
                res.new_empty((tokens, hc), dtype=torch.float32),
                res.new_empty((tokens, hc * hc), dtype=torch.float32),
            )

        if need_local:
            def _pre(
                res: jax.Array,
                fn: jax.Array,
                base: jax.Array,
                scale: jax.Array,
                norm_weight: Optional[jax.Array],
                hc: int,
                iters: int,
                rms_eps: float,
                hc_eps: float,
                norm_eps: float,
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                return mhc_site(
                    None,
                    res,
                    None,
                    None,
                    fn,
                    param_row(base, scale),
                    hc=hc,
                    iters=iters,
                    rms_eps=rms_eps,
                    hc_eps=hc_eps,
                    norm_weight=norm_weight,
                    norm_eps=norm_eps,
                )

            def _seam(
                x: jax.Array,
                res: jax.Array,
                post: jax.Array,
                comb: jax.Array,
                fn: jax.Array,
                base: jax.Array,
                scale: jax.Array,
                norm_weight: Optional[jax.Array],
                hc: int,
                iters: int,
                rms_eps: float,
                hc_eps: float,
                norm_eps: float,
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
                return mhc_site(
                    x,
                    res,
                    post,
                    comb,
                    fn,
                    param_row(base, scale),
                    hc=hc,
                    iters=iters,
                    rms_eps=rms_eps,
                    hc_eps=hc_eps,
                    norm_weight=norm_weight,
                    norm_eps=norm_eps,
                )

            def _post(
                x: jax.Array,
                res: jax.Array,
                post: jax.Array,
                comb: jax.Array,
                hc: int,
            ) -> jax.Array:
                return mhc_site(
                    x,
                    res,
                    post,
                    comb,
                    None,
                    None,
                    hc=hc,
                    iters=1,
                    rms_eps=0.0,
                    hc_eps=0.0,
                )[0]

            pre = cpu_export_jax_op("sglang_tpu_pallas::mhc_pre", _pre)
            pre.register_fake(
                lambda res, fn, base, scale, norm, hc, *_: _gates_like(res, hc)
            )
            seam = cpu_export_jax_op("sglang_tpu_pallas::mhc_post_pre", _seam)
            seam.register_fake(
                lambda x, res, post, comb, fn, base, scale, norm, hc, *_: (
                    torch.empty_like(res),
                    *_gates_like(res, hc),
                )
            )
            post = cpu_export_jax_op("sglang_tpu_pallas::mhc_post", _post)
            post.register_fake(lambda x, res, *_: torch.empty_like(res))
            _OPS = (pre, seam, post)

        if need_ar:
            from jax.sharding import PartitionSpec as P

            from sglang_tpu.kernels.mhc_all_reduce import (
                DEFAULT_TP8_ICI_PEER_OFFSETS,
                mhc_site_all_reduce_tp8,
            )
            from sglang_tpu.twoshot_all_reduce import _get_mesh

            mesh = _get_mesh(8)
            try:
                from sglang_tpu.twoshot_all_reduce import (
                    _resolve_tp8_ici_peer_offsets,
                )

                ici_peer_offsets = _resolve_tp8_ici_peer_offsets(mesh)
            except ImportError:
                ici_peer_offsets = _fallback_tp8_ici_peer_offsets(
                    mesh, DEFAULT_TP8_ICI_PEER_OFFSETS
                )
            logger.info(
                "Fused TP8 all-reduce + mHC ops enabled (1-hop ICI XOR offsets: %s)",
                ici_peer_offsets,
            )

            def _ar_seam(
                x: jax.Array,
                res: jax.Array,
                post: jax.Array,
                comb: jax.Array,
                fn: jax.Array,
                base: jax.Array,
                scale: jax.Array,
                norm_weight: Optional[jax.Array],
                hc: int,
                iters: int,
                rms_eps: float,
                hc_eps: float,
                norm_eps: float,
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
                if norm_weight is None:
                    def _body(x_, res_, post_, comb_, fn_, base_, scale_):
                        return mhc_site_all_reduce_tp8(
                            x_,
                            res_,
                            post_,
                            comb_,
                            fn_,
                            param_row(base_, scale_),
                            hc=hc,
                            iters=iters,
                            rms_eps=rms_eps,
                            hc_eps=hc_eps,
                            norm_weight=None,
                            norm_eps=norm_eps,
                            ici_peer_offsets=ici_peer_offsets,
                        )

                    return jax.shard_map(
                        _body,
                        mesh=mesh,
                        in_specs=(P("model"),) + (P(),) * 6,
                        out_specs=(P(),) * 4,
                        check_vma=False,
                    )(x, res, post, comb, fn, base, scale)

                def _body_norm(x_, res_, post_, comb_, fn_, base_, scale_, nw_):
                    return mhc_site_all_reduce_tp8(
                        x_,
                        res_,
                        post_,
                        comb_,
                        fn_,
                        param_row(base_, scale_),
                        hc=hc,
                        iters=iters,
                        rms_eps=rms_eps,
                        hc_eps=hc_eps,
                        norm_weight=nw_,
                        norm_eps=norm_eps,
                        ici_peer_offsets=ici_peer_offsets,
                    )

                return jax.shard_map(
                    _body_norm,
                    mesh=mesh,
                    in_specs=(P("model"),) + (P(),) * 7,
                    out_specs=(P(),) * 4,
                    check_vma=False,
                )(x, res, post, comb, fn, base, scale, norm_weight)

            def _ar_post(
                x: jax.Array,
                res: jax.Array,
                post: jax.Array,
                comb: jax.Array,
                hc: int,
            ) -> jax.Array:
                def _body(x_, res_, post_, comb_):
                    return mhc_site_all_reduce_tp8(
                        x_,
                        res_,
                        post_,
                        comb_,
                        None,
                        None,
                        hc=hc,
                        iters=1,
                        rms_eps=0.0,
                        hc_eps=0.0,
                        ici_peer_offsets=ici_peer_offsets,
                    )[0]

                return jax.shard_map(
                    _body,
                    mesh=mesh,
                    in_specs=(P("model"),) + (P(),) * 3,
                    out_specs=P(),
                    check_vma=False,
                )(x, res, post, comb)

            ar_seam = cpu_export_jax_op(
                "sglang_tpu_pallas::mhc_ar_post_pre_tp8",
                _ar_seam,
                mesh=mesh,
                input_partition_specs=(P("model"),) + (P(),) * 12,
                output_partition_specs=(P(),) * 4,
            )
            ar_seam.register_fake(
                lambda x, res, post, comb, fn, base, scale, norm, hc, *_: (
                    torch.empty_like(res),
                    *_gates_like(res, hc),
                )
            )
            ar_post = cpu_export_jax_op(
                "sglang_tpu_pallas::mhc_ar_post_tp8",
                _ar_post,
                mesh=mesh,
                input_partition_specs=(P("model"),) + (P(),) * 4,
                output_partition_specs=(P(),),
            )
            ar_post.register_fake(lambda x, res, *_: torch.empty_like(res))
            _AR_OPS = (ar_seam, ar_post)


def _ops() -> tuple[Callable, Callable, Callable]:
    assert _OPS is not None, "register_ops() must run before the model is traced"
    return _OPS


def _norm_eps(out_norm_weight, out_norm_eps, rms_eps) -> float:
    if out_norm_weight is None:
        return 0.0
    return float(rms_eps if out_norm_eps is None else out_norm_eps)


def hc_pre(
    *,
    x,
    hc_fn,
    hc_scale,
    hc_base,
    hc_mult,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    post_mult_value,
    hc_norm_weight,
    out_norm_weight,
    out_norm_eps,
):
    if not supports_mhc_site(
        x,
        hc_mult,
        hc_fn=hc_fn,
        post_mult_value=post_mult_value,
        hc_norm_weight=hc_norm_weight,
        out_norm_weight=out_norm_weight,
    ):
        return None
    pre, _, _ = _ops()
    layer_input, post, comb = pre(
        x,
        hc_fn,
        hc_base,
        hc_scale,
        out_norm_weight,
        hc_mult,
        sinkhorn_iters,
        float(rms_eps),
        float(hc_eps),
        _norm_eps(out_norm_weight, out_norm_eps, rms_eps),
    )
    return layer_input, comb, post, out_norm_weight is not None


def hc_post(*, x, residual, h_post, h_res, hc_mult):
    if not supports_mhc_site(residual, hc_mult, x=x):
        return None
    _, _, post = _ops()
    tokens = x.shape[0]
    return post(
        x,
        residual,
        h_post.reshape(tokens, hc_mult),
        h_res.reshape(tokens, hc_mult * hc_mult),
        hc_mult,
    )


def hc_post_pre(
    *,
    x,
    residual,
    h_post,
    h_res,
    hc_fn,
    hc_scale,
    hc_base,
    hc_mult,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    post_mult_value,
    out_norm_weight,
    out_norm_eps,
):
    if not supports_mhc_site(
        residual,
        hc_mult,
        x=x,
        hc_fn=hc_fn,
        post_mult_value=post_mult_value,
        out_norm_weight=out_norm_weight,
    ):
        return None
    _, seam, _ = _ops()
    tokens = x.shape[0]
    new_residual, layer_input, post, comb = seam(
        x,
        residual,
        h_post.reshape(tokens, hc_mult),
        h_res.reshape(tokens, hc_mult * hc_mult),
        hc_fn,
        hc_base,
        hc_scale,
        out_norm_weight,
        hc_mult,
        sinkhorn_iters,
        float(rms_eps),
        float(hc_eps),
        _norm_eps(out_norm_weight, out_norm_eps, rms_eps),
    )
    return layer_input, new_residual, comb, post, out_norm_weight is not None


def hc_ar_post(*, x, residual, h_post, h_res, hc_mult):
    if not supports_mhc_ar_tp8(residual, hc_mult, x=x):
        return None
    _, ar_post = _AR_OPS
    tokens = x.shape[0]
    return ar_post(
        x,
        residual,
        h_post.reshape(tokens, hc_mult),
        h_res.reshape(tokens, hc_mult * hc_mult),
        hc_mult,
    )


def hc_ar_post_pre(
    *,
    x,
    residual,
    h_post,
    h_res,
    hc_fn,
    hc_scale,
    hc_base,
    hc_mult,
    rms_eps,
    hc_eps,
    sinkhorn_iters,
    post_mult_value,
    out_norm_weight,
    out_norm_eps,
):
    if not supports_mhc_ar_tp8(
        residual,
        hc_mult,
        x=x,
        hc_fn=hc_fn,
        post_mult_value=post_mult_value,
        out_norm_weight=out_norm_weight,
    ):
        return None
    ar_seam, _ = _AR_OPS
    tokens = x.shape[0]
    new_residual, layer_input, post, comb = ar_seam(
        x,
        residual,
        h_post.reshape(tokens, hc_mult),
        h_res.reshape(tokens, hc_mult * hc_mult),
        hc_fn,
        hc_base,
        hc_scale,
        out_norm_weight,
        hc_mult,
        sinkhorn_iters,
        float(rms_eps),
        float(hc_eps),
        _norm_eps(out_norm_weight, out_norm_eps, rms_eps),
    )
    return layer_input, new_residual, comb, post, out_norm_weight is not None
